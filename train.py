"""
Training loop for Hückel's rule grokking experiment.
Monitors for grokking phase transition: train acc saturates, then test acc jumps.
"""

import os
import json
import random
import argparse
import math
from pathlib import Path
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from dataset import load_dataset, save_dataset, Molecule, split_by_n_pi
from tokenizer import SMILESTokenizer
from model import HuckelTransformer, count_params


@dataclass
class Config:
    # Data
    max_len: int = 64
    split_mode: str = "random"      # "n_pi" (extrapolation) or "random" (classical)
    train_frac: float = 0.5         # fraction of SMILES variants per molecule in train
    split_by_molecule: bool = False # False -> stratified SMILES-level split
    seed: int = 42

    # Model
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    d_ff: int = 128
    dropout: float = 0.0   # 0 dropout is common in grokking experiments

    # Training
    lr: float = 1e-3
    weight_decay: float = 3.0     # HIGH weight decay required for grokking
    n_steps: int = 100_000
    batch_size: int = 0           # 0 = full batch (recommended for grokking)
    eval_every: int = 1000

    # Device
    device: str = "mps"

    # Output
    out_dir: str = "runs/grok"
    shuffle_labels: bool = False   # control: should not grok


class MoleculeDataset(Dataset):
    def __init__(self, molecules: list[Molecule], tokenizer: SMILESTokenizer, max_len: int):
        self.mols = molecules
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.mols)

    def __getitem__(self, idx: int):
        mol = self.mols[idx]
        ids = self.tok.encode(mol.smiles, max_len=self.max_len)
        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(mol.label, dtype=torch.long),
            mol.n_pi,
        )


def split_dataset(
    molecules: list[Molecule],
    train_frac: float,
    seed: int,
    by_molecule: bool = True,
):
    """
    Split into train/test.

    by_molecule=True (default): molecule-level split. All SMILES variants of one molecule
        stay together. Train and test contain disjoint molecules. Tests pure generalization
        to never-seen molecules.

    by_molecule=False: stratified-by-molecule SMILES-level split. For each molecule, its
        SMILES variants are split between train and test (train_frac of variants in train).
        Each molecule appears in both. Tests whether model learns the rule from multiple
        SMILES "views" of the same molecule.
    """
    rng = random.Random(seed)
    if by_molecule:
        by_name = {}
        for m in molecules:
            by_name.setdefault(m.name, []).append(m)
        names = sorted(by_name.keys())
        rng.shuffle(names)
        n_train_groups = int(len(names) * train_frac)
        train_names = set(names[:n_train_groups])
        train_mols, test_mols = [], []
        for name, group in by_name.items():
            (train_mols if name in train_names else test_mols).extend(group)
        return train_mols, test_mols
    else:
        # Stratified-by-molecule SMILES split: each molecule contributes
        # train_frac of its variants to train, rest to test. Guarantees every
        # molecule has at least one variant in train (if it has >= 2 variants).
        by_name = {}
        for m in molecules:
            by_name.setdefault(m.name, []).append(m)
        train_mols, test_mols = [], []
        for name, group in by_name.items():
            variants = list(group)
            rng.shuffle(variants)
            n_train = max(1, int(round(len(variants) * train_frac)))
            train_mols.extend(variants[:n_train])
            test_mols.extend(variants[n_train:])
        rng.shuffle(train_mols)
        rng.shuffle(test_mols)
        return train_mols, test_mols


def evaluate(model, loader, device) -> tuple[float, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for ids, labels, _ in loader:
            ids, labels = ids.to(device), labels.to(device)
            logits = model(ids)
            loss = F.cross_entropy(logits, labels)
            total_loss += loss.item() * len(labels)
            correct += (logits.argmax(-1) == labels).sum().item()
            total += len(labels)
    return total_loss / total, correct / total


def compute_fourier_r2(model, loader, device) -> list[float]:
    """Compute cos(π·n_π/2) Fourier R² at each layer's pooled representation.
    Returns one value per layer (incl. embedding layer 0)."""
    import numpy as np
    model.eval()
    all_repr_layers = None
    all_npi = []
    with torch.no_grad():
        for ids, labels, n_pi_batch in loader:
            ids = ids.to(device)
            states = model.get_cls_representations(ids)
            states_np = [s.cpu().numpy().astype(np.float64) for s in states]
            if all_repr_layers is None:
                all_repr_layers = [[] for _ in states_np]
            for i, s in enumerate(states_np):
                all_repr_layers[i].append(s)
            all_npi.extend(n_pi_batch.tolist() if torch.is_tensor(n_pi_batch) else list(n_pi_batch))

    n_pi = np.array(all_npi, dtype=np.float64)
    phi = np.cos(np.pi * n_pi / 2)
    phi_centered = phi - phi.mean()
    phi_norm_sq = float(np.sum(phi_centered ** 2))
    if phi_norm_sq < 1e-10:
        return [0.0] * len(all_repr_layers)
    phi_unit = phi_centered / np.sqrt(phi_norm_sq)

    r2_per_layer = []
    for layer_arrs in all_repr_layers:
        H = np.concatenate(layer_arrs, axis=0)
        # Drop non-finite rows (rare but happens with very large representations)
        finite = np.isfinite(H).all(axis=1)
        H = H[finite]
        if H.shape[0] < 2:
            r2_per_layer.append(0.0)
            continue
        phi_use = phi_unit[finite] if phi_unit.shape[0] == finite.shape[0] else phi_unit
        H_centered = H - H.mean(axis=0, keepdims=True)
        total_var = float(np.sum(H_centered ** 2))
        if total_var < 1e-10 or not np.isfinite(total_var):
            r2_per_layer.append(0.0)
            continue
        projections = H_centered.T @ phi_use
        explained = float(np.sum(projections ** 2))
        if not np.isfinite(explained):
            r2_per_layer.append(0.0)
            continue
        r2_per_layer.append(float(min(explained / total_var, 1.0)))
    return r2_per_layer


def get_device(cfg: Config) -> torch.device:
    if cfg.device == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    elif cfg.device == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train(cfg: Config):
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    os.makedirs(cfg.out_dir, exist_ok=True)
    with open(f"{cfg.out_dir}/config.json", "w") as f:
        json.dump(asdict(cfg), f, indent=2)

    # --- Data ---
    data_path = "data/molecules.csv"
    if not Path(data_path).exists():
        save_dataset(data_path)
    molecules = load_dataset(data_path)

    if cfg.shuffle_labels:
        rng = random.Random(cfg.seed)
        labels = [m.label for m in molecules]
        rng.shuffle(labels)
        for m, l in zip(molecules, labels):
            m.label = l
        print("WARNING: labels shuffled (control condition)")

    tokenizer = SMILESTokenizer().fit([m.smiles for m in molecules])
    tokenizer.save("data/tokenizer.json")

    if cfg.split_mode == "n_pi":
        train_mols, test_mols = split_by_n_pi(molecules)
    else:
        train_mols, test_mols = split_dataset(
            molecules, cfg.train_frac, cfg.seed,
            by_molecule=cfg.split_by_molecule,
        )

    train_label_dist = {0: sum(1 for m in train_mols if m.label==0), 1: sum(1 for m in train_mols if m.label==1)}
    test_label_dist  = {0: sum(1 for m in test_mols  if m.label==0), 1: sum(1 for m in test_mols  if m.label==1)}
    print(f"Train: {len(train_mols)} (aromatic={train_label_dist[1]}, antiaromatic={train_label_dist[0]})")
    print(f"Test:  {len(test_mols)}  (aromatic={test_label_dist[1]},  antiaromatic={test_label_dist[0]})")
    print(f"Train n_pi: {sorted(set(m.n_pi for m in train_mols))}")
    print(f"Test  n_pi: {sorted(set(m.n_pi for m in test_mols))}")

    train_ds = MoleculeDataset(train_mols, tokenizer, cfg.max_len)
    test_ds  = MoleculeDataset(test_mols,  tokenizer, cfg.max_len)

    train_bs = len(train_ds) if cfg.batch_size == 0 else cfg.batch_size
    test_bs  = len(test_ds)  if cfg.batch_size == 0 else cfg.batch_size

    train_loader = DataLoader(train_ds, batch_size=train_bs, shuffle=True, drop_last=False)
    test_loader  = DataLoader(test_ds,  batch_size=test_bs,  shuffle=False)

    # --- Model ---
    device = get_device(cfg)
    print(f"Device: {device}")

    model = HuckelTransformer(
        vocab_size=tokenizer.vocab_size,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        max_len=cfg.max_len,
        dropout=cfg.dropout,
    ).to(device)

    # Cast to float32 for MPS compatibility
    model = model.float()
    print(f"Parameters: {count_params(model):,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        betas=(0.9, 0.98),
    )

    # Warmup, then flat LR (grokking needs sustained training, not LR decay)
    warmup_steps = 200
    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        return 1.0
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # --- Training loop ---
    log = []
    step = 0
    data_iter = iter(train_loader)

    # Pre-training baseline (step 0)
    train_loss, train_acc = evaluate(model, train_loader, device)
    test_loss,  test_acc  = evaluate(model, test_loader,  device)
    fourier_r2 = compute_fourier_r2(model, test_loader, device)
    log.append({
        "step": 0,
        "train_loss": train_loss, "train_acc": train_acc,
        "test_loss":  test_loss,  "test_acc":  test_acc,
        "fourier_r2_per_layer": fourier_r2,
        "lr": 0.0,
    })
    print(f"step       0 | train acc {train_acc:.3f} | test acc {test_acc:.3f} | Fourier R² (final layer) {fourier_r2[-1]:.3f} | lr 0.00e+00")

    model.train()
    while step < cfg.n_steps:
        try:
            ids, labels, _ = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            ids, labels, _ = next(data_iter)

        ids, labels = ids.to(device), labels.to(device)
        logits = model(ids)
        loss = F.cross_entropy(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        step += 1

        if step % cfg.eval_every == 0:
            train_loss, train_acc = evaluate(model, train_loader, device)
            test_loss,  test_acc  = evaluate(model, test_loader,  device)
            fourier_r2 = compute_fourier_r2(model, test_loader, device)
            lr_now = scheduler.get_last_lr()[0]
            entry = {
                "step": step,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "test_loss": test_loss,
                "test_acc": test_acc,
                "fourier_r2_per_layer": fourier_r2,
                "lr": lr_now,
            }
            log.append(entry)
            print(
                f"step {step:7d} | "
                f"train acc {train_acc:.3f} | test acc {test_acc:.3f} | "
                f"Fourier R² (final layer) {fourier_r2[-1]:.3f} | "
                f"lr {lr_now:.2e}"
            )
            model.train()

            with open(f"{cfg.out_dir}/log.json", "w") as f:
                json.dump(log, f, indent=2)

            # Save a checkpoint at the best test accuracy seen so far.
            # NOTE: this is just "high accuracy reached", NOT a grokking detector —
            # we do not observe classical grokking dynamics on this task (see paper).
            if train_acc >= 0.99 and test_acc >= 0.95:
                torch.save(model.state_dict(), f"{cfg.out_dir}/model_best.pt")

    print("Training complete.")
    with open(f"{cfg.out_dir}/log.json", "w") as f:
        json.dump(log, f, indent=2)
    torch.save(model.state_dict(), f"{cfg.out_dir}/model_final.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shuffle_labels", action="store_true")
    parser.add_argument("--n_steps", type=int, default=100_000)
    parser.add_argument("--weight_decay", type=float, default=1.0)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out_dir", type=str, default="runs/grok")
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--eval_every", type=int, default=500)
    parser.add_argument("--no_augment", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--by_molecule", action="store_true",
                       help="Molecule-level split (test on never-seen molecules, harder)")
    args = parser.parse_args()

    cfg = Config(
        shuffle_labels=args.shuffle_labels,
        n_steps=args.n_steps,
        weight_decay=args.weight_decay,
        d_model=args.d_model,
        n_layers=args.n_layers,
        lr=args.lr,
        out_dir=args.out_dir,
        device=args.device,
        eval_every=args.eval_every,
        seed=args.seed,
        split_by_molecule=args.by_molecule,
    )
    train(cfg)
