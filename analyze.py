"""
Fourier mechanistic analysis of grokked representations.

Follows Nanda et al. (2023):
  - Extract CLS-token representations after grokking
  - Project onto sin(2pi*k*n_pi/4) and cos(2pi*k*n_pi/4) for k=1,2
  - If mod-4 structure is present, k=1 dominates
  - Also: linear probing per layer to find where n_pi is first encoded
"""

import json
import warnings
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score

warnings.filterwarnings("ignore")

from dataset import load_dataset, Molecule
from tokenizer import SMILESTokenizer
from model import HuckelTransformer


def load_model_and_data(run_dir: str = "runs/grok"):
    cfg_path = Path(run_dir) / "config.json"
    with open(cfg_path) as f:
        cfg = json.load(f)

    molecules = load_dataset("data/molecules.csv")
    tokenizer = SMILESTokenizer.load("data/tokenizer.json")

    model = HuckelTransformer(
        vocab_size=tokenizer.vocab_size,
        d_model=cfg["d_model"],
        n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"],
        d_ff=cfg["d_ff"],
        max_len=cfg["max_len"],
        dropout=0.0,
    )

    ckpt_path = Path(run_dir) / "model_grokked.pt"
    if not ckpt_path.exists():
        ckpt_path = Path(run_dir) / "model_final.pt"
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model.eval()

    return model, tokenizer, molecules, cfg


def extract_representations(
    model: HuckelTransformer,
    molecules: list[Molecule],
    tokenizer: SMILESTokenizer,
    max_len: int,
) -> dict:
    """Return CLS representations at each layer for all molecules."""
    all_ids = []
    for mol in molecules:
        ids = tokenizer.encode(mol.smiles, max_len=max_len)
        all_ids.append(torch.tensor(ids, dtype=torch.long))

    input_ids = torch.stack(all_ids)  # (N, T)

    with torch.no_grad():
        cls_states = model.get_cls_representations(input_ids)  # list of (N, D)

    return {
        "cls_states": [s.numpy() for s in cls_states],
        "n_pi": np.array([m.n_pi for m in molecules]),
        "labels": np.array([m.label for m in molecules]),
        "names": [m.name for m in molecules],
    }


def fourier_analysis(reps: dict, out_dir: str = "runs/grok"):
    """
    Test for modular-arithmetic structure in representations (Nanda et al. 2023).

    For n_pi mod 4 (Hückel's rule), the relevant Fourier basis is:
      cos(2*pi*k*n_pi/4) and sin(2*pi*k*n_pi/4) for k=1,2

    Since all n_pi in our dataset are even, sin terms vanish identically — the meaningful
    components are cos_k1 (encodes mod-4 = Hückel rule) and cos_k2 (encodes mod-2 = parity).

    For each layer, compute the fraction of total representation variance explained by
    each Fourier component (R²). If the model has internalized Hückel's rule, cos_k1
    should dominate at later layers.
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    n_pi = reps["n_pi"]
    cls_states = reps["cls_states"]

    K = 2
    basis = {}
    for k in range(1, K + 1):
        basis[f"sin_k{k}"] = np.sin(2 * np.pi * k * n_pi / 4)
        basis[f"cos_k{k}"] = np.cos(2 * np.pi * k * n_pi / 4)

    results_by_layer = []

    for layer_idx, H in enumerate(cls_states):
        # H: (N, D) — pooled representation per molecule
        # Center H so projections measure variance explained, not mean alignment
        H_centered = H - H.mean(axis=0, keepdims=True)
        total_var = np.sum(H_centered ** 2)

        layer_result = {"layer": layer_idx}
        for name, phi in basis.items():
            phi_centered = phi - phi.mean()
            phi_norm_sq = np.sum(phi_centered ** 2)
            if phi_norm_sq < 1e-10:
                # Constant component (e.g., sin terms when all n_pi even)
                layer_result[name] = 0.0
                continue
            phi_unit = phi_centered / np.sqrt(phi_norm_sq)
            projections = H_centered.T @ phi_unit       # (D,) projection onto phi
            explained = float(np.sum(projections ** 2))
            r2 = float(explained / (total_var + 1e-10))
            layer_result[name] = r2
        results_by_layer.append(layer_result)

    with open(f"{out_dir}/fourier_results.json", "w") as f:
        json.dump(results_by_layer, f, indent=2)

    print("\n=== Fourier Analysis (fraction of representation variance explained) ===")
    print(f"{'Layer':<8} {'sin_k1':>10} {'cos_k1':>10} {'sin_k2':>10} {'cos_k2':>10}")
    for r in results_by_layer:
        print(
            f"{r['layer']:<8} "
            f"{r['sin_k1']:>10.4f} {r['cos_k1']:>10.4f} "
            f"{r['sin_k2']:>10.4f} {r['cos_k2']:>10.4f}"
        )
    print("Interpretation:")
    print("  cos_k1 (=cos(π·n_π/2)) is the Hückel-rule discriminator (mod-4 structure)")
    print("  cos_k2 (=cos(π·n_π))    is the parity component (mod-2 structure)")
    print("  Sin terms vanish because all n_π in dataset are even.")

    return results_by_layer


def linear_probing(reps: dict, out_dir: str = "runs/grok"):
    """
    For each layer, train linear probe to predict:
      (a) label (aromatic/antiaromatic) from pooled representation
      (b) n_pi as multi-class (does the model encode the actual integer count?)
      (c) n_pi via linear regression (R² score)

    High accuracy for (b)/(c) at early layers = model encodes n_pi numerically.
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    labels = reps["labels"]
    n_pi = reps["n_pi"]
    cls_states = reps["cls_states"]

    probe_results = []
    print("\n=== Linear Probing ===")
    print(f"{'Layer':<8} {'label_acc':>10} {'npi_class':>11} {'npi_R2':>10}")

    for layer_idx, H in enumerate(cls_states):
        scaler = StandardScaler()
        H_scaled = scaler.fit_transform(H)

        # Filter NaN/inf rows (can happen with LayerNorm of zero-init embeddings)
        finite_mask = np.isfinite(H_scaled).all(axis=1)
        H_scaled = H_scaled[finite_mask]
        labels_f = labels[finite_mask]
        n_pi_f = n_pi[finite_mask]

        # Label probe
        if len(np.unique(labels_f)) > 1:
            try:
                lr = LogisticRegression(max_iter=1000, C=1.0)
                label_acc = float(cross_val_score(lr, H_scaled, labels_f, cv=5).mean())
            except Exception:
                label_acc = 0.0
        else:
            label_acc = 0.0

        # n_pi as multi-class
        if len(np.unique(n_pi_f)) > 1:
            try:
                lr2 = LogisticRegression(max_iter=1000, C=1.0)
                npi_acc = float(cross_val_score(lr2, H_scaled, n_pi_f, cv=5).mean())
            except Exception:
                npi_acc = 0.0

            # n_pi as regression
            try:
                ridge = Ridge(alpha=1.0)
                r2_scores = cross_val_score(ridge, H_scaled, n_pi_f.astype(float), cv=5, scoring="r2")
                npi_r2 = float(r2_scores.mean())
            except Exception:
                npi_r2 = 0.0
        else:
            npi_acc, npi_r2 = 0.0, 0.0

        probe_results.append({
            "layer": layer_idx,
            "label_acc": label_acc,
            "npi_class_acc": npi_acc,
            "npi_r2": npi_r2,
        })
        print(f"{layer_idx:<8} {label_acc:>10.3f} {npi_acc:>11.3f} {npi_r2:>10.3f}")

    with open(f"{out_dir}/probe_results.json", "w") as f:
        json.dump(probe_results, f, indent=2)

    return probe_results


def plot_training_curve(log_path: str = "runs/grok/log.json", out_dir: str = "runs/grok"):
    with open(log_path) as f:
        log = json.load(f)

    steps      = [e["step"]      for e in log]
    train_acc  = [e["train_acc"] for e in log]
    test_acc   = [e["test_acc"]  for e in log]
    train_loss = [e["train_loss"] for e in log]
    test_loss  = [e["test_loss"]  for e in log]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    ax1.plot(steps, train_acc,  label="Train accuracy", color="steelblue")
    ax1.plot(steps, test_acc,   label="Test accuracy",  color="darkorange")
    ax1.axhline(0.95, color="gray", linestyle="--", alpha=0.5, label="95% threshold")
    ax1.set_ylabel("Accuracy")
    ax1.set_ylim(0, 1.05)
    ax1.legend()
    ax1.set_title("Hückel Grokking: Train vs Test Accuracy")

    ax2.semilogy(steps, train_loss, label="Train loss", color="steelblue")
    ax2.semilogy(steps, test_loss,  label="Test loss",  color="darkorange")
    ax2.set_ylabel("Loss (log scale)")
    ax2.set_xlabel("Training steps")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(f"{out_dir}/training_curve.png", dpi=150)
    print(f"Saved training curve to {out_dir}/training_curve.png")
    plt.close()


def plot_fourier_trajectory(log_path: str, out_dir: str):
    """Plot Fourier R² evolution over training, per layer.
    This is the mechanistic story: how the Hückel-rule structure emerges over training."""
    with open(log_path) as f:
        log = json.load(f)
    if not log or "fourier_r2_per_layer" not in log[0]:
        return
    steps = [e["step"] for e in log]
    n_layers = len(log[0]["fourier_r2_per_layer"])
    fig, ax = plt.subplots(figsize=(10, 6))
    cmap = plt.cm.viridis
    for L in range(n_layers):
        r2 = [e["fourier_r2_per_layer"][L] for e in log]
        label = f"Layer {L}" + (" (embed)" if L == 0 else (" (output)" if L == n_layers - 1 else ""))
        ax.plot(steps, r2, "-", color=cmap(L / max(1, n_layers - 1)),
                linewidth=2, label=label)
    ax.set_xlabel("Training steps")
    ax.set_ylabel(r"$R^2$ of cos($\pi \cdot n_\pi / 2$)")
    ax.set_title("Hückel-rule Fourier structure emerging during training")
    ax.set_ylim(-0.02, 1.0)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/fourier_trajectory.png", dpi=150)
    print(f"Saved Fourier trajectory to {out_dir}/fourier_trajectory.png")
    plt.close()


def plot_fourier_results(results: list[dict], out_dir: str = "runs/grok"):
    layers = [r["layer"] for r in results]
    cos_k1 = [r["cos_k1"] for r in results]
    cos_k2 = [r["cos_k2"] for r in results]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(layers, cos_k1, "s-",  label=r"$\cos(\pi \cdot n_\pi / 2)$  [mod-4 / H\"uckel]",
            color="steelblue", linewidth=2, markersize=8)
    ax.plot(layers, cos_k2, "s--", label=r"$\cos(\pi \cdot n_\pi)$  [mod-2 / parity]",
            color="darkorange", linewidth=2, markersize=8, alpha=0.7)
    ax.set_xlabel("Layer (0 = embeddings, last = output)")
    ax.set_ylabel("Variance explained (R²)")
    ax.set_title("Fourier Structure in Representations")
    ax.set_ylim(-0.02, 1.0)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/fourier_analysis.png", dpi=150)
    print(f"Saved Fourier plot to {out_dir}/fourier_analysis.png")
    plt.close()


def plot_probe_results(results: list[dict], out_dir: str = "runs/grok"):
    layers = [r["layer"] for r in results]
    label_acc = [r["label_acc"] for r in results]
    npi_class = [r["npi_class_acc"] for r in results]
    npi_r2 = [r["npi_r2"] for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(layers, label_acc, "o-", label="Aromaticity (binary)", color="steelblue", linewidth=2)
    ax1.plot(layers, npi_class, "s-", label=r"$n_\pi$ multi-class", color="darkorange", linewidth=2)
    ax1.set_xlabel("Layer")
    ax1.set_ylabel("Linear probe accuracy")
    ax1.set_title("Probe: Classification")
    ax1.set_ylim(0, 1.05)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(layers, npi_r2, "o-", label=r"$n_\pi$ regression (R²)", color="forestgreen", linewidth=2)
    ax2.set_xlabel("Layer")
    ax2.set_ylabel("Probe R²")
    ax2.set_title("Probe: n_π Regression")
    ax2.axhline(0, color="gray", linestyle="--", alpha=0.5)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{out_dir}/probe_results.png", dpi=150)
    print(f"Saved probe plot to {out_dir}/probe_results.png")
    plt.close()


def plot_mol_embeddings(reps: dict, out_dir: str = "runs/grok"):
    """
    Plot 2D PCA of model's final representation, colored by n_pi.
    If model encodes n_pi via Fourier features, molecules should cluster on a circle
    organized by n_pi mod 4.
    """
    from sklearn.decomposition import PCA
    n_pi = reps["n_pi"]
    labels = reps["labels"]
    H = reps["cls_states"][-1]  # final layer

    # Take one representative per unique molecule name to avoid clutter
    seen = {}
    for i, name in enumerate(reps["names"]):
        if name not in seen:
            seen[name] = i
    idxs = sorted(seen.values())

    H_sub = H[idxs]
    n_pi_sub = n_pi[idxs]
    labels_sub = labels[idxs]

    if H_sub.shape[0] < 3:
        return

    pca = PCA(n_components=2)
    H_2d = pca.fit_transform(H_sub)

    fig, ax = plt.subplots(figsize=(9, 7))
    n_pi_values = sorted(set(n_pi_sub.tolist()))
    cmap = plt.cm.viridis
    norm = plt.Normalize(vmin=min(n_pi_values), vmax=max(n_pi_values))

    for n in n_pi_values:
        mask = n_pi_sub == n
        marker = "o" if (n % 4 == 2) else "s"
        ax.scatter(
            H_2d[mask, 0], H_2d[mask, 1],
            c=[cmap(norm(n))] * mask.sum(),
            marker=marker, s=120, edgecolor="black", linewidth=0.5,
            label=f"n_π={n}" + (" (aromatic)" if n % 4 == 2 else " (antiaromatic)"),
        )

    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} var)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} var)")
    ax.set_title("Final-layer representations (PCA)\nCircle = aromatic, Square = antiaromatic")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/fourier_space.png", dpi=150)
    print(f"Saved representation PCA to {out_dir}/fourier_space.png")
    plt.close()


def run_full_analysis(run_dir: str = "runs/grok"):
    print(f"Loading model from {run_dir}...")
    model, tokenizer, molecules, cfg = load_model_and_data(run_dir)

    print(f"Extracting representations for {len(molecules)} molecules...")
    reps = extract_representations(model, molecules, tokenizer, cfg["max_len"])

    print(f"n_pi values: {sorted(set(reps['n_pi']))}")
    print(f"n_pi mod 4: {sorted(set(reps['n_pi'] % 4))}")

    fourier_results = fourier_analysis(reps, run_dir)
    probe_results   = linear_probing(reps, run_dir)

    log_path = f"{run_dir}/log.json"
    if Path(log_path).exists():
        plot_training_curve(log_path, run_dir)
        plot_fourier_trajectory(log_path, run_dir)

    plot_fourier_results(fourier_results, run_dir)
    plot_probe_results(probe_results, run_dir)
    plot_mol_embeddings(reps, run_dir)

    print(f"\nAll results saved to {run_dir}/")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=str, default="runs/grok")
    args = parser.parse_args()
    run_full_analysis(args.run_dir)
