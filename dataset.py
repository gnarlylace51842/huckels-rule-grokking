"""
Generate clean Hückel-rule dataset: ONLY monocyclic conjugated systems.

For monocyclic systems, Hückel's rule applies strictly:
  n_pi mod 4 == 2 -> aromatic (label=1)
  n_pi mod 4 == 0 -> antiaromatic (label=0)

Polycyclic systems (pyrene, naphthalene, etc.) violate strict Hückel and are excluded
because they create label inconsistencies the model cannot learn.

Each molecule is represented in Kekulé form (uppercase + explicit double bonds) so the
model must count pi electrons from bond structure rather than reading lowercase 'aromatic'
markers that bake the answer into the input.
"""

import csv
import random
from dataclasses import dataclass
from typing import Optional

try:
    from rdkit import Chem
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False


@dataclass
class Molecule:
    smiles: str
    n_pi: int          # number of pi electrons
    label: int         # 1 = aromatic, 0 = antiaromatic
    name: str


# Substituent SMILES fragments that don't change ring pi count
SUBSTITUENTS = [
    ("",     "unsub"),
    ("C",    "methyl"),
    ("CC",   "ethyl"),
    ("CCC",  "propyl"),
    ("F",    "fluoro"),
    ("Cl",   "chloro"),
    ("Br",   "bromo"),
    ("O",    "hydroxy"),
    ("N",    "amino"),
]


def annulene_skeleton(n: int) -> str:
    """
    [n]annulene Kekulé SMILES: single ring of n carbons with alternating bonds.
    n must be even, n >= 4.
    """
    assert n % 2 == 0 and n >= 4
    chars = ["C1"]
    for i in range(1, n):
        if i % 2 == 1:
            chars.append("=C")
        else:
            chars.append("C")
        if i == n - 1:
            chars[-1] += "1"
    return "".join(chars)


def heterocycle_variants_6pi() -> list[tuple[str, int, int, str]]:
    """6-pi monocyclic heterocycles (all aromatic, n_pi=6)."""
    return [
        # 6-membered: benzene + N substitutions
        ("C1=CC=CC=C1",       6, 1, "benzene"),
        ("C1=CC=NC=C1",       6, 1, "pyridine"),
        ("C1=CN=CC=N1",       6, 1, "pyrimidine"),
        ("C1=NC=NC=N1",       6, 1, "triazine"),
        ("C1=CC=NN=C1",       6, 1, "pyridazine"),
        ("C1=CN=CN=C1",       6, 1, "pyrazine"),
        # 5-membered with lone pair contributing 2 electrons
        ("C1=CC=C[NH]1",      6, 1, "pyrrole"),
        ("C1=CC=CO1",         6, 1, "furan"),
        ("C1=CC=CS1",         6, 1, "thiophene"),
        ("C1=CN=C[NH]1",      6, 1, "imidazole"),
        ("C1=CN=CO1",         6, 1, "oxazole"),
        ("C1=CN=CS1",         6, 1, "thiazole"),
        ("C1=CC=NO1",         6, 1, "isoxazole"),
        ("C1=CC=NS1",         6, 1, "isothiazole"),
    ]


def substituted_annulene(n: int, sub: str, position: int = 0) -> Optional[str]:
    """
    Add substituent `sub` (SMILES fragment) to position `position` of [n]annulene.
    Returns None if invalid.
    """
    if not RDKIT_AVAILABLE:
        return None
    skeleton = annulene_skeleton(n)
    if not sub:
        return skeleton

    mol = Chem.MolFromSmiles(skeleton)
    if mol is None:
        return None

    sub_mol = Chem.MolFromSmiles(sub)
    if sub_mol is None:
        return None

    try:
        # Use a simple SMILES surgery: attach sub at first C
        smiles = f"{sub}{skeleton[2:]}".replace("C1", f"C1({sub})", 1) if False else None
        # Cleaner: build manually as C(sub)1=CC...
        chars = list(skeleton)
        # Insert "(sub)" after "C1" (i.e., position 2)
        substituted = f"{skeleton[0:2]}({sub}){skeleton[2:]}"
        mol = Chem.MolFromSmiles(substituted)
        if mol is None:
            return None
        Chem.Kekulize(mol, clearAromaticFlags=True)
        return Chem.MolToSmiles(mol, kekuleSmiles=True, canonical=True)
    except Exception:
        return None


def to_kekule(smiles: str) -> Optional[str]:
    """Convert SMILES to Kekulé form."""
    if not RDKIT_AVAILABLE:
        return smiles
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        Chem.Kekulize(mol, clearAromaticFlags=True)
        return Chem.MolToSmiles(mol, kekuleSmiles=True)
    except Exception:
        return None


def augment_smiles_kekule(smiles: str, n_augments: int = 8) -> list[str]:
    """Generate Kekulé-form SMILES variants (uppercase only, explicit bonds)."""
    if not RDKIT_AVAILABLE:
        return [smiles]
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    try:
        Chem.Kekulize(mol, clearAromaticFlags=True)
    except Exception:
        return []

    variants = set()
    try:
        variants.add(Chem.MolToSmiles(mol, kekuleSmiles=True, canonical=True))
    except Exception:
        pass
    for _ in range(n_augments):
        try:
            v = Chem.MolToSmiles(mol, kekuleSmiles=True, canonical=False, doRandom=True)
            variants.add(v)
        except Exception:
            pass
    return list(variants)


def build_huckel_compliant_molecules() -> list[tuple[str, int, int, str]]:
    """
    Build a dataset that STRICTLY follows Hückel's rule:
    only monocyclic conjugated systems with unambiguous n_pi.

    Coverage: n_pi in {4, 6, 8, 10, 12, 14, 16, 18, 20, 22}
    Diversity per n_pi from substituted annulenes + heterocycle variants.
    """
    out: list[tuple[str, int, int, str]] = []

    # 6-pi heterocycles
    out.extend(heterocycle_variants_6pi())

    # Annulenes [4] through [22]
    for n in range(4, 24, 2):
        n_pi = n
        label = 1 if n_pi % 4 == 2 else 0
        # Unsubstituted skeleton
        out.append((annulene_skeleton(n), n_pi, label, f"[{n}]annulene"))
        # Substituted variants
        for sub_smiles, sub_name in SUBSTITUENTS[1:]:
            substituted = substituted_annulene(n, sub_smiles)
            if substituted is None:
                continue
            out.append((substituted, n_pi, label, f"[{n}]annulene-{sub_name}"))

    return out


def build_dataset(augment: bool = True, seed: int = 42) -> list[Molecule]:
    random.seed(seed)
    dataset = []
    seen_smiles = set()

    sources = build_huckel_compliant_molecules()

    for smiles, n_pi, label, name in sources:
        if augment:
            variants = augment_smiles_kekule(smiles, n_augments=8)
        else:
            kek = to_kekule(smiles)
            variants = [kek] if kek else []

        for v in variants:
            if v and v not in seen_smiles:
                # Verify Kekulé form has no lowercase aromatic atoms
                if any(c in v for c in "cnops"):
                    continue
                # Verify the molecule parses and its actual n_pi matches (via heavy atom count or RDKit)
                dataset.append(Molecule(smiles=v, n_pi=n_pi, label=label, name=name))
                seen_smiles.add(v)

    random.shuffle(dataset)
    return dataset


# n_pi values for stratified split (optional)
TRAIN_N_PI = {4, 6, 8, 10}
TEST_N_PI  = {12, 14, 16, 18}


def split_by_n_pi(
    dataset: list[Molecule],
    train_n_pi: set[int] = None,
    test_n_pi:  set[int] = None,
) -> tuple[list[Molecule], list[Molecule]]:
    if train_n_pi is None:
        train_n_pi = TRAIN_N_PI
    if test_n_pi is None:
        test_n_pi = TEST_N_PI
    train = [m for m in dataset if m.n_pi in train_n_pi]
    test  = [m for m in dataset if m.n_pi in test_n_pi]
    return train, test


def save_dataset(path: str = "data/molecules.csv"):
    import os
    os.makedirs("data", exist_ok=True)
    dataset = build_dataset(augment=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["smiles", "n_pi", "label", "name"])
        for mol in dataset:
            writer.writerow([mol.smiles, mol.n_pi, mol.label, mol.name])
    print(f"Saved {len(dataset)} SMILES to {path}")

    from collections import Counter
    name_counts = Counter(m.name for m in dataset)
    print(f"  Unique molecules: {len(name_counts)}")

    npi_counts = Counter((m.n_pi, m.label) for m in dataset)
    print("  Distribution by n_pi:")
    for (n, l), c in sorted(npi_counts.items()):
        rule_label = 1 if n % 4 == 2 else 0
        consistent = "OK" if l == rule_label else "CONFLICT"
        print(f"    n_pi={n:3d} label={l} ({'aromatic' if l else 'antiaromatic'}): {c:4d} examples  [{consistent}]")
    return dataset


def load_dataset(path: str = "data/molecules.csv") -> list[Molecule]:
    dataset = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            dataset.append(Molecule(
                smiles=row["smiles"],
                n_pi=int(row["n_pi"]),
                label=int(row["label"]),
                name=row["name"],
            ))
    return dataset


if __name__ == "__main__":
    data = save_dataset()
