"""
Non-neural baseline: count token frequencies in each SMILES string,
train logistic regression and SVM.

Tests whether a trivial count-based classifier achieves what the transformer does.
If the SVM gets 91%, our transformer result is unimpressive.
If the SVM gets ~70%, the transformer is doing real structural inference.

Compares to the 2007 SVM baseline (Nantasenamat et al.) cited in the project framing.
"""

import json
import argparse
import numpy as np
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, ".")
from dataset import load_dataset
from tokenizer import SMILESTokenizer
from train import split_dataset, Config


def tokens_to_count_features(smiles_list: list[str], tokenizer: SMILESTokenizer) -> np.ndarray:
    """Each SMILES → vector of token counts. Pure bag-of-tokens, no order info."""
    vocab_size = tokenizer.vocab_size
    X = np.zeros((len(smiles_list), vocab_size))
    for i, s in enumerate(smiles_list):
        for tok in tokenizer._tokenize(s):
            tid = tokenizer.token2id.get(tok)
            if tid is not None:
                X[i, tid] += 1
    return X


def is_carbon_only(smiles: str) -> bool:
    allowed = set("C=()0123456789")
    return all(c in allowed for c in smiles)


def run_baseline(seed: int = 42, train_frac: float = 0.5,
                 carbon_only: bool = False, by_molecule: bool = False):
    mols = load_dataset("data/molecules.csv")
    if carbon_only:
        mols = [m for m in mols if is_carbon_only(m.smiles)]
        print(f"  (carbon-only subset: {len(mols)} SMILES)")
    tok = SMILESTokenizer.load("data/tokenizer.json")
    train, test = split_dataset(mols, train_frac=train_frac, seed=seed, by_molecule=by_molecule)

    X_train = tokens_to_count_features([m.smiles for m in train], tok)
    y_train = np.array([m.label for m in train])
    X_test  = tokens_to_count_features([m.smiles for m in test],  tok)
    y_test  = np.array([m.label for m in test])

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    results = {}
    for name, clf in [
        ("LogReg",    LogisticRegression(max_iter=2000, C=1.0)),
        ("SVM-rbf",   SVC(kernel="rbf",   C=1.0)),
        ("SVM-poly2", SVC(kernel="poly",  degree=2, C=1.0)),
        ("RandForest",RandomForestClassifier(n_estimators=200, random_state=seed)),
    ]:
        clf.fit(X_train_s, y_train)
        train_acc = clf.score(X_train_s, y_train)
        test_acc  = clf.score(X_test_s,  y_test)
        results[name] = {"train_acc": float(train_acc), "test_acc": float(test_acc)}
        print(f"  {name:<12}  train={train_acc:.3f}  test={test_acc:.3f}")

    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 1234, 9999])
    p.add_argument("--out",   type=str, default="baseline_results.json")
    p.add_argument("--carbon_only", action="store_true")
    p.add_argument("--by_molecule", action="store_true",
                   help="Split train/test at the molecule level (harder, tests generalization to unseen molecules)")
    args = p.parse_args()

    all_results = {}
    for s in args.seeds:
        print(f"\n=== Baseline (seed {s}) ===")
        all_results[s] = run_baseline(seed=s, carbon_only=args.carbon_only,
                                      by_molecule=args.by_molecule)

    # Aggregate
    print("\n=== Mean ± Std over seeds ===")
    methods = list(all_results[args.seeds[0]].keys())
    summary = {}
    for m in methods:
        test_accs = [all_results[s][m]["test_acc"] for s in args.seeds]
        train_accs= [all_results[s][m]["train_acc"] for s in args.seeds]
        summary[m] = {
            "test_acc_mean":  float(np.mean(test_accs)),
            "test_acc_std":   float(np.std(test_accs)),
            "train_acc_mean": float(np.mean(train_accs)),
            "train_acc_std":  float(np.std(train_accs)),
        }
        print(f"  {m:<12}  test={summary[m]['test_acc_mean']:.3f} ± {summary[m]['test_acc_std']:.3f}")

    with open(args.out, "w") as f:
        json.dump({"per_seed": all_results, "summary": summary}, f, indent=2)
    print(f"\nSaved to {args.out}")
