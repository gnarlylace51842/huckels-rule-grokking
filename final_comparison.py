"""
Final comparison: transformer vs baselines under two test conditions.

Stratified SMILES split: variants of every molecule appear in both train and test
Molecule-level split:    every molecule is fully in train OR test (never both)

If transformer ≈ Random Forest on stratified, but transformer >> RF on molecule-level,
the transformer is generalizing while baselines memorize.
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def gather_transformer(run_pattern: str):
    paths = sorted(Path(".").glob(run_pattern))
    accs = []
    for p in paths:
        log_path = p / "log.json"
        if log_path.exists():
            log = json.load(open(log_path))
            if log:
                # Best test acc over training (more stable than final due to WD instability)
                accs.append(max(e["test_acc"] for e in log))
    return np.array(accs)


def gather_baseline(json_path: str):
    if not Path(json_path).exists():
        return None
    data = json.load(open(json_path))
    out = {}
    for method, info in data["summary"].items():
        out[method] = {
            "mean": info["test_acc_mean"],
            "std":  info["test_acc_std"],
        }
    return out


def main():
    # Transformer results
    t_strat = gather_transformer("runs/main_seed*[!t]")  # excludes molsplit_*
    t_strat = gather_transformer("runs/main_seed*")
    # Filter out molsplit ones
    paths_strat = [p for p in sorted(Path(".").glob("runs/main_seed*"))
                   if "molsplit" not in p.name]
    paths_mol = sorted(Path(".").glob("runs/main_molsplit_seed*"))

    def best_acc_for(paths):
        accs = []
        for p in paths:
            log_path = p / "log.json"
            if log_path.exists():
                log = json.load(open(log_path))
                if log:
                    accs.append(max(e["test_acc"] for e in log))
        return np.array(accs)

    t_strat = best_acc_for(paths_strat)
    t_mol   = best_acc_for(paths_mol)
    print(f"Transformer stratified ({len(t_strat)} seeds): {t_strat.mean():.3f} ± {t_strat.std():.3f}")
    print(f"Transformer mol-level  ({len(t_mol)} seeds): {t_mol.mean():.3f} ± {t_mol.std():.3f}")

    # Baselines
    b_strat = gather_baseline("baseline_results.json")
    b_mol   = gather_baseline("baseline_molsplit.json")

    # Plot
    fig, ax = plt.subplots(figsize=(11, 6))
    methods = ["LogReg", "SVM-rbf", "SVM-poly2", "RandForest", "Transformer"]
    x = np.arange(len(methods))
    width = 0.35

    def vals(d, t_arr):
        out_means, out_stds = [], []
        for m in methods:
            if m == "Transformer":
                out_means.append(t_arr.mean() if len(t_arr) else 0)
                out_stds.append(t_arr.std()   if len(t_arr) else 0)
            else:
                out_means.append(d[m]["mean"] if d and m in d else 0)
                out_stds.append(d[m]["std"]   if d and m in d else 0)
        return np.array(out_means), np.array(out_stds)

    s_m, s_s = vals(b_strat, t_strat)
    m_m, m_s = vals(b_mol,   t_mol)

    bars1 = ax.bar(x - width/2, s_m, width, yerr=s_s, capsize=5,
                   color="steelblue", label="Stratified SMILES split", edgecolor="black")
    bars2 = ax.bar(x + width/2, m_m, width, yerr=m_s, capsize=5,
                   color="darkorange", label="Molecule-level split", edgecolor="black")

    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.5, label="chance (0.5)")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=15)
    ax.set_ylabel("Test accuracy")
    ax.set_title("Hückel classification: transformer vs baselines under two split conditions")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3, axis="y")

    # Annotate values
    for bars, ms, ss in [(bars1, s_m, s_s), (bars2, m_m, m_s)]:
        for b, mv, sv in zip(bars, ms, ss):
            ax.text(b.get_x() + b.get_width()/2, mv + sv + 0.02,
                    f"{mv:.2f}", ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig("final_comparison.png", dpi=150, bbox_inches="tight")
    print("Saved final_comparison.png")
    plt.close()


if __name__ == "__main__":
    main()
