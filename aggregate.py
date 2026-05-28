"""
Aggregate results across multiple seeds.
For each metric, compute mean ± std and produce a publishable summary.
"""

import json
import argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt


def load_run(run_dir: Path) -> dict:
    out = {}
    for f in ["log.json", "fourier_results.json", "probe_results.json"]:
        p = run_dir / f
        if p.exists():
            with open(p) as fh:
                out[f.replace(".json", "")] = json.load(fh)
    return out


def aggregate(runs_pattern: str, label: str):
    """runs_pattern: glob like 'runs/main_seed*'"""
    paths = sorted(Path(".").glob(runs_pattern))
    if not paths:
        print(f"No runs matched: {runs_pattern}")
        return None
    print(f"\n=== {label}: {len(paths)} runs ===")
    for p in paths:
        print(f"  {p}")

    runs = [load_run(p) for p in paths]

    # Final accuracies + Fourier R²
    final_test_accs = [r["log"][-1]["test_acc"] for r in runs if "log" in r and r["log"]]
    final_train_accs= [r["log"][-1]["train_acc"] for r in runs if "log" in r and r["log"]]
    final_fourier_per_layer = []
    for r in runs:
        if "log" in r and r["log"] and "fourier_r2_per_layer" in r["log"][-1]:
            final_fourier_per_layer.append(r["log"][-1]["fourier_r2_per_layer"])

    # Per-layer Fourier from analyze.py output
    fourier_layers_cos_k1 = []
    for r in runs:
        if "fourier_results" in r:
            fourier_layers_cos_k1.append([f["cos_k1"] for f in r["fourier_results"]])

    # Per-layer probe
    label_accs_layers = []
    npi_r2_layers = []
    for r in runs:
        if "probe_results" in r:
            label_accs_layers.append([p["label_acc"] for p in r["probe_results"]])
            npi_r2_layers.append([p["npi_r2"] for p in r["probe_results"]])

    def mean_std(arr):
        a = np.array(arr)
        return float(a.mean()), float(a.std())

    print(f"\n  Test accuracy: {mean_std(final_test_accs)[0]:.4f} ± {mean_std(final_test_accs)[1]:.4f}")
    print(f"  Train accuracy: {mean_std(final_train_accs)[0]:.4f} ± {mean_std(final_train_accs)[1]:.4f}")

    if fourier_layers_cos_k1:
        arr = np.array(fourier_layers_cos_k1)  # (n_seeds, n_layers)
        print(f"  Fourier R² (cos_k1) per layer:")
        for L in range(arr.shape[1]):
            print(f"    Layer {L}: {arr[:, L].mean():.4f} ± {arr[:, L].std():.4f}")

    if label_accs_layers:
        arr = np.array(label_accs_layers)
        print(f"  Linear probe label_acc per layer:")
        for L in range(arr.shape[1]):
            print(f"    Layer {L}: {arr[:, L].mean():.4f} ± {arr[:, L].std():.4f}")

    return {
        "n_seeds": len(paths),
        "final_test_acc": list(final_test_accs),
        "final_train_acc": list(final_train_accs),
        "fourier_cos_k1_per_layer": fourier_layers_cos_k1,
        "label_probe_per_layer":    label_accs_layers,
        "npi_r2_per_layer":         npi_r2_layers,
    }


def plot_multi_seed(main_data, control_data, out_path: str = "multi_seed_summary.png"):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Panel 1: Test accuracy distribution
    ax = axes[0]
    for label, data, color in [("Main", main_data, "steelblue"), ("Control", control_data, "tomato")]:
        if data is None:
            continue
        accs = data["final_test_acc"]
        ax.scatter([label] * len(accs), accs, s=120, color=color, alpha=0.7, edgecolor="black")
        m, s = np.mean(accs), np.std(accs)
        ax.errorbar([label], [m], yerr=[s], color="black", capsize=8, linewidth=2, fmt="_")
        ax.text(label, m + 0.04, f"{m:.3f}±{s:.3f}", ha="center", fontweight="bold")
    ax.set_ylabel("Final test accuracy")
    ax.set_title("Test accuracy across seeds")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)

    # Panel 2: Fourier R² per layer with error bars
    ax = axes[1]
    for label, data, color in [("Main", main_data, "steelblue"), ("Control", control_data, "tomato")]:
        if data is None or not data["fourier_cos_k1_per_layer"]:
            continue
        arr = np.array(data["fourier_cos_k1_per_layer"])
        layers = np.arange(arr.shape[1])
        means = arr.mean(axis=0)
        stds  = arr.std(axis=0)
        ax.errorbar(layers, means, yerr=stds, color=color, marker="s", markersize=10,
                    linewidth=2, capsize=5, label=label)
    ax.set_xlabel("Layer")
    ax.set_ylabel(r"$R^2$ of cos($\pi \cdot n_\pi/2$)")
    ax.set_title("Hückel Fourier R² (mean ± std)")
    ax.set_ylim(-0.02, 1.0)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Panel 3: Label probe accuracy with error bars
    ax = axes[2]
    for label, data, color in [("Main", main_data, "steelblue"), ("Control", control_data, "tomato")]:
        if data is None or not data["label_probe_per_layer"]:
            continue
        arr = np.array(data["label_probe_per_layer"])
        layers = np.arange(arr.shape[1])
        means = arr.mean(axis=0)
        stds  = arr.std(axis=0)
        ax.errorbar(layers, means, yerr=stds, color=color, marker="o", markersize=8,
                    linewidth=2, capsize=5, label=label)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Label probe accuracy")
    ax.set_title("Linear probe (mean ± std)")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.suptitle("Hückel Grokking: Multi-Seed Aggregation", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved multi-seed summary to {out_path}")
    plt.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--main_pattern",    default="runs/main_seed*")
    p.add_argument("--control_pattern", default="runs/control_seed*")
    p.add_argument("--out", default="multi_seed_summary.png")
    args = p.parse_args()

    main_data    = aggregate(args.main_pattern,    "MAIN (real labels)")
    control_data = aggregate(args.control_pattern, "CONTROL (shuffled labels)")
    plot_multi_seed(main_data, control_data, args.out)

    with open("multi_seed_summary.json", "w") as f:
        json.dump({"main": main_data, "control": control_data}, f, indent=2)
    print("Saved summary to multi_seed_summary.json")
