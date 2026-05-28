"""
Compare main experiment (real labels) vs control (shuffled labels).
Generates side-by-side plots demonstrating:
  - Main run learns Hückel's rule (Fourier cos_k1 grows across layers)
  - Control run does not (Fourier alignment stays near zero)
"""

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def load_run(run_dir: str) -> dict:
    out = {}
    for f in ["log.json", "fourier_results.json", "probe_results.json"]:
        p = Path(run_dir) / f
        if p.exists():
            with open(p) as fh:
                out[f.replace(".json", "")] = json.load(fh)
    return out


def compare_runs(main_dir: str = "runs/main", control_dir: str = "runs/control",
                 out_path: str = "comparison.png"):
    main    = load_run(main_dir)
    control = load_run(control_dir)

    fig, axes = plt.subplots(2, 3, figsize=(17, 9))

    # --- Top-left: training curves ---
    ax = axes[0, 0]
    for label, data, color in [("Main", main, "steelblue"), ("Control (shuffled)", control, "tomato")]:
        if "log" not in data:
            continue
        steps = [e["step"] for e in data["log"]]
        train = [e["train_acc"] for e in data["log"]]
        test  = [e["test_acc"]  for e in data["log"]]
        ax.plot(steps, train, color=color, linestyle="-",  alpha=0.7, label=f"{label} train")
        ax.plot(steps, test,  color=color, linestyle="--", alpha=0.9, label=f"{label} test")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Accuracy")
    ax.set_title("Training curves")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)

    # --- Top-middle: Fourier cos_k1 across layers ---
    ax = axes[0, 1]
    for label, data, color in [("Main", main, "steelblue"), ("Control", control, "tomato")]:
        if "fourier_results" not in data:
            continue
        layers = [r["layer"] for r in data["fourier_results"]]
        cos_k1 = [r["cos_k1"] for r in data["fourier_results"]]
        ax.plot(layers, cos_k1, "s-", color=color, linewidth=2, markersize=10, label=label)
    ax.set_xlabel("Layer")
    ax.set_ylabel(r"$R^2$ of cos($\pi \cdot n_\pi/2$)")
    ax.set_title("Hückel-rule Fourier structure across layers (final)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.02, 1.0)

    # --- Top-right: Fourier R² trajectory over training ---
    ax = axes[0, 2]
    for label, data, color in [("Main", main, "steelblue"), ("Control", control, "tomato")]:
        if "log" not in data or not data["log"] or "fourier_r2_per_layer" not in data["log"][0]:
            continue
        steps = [e["step"] for e in data["log"]]
        r2_final = [e["fourier_r2_per_layer"][-1] for e in data["log"]]
        ax.plot(steps, r2_final, "-", color=color, linewidth=2, label=label)
    ax.set_xlabel("Training step")
    ax.set_ylabel(r"$R^2$ of cos($\pi \cdot n_\pi/2$) [final layer]")
    ax.set_title("Hückel structure emerging during training")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.02, 1.0)

    # Hide unused bottom-middle slot
    axes[1, 2].axis("off")

    # --- Bottom-left: label probe accuracy ---
    ax = axes[1, 0]
    for label, data, color in [("Main", main, "steelblue"), ("Control", control, "tomato")]:
        if "probe_results" not in data:
            continue
        layers = [r["layer"] for r in data["probe_results"]]
        acc    = [r["label_acc"] for r in data["probe_results"]]
        ax.plot(layers, acc, "o-", color=color, linewidth=2, markersize=8, label=label)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Label probe accuracy")
    ax.set_title("Linear probe: aromaticity label")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)

    # --- Bottom-middle: n_pi regression probe (R²) ---
    ax = axes[1, 1]
    for label, data, color in [("Main", main, "steelblue"), ("Control", control, "tomato")]:
        if "probe_results" not in data:
            continue
        layers = [r["layer"] for r in data["probe_results"]]
        r2     = [r["npi_r2"] for r in data["probe_results"]]
        ax.plot(layers, r2, "o-", color=color, linewidth=2, markersize=8, label=label)
    ax.set_xlabel("Layer")
    ax.set_ylabel(r"$n_\pi$ regression $R^2$")
    ax.set_title(r"Linear probe: $n_\pi$ as continuous quantity")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color="gray", linestyle="--", alpha=0.5)

    plt.suptitle("Hückel Rule Grokking: Main vs Shuffled-Label Control", fontsize=14, y=1.00)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved comparison plot to {out_path}")
    plt.close()


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--main",    default="runs/main")
    p.add_argument("--control", default="runs/control")
    p.add_argument("--out",     default="comparison.png")
    args = p.parse_args()
    compare_runs(args.main, args.control, args.out)
