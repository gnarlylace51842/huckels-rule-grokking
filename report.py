"""
Print concise summary of an experiment run.
"""
import json
from pathlib import Path


def summarize(run_dir: str = "runs/main"):
    print(f"=== Run: {run_dir} ===")

    log_path = Path(run_dir) / "log.json"
    if log_path.exists():
        log = json.load(open(log_path))
        if log:
            last = log[-1]
            best_test = max(log, key=lambda e: e["test_acc"])
            print(f"Training: {len(log)} eval points, final step {last['step']}")
            print(f"  Final  train_acc={last['train_acc']:.3f}  test_acc={last['test_acc']:.3f}")
            print(f"  Best test_acc: {best_test['test_acc']:.3f} at step {best_test['step']}")

    fourier_path = Path(run_dir) / "fourier_results.json"
    if fourier_path.exists():
        fourier = json.load(open(fourier_path))
        print(f"\nFourier R² (representation variance explained):")
        print(f"  {'Layer':<8} {'cos_k1 (Hückel mod-4)':>22} {'cos_k2 (parity mod-2)':>22}")
        for r in fourier:
            print(f"  {r['layer']:<8} {r['cos_k1']:>22.4f} {r['cos_k2']:>22.4f}")

    probe_path = Path(run_dir) / "probe_results.json"
    if probe_path.exists():
        probe = json.load(open(probe_path))
        print(f"\nLinear probing:")
        print(f"  {'Layer':<8} {'label_acc':>10} {'n_pi_class':>11} {'n_pi_R²':>10}")
        for r in probe:
            print(f"  {r['layer']:<8} {r['label_acc']:>10.3f} {r['npi_class_acc']:>11.3f} {r['npi_r2']:>10.3f}")
    print()


if __name__ == "__main__":
    import sys
    runs = sys.argv[1:] if len(sys.argv) > 1 else ["runs/main", "runs/control"]
    for r in runs:
        if Path(r).exists():
            summarize(r)
