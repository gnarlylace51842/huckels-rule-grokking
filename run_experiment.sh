#!/bin/bash
# Full experiment pipeline: data -> train main + control -> analyze -> compare
set -e

N_STEPS=${N_STEPS:-8000}
EVAL_EVERY=${EVAL_EVERY:-200}
WD=${WD:-1.0}
D_MODEL=${D_MODEL:-64}

echo "=== Hückel Rule Grokking Experiment ==="
echo "  steps=$N_STEPS, eval_every=$EVAL_EVERY, weight_decay=$WD, d_model=$D_MODEL"
echo ""

# 1. Generate dataset
echo "[1/4] Generating dataset..."
python3 dataset.py

# 2. Train main + control in parallel
echo ""
echo "[2/4] Training main experiment (real labels)..."
python3 train.py --n_steps $N_STEPS --eval_every $EVAL_EVERY \
    --weight_decay $WD --d_model $D_MODEL --out_dir runs/main &
MAIN_PID=$!

echo "[3/4] Training control (shuffled labels) — runs in parallel..."
python3 train.py --n_steps $N_STEPS --eval_every $EVAL_EVERY \
    --weight_decay $WD --d_model $D_MODEL --out_dir runs/control --shuffle_labels &
CTRL_PID=$!

wait $MAIN_PID
wait $CTRL_PID

# 3. Analyze each run
echo ""
echo "[4/4] Running mechanistic analysis..."
python3 analyze.py --run_dir runs/main
python3 analyze.py --run_dir runs/control

# 4. Generate comparison plot
python3 compare.py --main runs/main --control runs/control --out comparison.png

echo ""
echo "Done. Outputs:"
echo "  runs/main/training_curve.png    — main grokking trajectory"
echo "  runs/main/fourier_analysis.png  — Hückel-rule cos(πn_π/2) emergence per layer"
echo "  runs/main/probe_results.png     — linear probes for label & n_π"
echo "  runs/main/fourier_space.png     — PCA of final representations colored by n_π"
echo "  runs/control/*                  — shuffled-label control plots"
echo "  comparison.png                  — side-by-side main vs control"
