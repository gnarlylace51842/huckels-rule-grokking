# huckels-rule-grokking

Code, data, and results for the project *"Do Transformers Learn Hückel's Rule?"* —
a small transformer trained to classify aromaticity from molecular structure, and a
mechanistic look at what it learns.

The question that started this: Hückel's rule says a conjugated ring is aromatic
with 4n+2 π electrons and antiaromatic with 4n. That's just `n_π mod 4` — the same
modular-arithmetic structure people have studied grokking on. So: train a small
transformer to call molecules aromatic or antiaromatic from their structure alone,
never telling it the electron count, and see what it learns.

Short version of what happened: it learns the rule and generalizes to molecules it
never saw (where bag-of-token baselines just memorize and fall apart), and you can
watch the aromaticity decision get built up layer by layer inside the network. It
does *not* grok in the textbook sense — no delayed phase transition — and the paper
is honest about that.

## Setup

```
pip install -r requirements.txt
```

You need RDKit, PyTorch, scikit-learn, matplotlib, numpy. Everything runs on a
laptop; I used an M4 Max via MPS, ~12 min per training run. CPU works too, just slower.

## Reproducing the results

The whole pipeline (data → train main + control → analyze → compare):

```
bash run_experiment.sh
```

Or step through it manually:

```
python3 dataset.py                              # builds data/molecules.csv
python3 train.py --out_dir runs/main            # main model
python3 train.py --out_dir runs/control --shuffle_labels   # control
python3 analyze.py --run_dir runs/main          # Fourier + probes + plots
python3 compare.py                              # main vs control figure
```

For the multi-seed numbers in the paper:

```
for s in 42 1234 9999; do
  python3 train.py --seed $s --out_dir runs/main_seed$s --eval_every 100
  python3 train.py --seed $s --out_dir runs/control_seed$s --shuffle_labels --eval_every 100
  python3 analyze.py --run_dir runs/main_seed$s
  python3 analyze.py --run_dir runs/control_seed$s
done
python3 aggregate.py
```

The molecule-level split (the strict generalization test) is just `--by_molecule`:

```
python3 train.py --seed 42 --by_molecule --out_dir runs/main_molsplit_seed42
```

Baselines (logistic regression / SVM / random forest on token counts):

```
python3 baseline.py                  # stratified split, full dataset
python3 baseline.py --by_molecule    # molecule-level split
python3 baseline.py --carbon_only    # drop heteroatoms (no token leakage)
```

## What's where

| file | what it does |
|------|--------------|
| `dataset.py`   | generates the molecule set (annulenes + heterocycles + substituted variants), Kekulé SMILES only |
| `tokenizer.py` | character-level SMILES tokenizer |
| `model.py`     | the transformer (2 layers, d_model 64, mean-pooled, ~71k params) |
| `train.py`     | full-batch training loop, logs accuracy + Fourier R² every eval |
| `analyze.py`   | per-layer Fourier analysis, linear probes, PCA, plots |
| `baseline.py`  | non-neural baselines for comparison |
| `aggregate.py` | rolls up multiple seeds into mean ± std + summary figure |
| `compare.py`   | main-vs-control comparison figure |
| `final_comparison.py` | the transformer-vs-baselines bar chart (Fig 2) |
| `report.py`    | prints the headline numbers for a run |

Figures used in the paper are in `figures/`. Per-run outputs (logs, checkpoints,
plots) land in `runs/`.

## A caveat on the chemistry

The dataset uses annulenes [4]–[22] because their π counts are unambiguous, but the
bigger ones are mostly hypothetical / non-planar in real life, and I left out fused
polycyclics (pyrene etc.) because they don't follow the simple rule. So this is
really "ring-size parity in idealized conjugated rings," not all of real-world
aromaticity. The `PAPER.md` discussion section goes into this.

## Note

The Kekulé form matters — don't switch the dataset back to lowercase aromatic SMILES.
RDKit's lowercase aromatic atoms are themselves the output of an aromaticity
perception step, so leaving them in lets the model read the answer straight off the
input instead of having to count electrons.
