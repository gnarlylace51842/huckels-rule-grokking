# Do Transformers Learn Hückel's Rule? Generalization Beyond Token Statistics and the Layerwise Emergence of an Aromaticity Discriminant

**Dylan Ashraf**

---

## Abstract

Hückel's rule states that a planar, fully conjugated ring is aromatic when it holds 4*n*+2 π electrons and antiaromatic when it holds 4*n*. Stated this way the rule is a fact of chemistry; stated as "(*n*<sub>π</sub> mod 4) = 2 → aromatic," it is a problem in modular arithmetic — the same class of problem on which the *grokking* phenomenon and its mechanistic explanation through Fourier features were first established. We ask whether a small transformer, shown only Kekulé-form SMILES strings and binary aromatic/antiaromatic labels (never the π-electron count itself), learns the rule, and if so, how it represents it internally. Across three seeds, a two-layer, 71k-parameter transformer reaches 95.3% ± 0.9% test accuracy. Its real signature appears under a molecule-level train/test split, where every test molecule is unseen during training: the transformer holds 84.0% ± 5.1%, while a random forest that *ties it* on the easier split collapses to chance (49.2% ± 4.0%), as do logistic regression and SVM baselines built on token counts. Mechanistically, the aromaticity discriminant cos(π·*n*<sub>π</sub>/2) is nearly absent from the token embeddings (variance explained *R*² = 0.03) and is constructed across the transformer blocks (*R*² = 0.89 at the output), a pattern confirmed by per-layer linear probing and by a principal-component projection in which a single axis (99% of variance) separates aromatic from antiaromatic compounds regardless of ring size. Shuffled-label controls exhibit none of this structure (*R*² = 0.002). We did **not** observe classical grokking: there is no delayed generalization phase transition; the model generalizes within a few hundred steps. We discuss why this task generalizes too readily for grokking to appear, and why the central result — generalization of a modular rule beyond surface token statistics, together with a layerwise-emergent discriminant — is the more defensible contribution.

**Keywords:** Hückel's rule; aromaticity; transformer; mechanistic interpretability; grokking; modular arithmetic; SMILES; generalization; Fourier analysis; cheminformatics

---

## 1. Introduction

Aromaticity is one of the organizing concepts of organic chemistry. Benzene (6 π electrons) is unusually stable; cyclobutadiene (4 π electrons) is unusually reactive. Erich Hückel explained the pattern in 1931 [1]: a planar, fully conjugated, monocyclic system is **aromatic** if its π-electron count is 4*n*+2 and **antiaromatic** if it is 4*n*. Benzene (6 = 4·1+2), naphthalene (10), and [18]annulene (18) are aromatic; cyclobutadiene (4), cyclooctatetraene (8), and [12]annulene (12) are antiaromatic.

The same rule can be written as a statement about residues modulo 4:

$$\text{aromatic} \iff n_\pi \bmod 4 = 2, \qquad \text{antiaromatic} \iff n_\pi \bmod 4 = 0.$$

This is exactly the structure of the algorithmic tasks — modular addition and related operations — on which two influential results in machine learning were built. Power et al. [2] showed that small transformers trained on modular arithmetic exhibit *grokking*: training accuracy saturates early, test accuracy lingers at chance for a long time, and then, far later in training, generalization appears abruptly. Nanda et al. [3] then opened these networks and found that the generalizing solution represents inputs through **Fourier features** — sines and cosines of the input residues — which the network combines to implement the modular operation.

These two results motivate a natural question. If Hückel's rule is modular arithmetic dressed in chemical notation, does a transformer trained to classify aromaticity (a) learn it, (b) grok it in the Power et al. sense, and (c) represent it through the kind of periodic features Nanda et al. described? The only prior machine-learning treatment of aromaticity we are aware of is a support-vector classifier from the QSAR literature [4], which reports predictive accuracy but offers no analysis of *how* the rule is represented and does not consider grokking.

We report a partial and, we think, honest answer. The transformer **learns** the rule and, crucially, **generalizes** it to molecules it never saw in training — something the strongest non-neural baseline cannot do. Internally, the network builds the discriminating feature up across its layers rather than reading it off the input. But it does **not** grok: there is no delayed phase transition. We therefore frame the contribution around generalization and mechanism, not around grokking, and we are explicit throughout about the places where the chemistry-to-arithmetic analogy is thinner than it first appears (Section 6).

---

## 2. Background

**Hückel's rule and π-electron counting.** For a monocyclic conjugated ring, each carbon in the conjugated path contributes one π electron, so an *n*-membered carbocyclic annulene has *n*<sub>π</sub> = *n*. Five-membered heteroaromatics (pyrrole, furan, thiophene) reach six π electrons because the heteroatom donates a lone pair. The rule applies cleanly only to planar, fully conjugated, monocyclic systems; fused polycyclics such as pyrene satisfy the count yet require perimeter arguments, and we exclude them deliberately (Section 3).

**Grokking.** "Grokking" [2] denotes delayed generalization: a model first memorizes its training set (train accuracy → 100%, test accuracy ≈ chance), and only after a long continued-training period does test accuracy rise. It is most reliably produced on small algorithmic datasets with strong weight decay.

**Mechanistic interpretability and Fourier features.** Nanda et al. [3] showed that for modular addition the grokked network embeds each input token *a* as a vector built from {cos(2π*ka*/p), sin(2π*ka*/p)} for a few frequencies *k*, and that these features are causally responsible for the modular computation. Our analysis adapts their method: we ask how much of a representation's variance lies along the periodic function of *n*<sub>π</sub> that corresponds to Hückel's rule.

---

## 3. Methods

### 3.1 Dataset

We restrict the dataset to systems where Hückel's rule applies unambiguously: monocyclic carbocyclic annulenes [4] through [22] and a set of six-π-electron heterocycles (benzene, pyridine, pyrimidine, pyrazine, triazine, pyridazine, pyrrole, furan, thiophene, imidazole, oxazole, thiazole, isoxazole, isothiazole). Each base molecule is decorated with chemically inert substituents (methyl, ethyl, propyl, halogens, hydroxyl, amino) that do not change the ring π count, giving diversity in surface form at fixed *n*<sub>π</sub>. Polycyclic aromatics are deliberately excluded because they break the naive rule and would introduce label contradictions (e.g., pyrene has *n*<sub>π</sub> = 16 yet is aromatic).

Every molecule is written in **Kekulé form** (uppercase atoms, explicit double bonds, e.g. benzene as `C1=CC=CC=C1`). This matters: ordinary SMILES denote aromatic atoms with lowercase letters (`c1ccccc1`), and that lowercasing is itself the output of an aromaticity perception algorithm — leaving it in would hand the model the answer. Each molecule is expanded into up to nine randomized-order Kekulé SMILES strings as augmentation. After de-duplication and validity checks (RDKit [7]), the dataset contains **729 SMILES strings spanning 103 distinct molecules** across the ten even values *n*<sub>π</sub> ∈ {4, 6, …, 22}, with each label verified consistent with *n*<sub>π</sub> mod 4. The π-electron count is **never** provided to the model.

### 3.2 Tokenizer and model

A character-level tokenizer with multi-character atom handling (e.g. `Br`, `[nH]`) yields a small vocabulary. The model is a standard pre-norm transformer encoder: token + learned positional embeddings, two blocks (four heads, *d*<sub>model</sub> = 64, feed-forward width 128, GELU), mean-pooling over non-padding tokens, and a linear binary head — about **71,000 parameters**. Mean-pooling, rather than a CLS token, was chosen because the task reduces to a counting operation, for which averaging is a more natural aggregation.

### 3.3 Training

Full-batch AdamW (learning rate 1×10⁻³, weight decay 0.3, betas (0.9, 0.98)), 200-step linear warmup followed by a flat learning rate, 6,000 steps, on Apple-silicon MPS in float32. A flat (not decaying) schedule is used because grokking-style dynamics, if present, can appear long after the loss plateaus, and learning-rate decay would suppress them. Each run takes roughly twelve minutes. All headline numbers are reported as mean ± standard deviation over three seeds {42, 1234, 9999}.

### 3.4 Train/test splits

We evaluate under two regimes.

- **Stratified SMILES split.** For each molecule, half of its randomized SMILES variants go to training and half to test. Every molecule is represented in both sets through *different* string encodings. This asks whether the model can map surface-different SMILES of a known molecule to the correct class.
- **Molecule-level split.** Whole molecules are assigned to train or test; no test molecule (in any SMILES form) appears in training. This is the stricter test of whether the model has learned the *rule* rather than memorized molecule-specific patterns.

### 3.5 Analysis

After training we extract the pooled representation at each layer (embedding output through final block). For each layer we compute the fraction of representation variance explained by the **Hückel discriminant** cos(π·*n*<sub>π</sub>/2) — the periodic function of *n*<sub>π</sub> whose sign is exactly the aromatic/antiaromatic label. (Because all *n*<sub>π</sub> are even, sine terms and the higher cosine harmonic vanish identically; this collinearity is discussed in Section 6.) We additionally fit per-layer linear probes for the binary label and for *n*<sub>π</sub> as a continuous quantity (ridge regression, *R*²), and visualize final-layer representations with PCA.

### 3.6 Baselines and control

As non-neural baselines we train logistic regression, RBF- and degree-2-polynomial SVMs, and a 200-tree random forest on **bag-of-token-count** features (how many times each token appears in a SMILES string), under both splits. As a control for the entire pipeline we re-run training with **shuffled labels**: the model can still memorize the training set but no learnable rule connects structure to label, so any apparent Hückel structure in the representations would indicate an artifact of the analysis rather than a genuine finding.

---

## 4. Results

### 4.1 The model learns the rule but does not grok

![Training curves](figures/fig1_training_curves.png)

**Figure 1. Training dynamics of the main model (representative seed).** Top: train accuracy (blue) saturates at 100% within a few hundred steps and test accuracy (orange) rises essentially in lockstep, plateauing near 0.9. Bottom: cross-entropy loss (log scale). There is **no** extended interval of memorization-without-generalization and no delayed jump in test accuracy — i.e., no grokking. The brief dips are transient instabilities induced by the high weight decay, from which the model recovers. Compared against the shuffled-label control, which never exceeds chance, this confirms the model is learning a real structure-to-label mapping rather than memorizing.

Across three seeds the model reaches **95.3% ± 0.9%** test accuracy (best) on the stratified split with 100% training accuracy. The shuffled-label control reaches 100% training accuracy but only **51.1% ± 0.8%** test accuracy — chance — confirming that generalization on the real task is driven by learnable structure. The absence of a grokking phase transition (Figure 1) is consistent and is itself a finding: this task generalizes too readily to exhibit the memorize-then-grok dynamic (Section 6).

### 4.2 Generalization beyond token statistics: the central result

![Baselines vs transformer](figures/fig2_baselines_vs_transformer.png)

**Figure 2. Transformer versus count-based baselines under two split conditions (mean ± SD over three seeds; dashed line = chance).** On the stratified SMILES split (blue), a random forest on bag-of-token counts ties the transformer (≈0.95 each): the token vocabulary is informative enough that memorizing count patterns suffices when every molecule is seen in some form during training. On the molecule-level split (orange), where test molecules are entirely unseen, **all four count-based baselines fall to chance** (random forest 0.49 ± 0.04; logistic regression and SVMs 0.40–0.44), while the transformer holds at **0.84 ± 0.05**. The 35-point gap on the strict split is the paper's central result: the baselines memorize molecule-specific token patterns, whereas the transformer has learned a rule that transfers to new molecules.

This comparison reframes what the transformer contributes. On the easy split it is not better than a random forest — both can solve the task from counts. Its value is visible only under the strict split: it is the **only** model tested that generalizes the rule to unseen molecules.

### 4.3 Robustness across seeds

![Multi-seed stratified](figures/fig3_multiseed_stratified.png)

**Figure 3. Three-seed aggregation, stratified split.** Left: final test accuracy clusters tightly for the main model (0.93 ± 0.01) and at chance for the control (0.51 ± 0.01). Center: variance explained by the Hückel discriminant cos(π·*n*<sub>π</sub>/2) per layer — near zero at the embeddings, rising to 0.89 ± 0.02 at the output for the main model, flat near zero for the control. Right: per-layer linear-probe accuracy for the binary label — the main model becomes linearly separable (0.97) by the first block, while the control degrades with depth. Error bars are standard deviation over seeds.

![Multi-seed molecule split](figures/fig4_multiseed_molsplit.png)

**Figure 4. Three-seed aggregation, molecule-level split.** Same panels as Figure 3 for the stricter split. The Hückel discriminant still emerges across layers (center; 0.53 ± 0.07 at the output) and the label remains linearly decodable (right; 0.87), though both are weaker than under the stratified split because the model has less information per generalization target. The control (chance accuracy, no Fourier structure) is shown for reference. That substantial structure survives the strict split is what distinguishes the transformer from the baselines of Figure 2.

### 4.4 Mechanism: a layerwise-emergent discriminant

![Fourier across layers](figures/fig5_fourier_layers.png)

**Figure 5. Fourier structure across layers (representative seed, stratified split).** The blue curve is the fraction of representation variance explained by the Hückel discriminant cos(π·*n*<sub>π</sub>/2); it climbs from 0.03 at the token embeddings to 0.84 at the output. The orange curve (the higher harmonic cos(π·*n*<sub>π</sub>), corresponding to parity-of-*n*<sub>π</sub>) is identically zero because all *n*<sub>π</sub> are even. The discriminant is therefore **not present in the input representation** and is **constructed by the transformer blocks**.

![Fourier trajectory](figures/fig6_fourier_trajectory.png)

**Figure 6. Emergence of the discriminant during training (representative seed).** Variance explained by cos(π·*n*<sub>π</sub>/2) at each layer versus training step. Before training (step 0) all layers are near zero. Within roughly 200 steps — during learning-rate warmup — the transformer blocks (layers 1–3) jump to *R*² ≈ 0.7 and then plateau; the embedding layer (dark, bottom) stays near zero throughout. The transient collapses near steps 2,000 and 3,700 are the weight-decay instabilities also visible in Figure 1, after which the structure re-forms. The discriminant emerges quickly and stably — again, not the delayed onset characteristic of grokking.

![PCA of representations](figures/fig7_pca.png)

**Figure 7. Principal-component projection of final-layer representations (representative seed).** Each point is a molecule; color encodes *n*<sub>π</sub> (4–22), marker shape encodes the true class (circle = aromatic, square = antiaromatic). The first principal component captures 99% of the variance and cleanly separates aromatic (left) from antiaromatic (right) **regardless of ring size**: molecules with *n*<sub>π</sub> = 6, 10, 14, 18, 22 (all aromatic) collapse together despite differing in size, and likewise for the antiaromatic 4, 8, 12, 16, 20. The network has folded ten distinct π-electron counts onto the single binary axis defined by *n*<sub>π</sub> mod 4 — a direct visualization of the rule.

The linear-probe results complete the mechanistic picture. Under the stratified split, the embedding layer encodes *n*<sub>π</sub> as a near-perfect continuous quantity (ridge *R*² = 0.99) — unsurprising, since SMILES length tracks ring size — but this continuous information is progressively *compressed* into the binary discriminant with depth (*R*² for *n*<sub>π</sub> falls to 0.79 at the output as label separability rises to 0.97). In other words, the network discards the magnitude of *n*<sub>π</sub> and keeps only its residue mod 4, which is precisely what Hückel's rule requires.

### 4.5 The control shows none of this

In every analysis the shuffled-label control behaves as a null result: chance test accuracy, Hückel-discriminant *R*² of 0.002 ± 0.003 at the output (versus 0.89 for the main model — a ratio of roughly 400×), and label-probe accuracy that *decreases* with depth rather than increasing. This rules out the possibility that the Fourier structure is an artifact of the architecture or the analysis method; it appears only when a learnable rule connects structure to label.

---

## 5. What would "grokking" have required, and why we don't claim it

We ran the experiment in the regime where grokking is reported — small dataset, high weight decay, long flat-LR training — and did not see it. The defining signature, a long plateau of chance test accuracy followed by an abrupt rise, never occurred: test accuracy tracks training accuracy from the first few hundred steps (Figures 1, 6). We take this at face value rather than relabeling rapid generalization as grokking. The likely reason is given in Section 6. We report the negative result because it is informative: not every task whose *solution* has modular structure exhibits the *training dynamics* of the algorithmic tasks where grokking was discovered.

---

## 6. Discussion and limitations

**The central result is generalization, not grokking.** The strongest, most defensible finding is Figure 2: under a molecule-level split the transformer generalizes the rule to unseen molecules (0.84) while every count-based baseline collapses to chance (≤0.49). This isolates genuine rule-learning from token-pattern memorization, and it does not depend on any claim about training dynamics.

**Mod-4 in name, mod-2 in effect.** Because all molecules in the dataset have *even* π-electron counts, the only residues that occur are 0 and 2, so the operative distinction is the parity of *n*<sub>π</sub>/2 — a mod-2 problem. The single Fourier component that matters, cos(π·*n*<sub>π</sub>/2), is correspondingly the *only* non-trivial one (its higher harmonic and all sine terms vanish). The rich multi-frequency Fourier geometry that made the Nanda et al. result striking is therefore not present here; our analysis recovers one component, not a basis. A dataset including odd-electron radicals or cationic/anionic rings (which realize *n*<sub>π</sub> mod 4 ∈ {1, 3}) would be required to test the full mod-4 structure, and is the most valuable next step.

**Partial circularity of the output-layer number.** The model is trained to output the label, and the label is the sign of cos(π·*n*<sub>π</sub>/2); a high *R*² at the *final* layer is therefore close to tautological. What is not tautological, and is the substantive mechanistic claim, is the *layerwise* pattern (Figures 5, 6): the discriminant is absent from the input embeddings (*R*² = 0.03) and is built up by the blocks, with the magnitude of *n*<sub>π</sub> being actively discarded (Section 4.4). The control further shows the structure is not an artifact.

**The dataset is idealized.** Annulenes [4]–[22] are convenient because their π counts are unambiguous, but the larger members are largely hypothetical or non-planar in reality, and we excluded fused polycyclics to keep the rule well-defined. The model has therefore learned "ring-size parity in idealized conjugated rings," which is narrower than "aromaticity in real molecules." Extending to a curated set of experimentally characterized compounds — accepting the resulting label noise — would strengthen the chemical claim.

**Scope of the contribution.** Grokking has by now been demonstrated on many tasks, and parity is itself a known substrate; even had we observed grokking here, it would be an additional data point rather than a new phenomenon. We accordingly position this work as a clean, controlled case study: a named scientific principle, reframed as modular arithmetic, that a transformer learns and *generalizes*, with an interpretable layerwise mechanism — and an honest negative result on the training dynamics.

---

## 7. Conclusion

A 71k-parameter transformer, given only Kekulé SMILES and binary aromaticity labels, learns Hückel's rule well enough to generalize it to molecules it never saw — reaching 84% on a strict molecule-level split where count-based baselines, including a random forest that matches it on the easy split, fall to chance. Internally the network does not read aromaticity off its inputs; it constructs the discriminant cos(π·*n*<sub>π</sub>/2) across its layers, discarding the magnitude of the π count and keeping only its residue, and a single principal component recovers the rule visually. Shuffled-label controls show none of this. We did not observe grokking, and we do not claim it. What we do claim — rule generalization beyond surface token statistics, with a layerwise-emergent and interpretable discriminant — is supported by the data and, we hope, useful as a compact example of a chemical law learned and mechanistically located inside a neural network.

---

## Data and Code Availability

All data, training and analysis scripts, trained-model logs, and the code to regenerate every figure in this paper are available at:

**`https://github.com/<username>/huckels-rule-grokking`**

The repository includes the dataset generator (`dataset.py`), tokenizer (`tokenizer.py`), model (`model.py`), training loop with per-step Fourier tracking (`train.py`), mechanistic analysis (`analyze.py`), baselines (`baseline.py`), multi-seed aggregation (`aggregate.py`), and a single command (`run_experiment.sh`) that reproduces the main and control runs. Experiments run in about twelve minutes per seed on an Apple M4 Max (MPS, float32).

---

## References

[1] E. Hückel. "Quantentheoretische Beiträge zum Benzolproblem." *Zeitschrift für Physik* **70**, 204–286 (1931).

[2] A. Power, Y. Burda, H. Edwards, I. Babuschkin, V. Misra. "Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets." *arXiv:2201.02177* (2022).

[3] N. Nanda, L. Chan, T. Lieberum, J. Smith, J. Steinhardt. "Progress Measures for Grokking via Mechanistic Interpretability." *International Conference on Learning Representations* (2023). *arXiv:2301.05217*.

[4] C. Nantasenamat et al. "Prediction of aromaticity using support vector machines and QSAR descriptors." QSAR/cheminformatics literature (2007). *[bibliographic details to be verified before submission].*

[5] A. Vaswani et al. "Attention Is All You Need." *Advances in Neural Information Processing Systems* (2017).

[6] D. Weininger. "SMILES, a chemical language and information system. 1. Introduction to methodology and encoding rules." *Journal of Chemical Information and Computer Sciences* **28**(1), 31–36 (1988).

[7] G. Landrum et al. *RDKit: Open-source cheminformatics.* https://www.rdkit.org

---

*Note for the author: reference [4] is reconstructed from memory and its exact title, authors, and venue should be verified before submission. The repository URL placeholder `<username>` should be replaced with the actual GitHub account once the repo is pushed.*
