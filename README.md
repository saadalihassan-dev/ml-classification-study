# Honest ML Classification Study

Logistic regression vs. random forest on the Wisconsin breast cancer
dataset — built as a **methodology study**. The scores on this dataset are
easy; getting them *honestly* is the point. Every number below comes from
running `run_study.py` with a fixed seed (42) and a fixed split, and the
full machine-readable output is in [`results/metrics.json`](results/metrics.json).

This is also a learning project: `LEARN.md` teaches each concept through
the code, including a deliberate demonstration of how data leakage
manufactures fake performance.

## Problem and data

Binary classification: predict whether a breast mass is **malignant**
(positive class) or benign from 30 numeric features — mean, standard
error, and "worst" (largest) values of 10 cell-nucleus characteristics
(radius, texture, perimeter, area, smoothness, compactness, concavity,
concave points, symmetry, fractal dimension) measured from digitized
fine-needle aspirate images.

- Source: `sklearn.datasets.load_breast_cancer` (built into scikit-learn,
  no download needed)
- 569 samples, 30 features, 37.3% malignant (212 malignant / 357 benign)

## Method

1. **Stratified 80/20 split** (`random_state=42`): 455 train / 114 test,
   class ratio preserved in both parts.
2. **5-fold cross-validation on the training set only** for model
   comparison. The test set is touched once, at the end.
3. **Pipelines prevent leakage:** logistic regression is wrapped in
   `Pipeline([StandardScaler, LogisticRegression])`, so during CV the
   scaler is refit on each training fold alone. Random forest is used
   without scaling — tree splits depend on feature order, not scale.
4. **Metrics:** ROC-AUC, accuracy, precision, recall, F1, confusion
   matrix. Positive = malignant, so recall = sensitivity (share of
   malignant cases caught).
5. **Permutation importance** on the test set (20 repeats, ROC-AUC drop)
   for model-agnostic feature attribution.

## Results (held-out test set, n = 114)

| Model | CV ROC-AUC (train) | Test ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Logistic regression | 0.9958 ± 0.005 | **0.9960** | 0.9649 | 0.9750 | 0.9286 | 0.9512 |
| Random forest | 0.9880 ± 0.007 | 0.9944 | **0.9737** | **1.0000** | 0.9286 | **0.9630** |

Confusion matrices (rows = actual benign/malignant, columns = predicted):

- Logistic regression: `[[71, 1], [3, 39]]` — 1 false alarm, 3 missed malignancies
- Random forest: `[[72, 0], [3, 39]]` — 0 false alarms, 3 missed malignancies

![ROC curves](figures/roc_curves.png)
![Confusion matrices](figures/confusion_matrices.png)

**Reading the result:** the two models are statistically
indistinguishable here — the CV gap (0.996 vs 0.988) is within fold noise
for a 455-sample training set, and both miss the same 3 of 42 malignant
test cases at the default 0.5 threshold. The honest conclusion is "both
work; the dataset is nearly linearly separable," not "model X wins."

### The threshold is a decision, not a default

| Model | Threshold | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic regression | 0.3 | 0.976 | 0.976 | 0.976 |
| Logistic regression | 0.5 | 0.975 | 0.929 | 0.951 |
| Logistic regression | 0.7 | 1.000 | 0.905 | 0.950 |
| Random forest | 0.3 | 0.951 | 0.929 | 0.940 |
| Random forest | 0.5 | 1.000 | 0.929 | 0.963 |
| Random forest | 0.7 | 1.000 | 0.833 | 0.909 |

Lowering the threshold catches more malignancies (recall ↑) at the cost
of more false alarms (precision ↓). In a screening context, a missed
malignancy is far costlier than a false alarm, so a lower threshold would
be the defensible choice. **Caveat:** this sweep is shown on the test set
to display the tradeoff's shape. In real work the threshold must be
chosen on validation data (e.g., CV on the training set) — picking it on
the test set is itself a form of leakage.

### Feature importance — and its trap

![Permutation importance](figures/permutation_importance.png)

The "worst" (largest-value) features dominate for both models — worst
area, worst concave points, worst perimeter/radius, worst symmetry —
which matches the clinical intuition that the most abnormal cells carry
the signal. But note the small magnitudes (top drop ≈ 0.01 AUC): the 30
features are heavily correlated (radius/perimeter/area are near-duplicates
of each other), so shuffling one feature barely hurts — its correlated
twins compensate. Permutation importance *understates* importance under
correlation; the ranking is informative, the absolute values are not the
whole story.

## What would go wrong: data leakage

Two demonstrations, both in `src/study.py` and covered by tests.

**1. Selection leakage on pure noise (simulated, dramatic).** 200 samples
× 500 random features, random labels — there is *no signal*. Honest
cross-validation (feature selection inside the pipeline) reports
ROC-AUC **0.479**, correctly finding nothing. Fit `SelectKBest` on the
full dataset first — letting it peek at every label to pick the 10
"best" noise features — and the same cross-validation reports
**0.726**. Leakage manufactured a publishable-looking result from noise:
**+0.247 AUC of pure fiction.**

**2. Preprocessing leakage on the real data (mild here).** Fitting
feature selection + scaling on all 569 rows before splitting, vs. the
honest pipeline: test ROC-AUC 0.9974 vs 0.9974 — **no measurable
inflation on this dataset**. The signal is so strong and feature
selection so stable that the leak has nothing to exploit. That is luck,
not safety: the bias grows as samples shrink and features weaken, and
you cannot know its size in advance. Pipelines cost nothing and remove
the question entirely.

## Reproduce

```bash
pip install -r requirements.txt
python run_study.py        # writes figures/ and results/metrics.json
python -m pytest tests/ -v # 6 tests, all deterministic (seed 42)
```

Developed with Python 3.12, scikit-learn 1.9.1, NumPy 2.5.5,
matplotlib 3.11.2.

## Layout

```
run_study.py          entry point: evaluate, demo leakage, write outputs
src/study.py          data loading, models, evaluation, leakage demos
src/plotting.py       ROC / confusion matrix / importance figures
tests/test_study.py   pipeline, metric-floor, and leakage-direction tests
figures/              generated PNGs
results/metrics.json  full numeric output of the run
LEARN.md              concept walkthrough + interview Q&A
```

## Limitations (stated plainly)

- One test split of 114 samples: metric differences of ±0.01 are noise.
  CV estimates on the training set are the more reliable comparison.
- This is a curated benchmark dataset, not clinical data; nothing here
  is a medical claim.
- No hyperparameter tuning was performed (deliberate scope): defaults
  plus `max_iter=1000` for logistic regression, 300 trees for the
  forest. Tuning would need nested CV to stay honest.
- The decision threshold was not optimized; see the tradeoff discussion
  above.
