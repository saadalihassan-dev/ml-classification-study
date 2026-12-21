# LEARN.md — the concepts behind this project

A walkthrough of every idea this repo uses, in the order the code uses
them, with the project's real numbers attached. Read this alongside
`src/study.py`. The goal: after working through it, you can defend every
line in an interview.

---

## 1. The setup: supervised binary classification

We have 569 labeled examples. Each is a 30-number feature vector
(cell-nucleus measurements) plus a label: malignant (212) or benign
(357). The task is to learn a function from features to a *probability*
of malignancy, then turn probabilities into decisions with a threshold.

Two habits to internalize immediately:

- **Models output scores/probabilities; thresholds make decisions.**
  Most evaluation confusion comes from mixing these up.
- **The positive class is a choice with consequences.** We set
  malignant = 1, so "recall" means "fraction of cancers caught." If we
  had flipped it, recall would mean "fraction of benign cases cleared" —
  a much less useful number. Always ask which class is positive before
  interpreting precision/recall.

## 2. Train/test discipline

The test set simulates *future, unseen* data. Every decision that uses
test information — fitting a scaler, selecting features, choosing a
threshold, picking the better model — makes the test score optimistic,
because the model has indirectly seen the exam questions.

Our protocol:

1. **Split first, stratify.** `train_test_split(..., stratify=y)` keeps
   the 37.3% malignant ratio in both parts (455 train / 114 test).
   Without stratification, a random split could skew the ratio and make
   metrics incomparable.
2. **Cross-validate on the training set only.** 5-fold CV: split the
   455 training rows into 5 parts, train on 4, validate on 1, rotate.
   The mean CV score estimates generalization; the standard deviation
   tells you how much to trust differences. Our CV ROC-AUCs: logistic
   regression 0.9958 ± 0.005, random forest 0.9880 ± 0.007. The gap is
   ~1.5 standard deviations — suggestive, not conclusive.
3. **Touch the test set once.** After CV-based decisions are frozen,
   score both models on the test set and report. If you then change
   anything because of the test result, the test set has become a
   validation set and you need a new one.

**Why not just use CV on everything and skip the test set?** CV reuses
data for both fitting and evaluation across folds; a final untouched
test set is the cleanest estimate of performance on truly new data, and
it's the number you can defend as "never seen during development."

## 3. Pipelines and leakage

**Leakage** = information from evaluation data influencing training.
The sneakiest kind is *preprocessing* leakage: fitting a scaler or
feature selector on the full dataset before splitting. The test rows'
values (and, for supervised selection, their labels) shape the
transformation the model trains on.

The fix is structural, not vigilance-based: put preprocessing **inside
a `Pipeline`**. Then `cross_val_score` and `fit` automatically refit the
preprocessing on training folds only:

```python
Pipeline([("scaler", StandardScaler()),
          ("clf", LogisticRegression(max_iter=1000))])
```

Our two demonstrations (in `src/study.py`, asserted in tests):

- **Real data, preprocessing leak:** honest 0.9974 vs leaky 0.9974 test
  ROC-AUC. Zero inflation *here* — the signal is overwhelming and the
  top-10 features are the same whether or not test rows vote. Lesson:
  leakage bias is data-dependent and unknowable in advance; the
  pipeline removes the risk at zero cost.
- **Pure noise, selection leak:** 500 noise features, random labels.
  Honest CV AUC 0.479 (chance — correct). Select features on all data
  first, then CV: 0.726. With 500 chances to find spurious correlation,
  selection-on-everything guarantees it finds some, and CV afterwards
  can't unsee that the features were chosen using the validation
  labels. This is why "we did feature selection, then cross-validated"
  is a red-flag sentence in interviews.

Other leakage species to know by name: **target leakage** (a feature
that encodes the outcome, e.g., "treatment prescribed" to predict
diagnosis — wouldn't exist at prediction time), **train/test
contamination** (duplicate or near-duplicate rows on both sides of the
split — group by patient ID when rows aren't independent), and
**temporal leakage** (training on the future to predict the past —
split by time for time-ordered data).

## 4. The two models

### Logistic regression

Models the log-odds of malignancy as a linear function:
`log(p/(1-p)) = w·x + b`, squashed through the sigmoid to get a
probability. Trained by maximizing likelihood (minimizing log-loss)
with L2 regularization by default in scikit-learn (`C=1.0`).

- **Why scaling matters:** features live on wildly different scales
  (area ~ hundreds, smoothness ~ 0.1). Without scaling, the L2 penalty
  punishes coefficients unevenly across scales and gradient-based
  optimization is poorly conditioned. `StandardScaler` (subtract mean,
  divide by std — fit on train only) puts every feature on equal
  footing.
- **Character:** low variance, possibly biased if the true boundary is
  nonlinear. Here the classes are nearly linearly separable, so it
  excels: test AUC 0.9960, the best CV score.
- **Interpretability:** coefficients are log-odds contributions per
  standardized unit — you can explain a prediction. (With correlated
  features, individual coefficients still need care.)

### Random forest

An ensemble of decision trees, each trained on a bootstrap sample of
rows with a random subset of features considered at each split;
predictions average the trees' votes.

- **Why scaling doesn't matter:** a split is "feature ≤ threshold" —
  monotone rescaling changes the threshold value, not the partition.
  Order is all a tree sees.
- **Character:** captures nonlinearities and interactions without being
  told; higher variance per tree, tamed by averaging (bagging).
  Test AUC 0.9944, best accuracy/F1 at threshold 0.5 (0.9737 / 0.9630),
  zero false alarms.
- **Costs:** less interpretable, probability estimates are vote
  fractions (often poorly calibrated without extra work), slower to
  train/predict than logistic regression.

### Bias–variance, concretely

Error decomposes into bias (systematic wrongness from model assumptions),
variance (sensitivity to the particular training sample), and
irreducible noise. Logistic regression: higher bias risk (linear
boundary), low variance. Random forest: low bias (flexible boundaries),
variance controlled by averaging hundreds of decorrelated trees.
**Overfitting** is the variance failure: the model memorizes training
idiosyncrasies and generalizes worse. CV is how you *detect* it — a
large train-vs-CV gap is the signature. (Try it: score a deep,
unpruned single tree on its own training data vs CV.)

## 5. Metrics, properly understood

From the confusion matrix (TP = malignant caught, FN = malignant
missed, FP = false alarm, TN = benign cleared):

- **Precision** = TP/(TP+FP): "When we say malignant, how often are we
  right?" RF: 1.000 (39/39). LR: 0.975 (39/40).
- **Recall (sensitivity)** = TP/(TP+FN): "Of all malignant cases, how
  many did we catch?" Both: 0.929 (39/42) at threshold 0.5.
- **F1** = harmonic mean of precision and recall — punishes imbalance
  between them; useful single number, but it hides *which* error you're
  making. Always report the matrix alongside.
- **Accuracy** = (TP+TN)/all. With 37% positives it's not degenerate
  here, but a lazy "always benign" classifier scores 62.7% accuracy
  while catching zero cancers — why accuracy alone is never enough.
- **ROC-AUC:** threshold-free ranking quality. Interpretation: the
  probability that a randomly chosen malignant case gets a higher score
  than a randomly chosen benign case. 0.996 ≈ near-perfect ranking.
  AUC says nothing about calibration (whether "0.8" means 80%) or
  about performance at your chosen threshold — report it with, not
  instead of, threshold metrics.

**Threshold choice is a cost decision.** At 0.3, logistic regression's
recall rises to 0.976 (41/42 caught) with precision 0.976. Missing a
malignancy vs. a false alarm that triggers follow-up testing: the costs
are asymmetric, so the threshold should be too. The methodological
rule: choose the threshold on validation/CV data, then apply it to the
test set once. Our README sweep is descriptive only.

## 6. Permutation importance and the correlation trap

Permutation importance shuffles one feature's values (breaking its link
to the label) and measures the score drop. Model-agnostic and measured
on held-out data here. Top features: worst area / worst concave points
(RF), worst symmetry / worst texture (LR).

The trap: features like radius, perimeter, and area are near-perfectly
correlated (perimeter ≈ 2πr, area ≈ πr²). Shuffle radius and the model
leans on perimeter — importance looks tiny (≈0.01 AUC max) even though
size clearly matters. Permutation importance answers "what does *this
fitted model* rely on, given the other features?" — not "what matters
in nature?" Grouped permutation (shuffle correlated blocks together)
is the fix when that distinction matters.

## 7. Interview Q&A

**Q: Walk me through how you evaluated these models.**
Stratified 80/20 split, 5-fold CV on the training set for comparison,
test set touched once. Preprocessing inside pipelines so CV folds can't
leak. Reported ROC-AUC plus precision/recall/F1 and confusion matrices
with malignant as the positive class, because recall (sensitivity) is
the clinically meaningful direction.

**Q: Logistic regression beat random forest on CV AUC but lost on test
F1. Which is better?**
Neither claim is defensible at this sample size: CV gap 0.996 vs 0.988
is ~1.5 SD, test differences are 1–2 samples out of 114. Both miss the
same 3 malignancies at 0.5. I'd pick based on secondary criteria —
logistic regression for interpretability and calibrated-ish
probabilities, or tune the threshold for recall — and say so.

**Q: What is data leakage? Give an example from your project.**
Evaluation data influencing training. My repo demonstrates selection
leakage: on pure-noise data, selecting features on the full dataset
before CV inflates ROC-AUC from 0.48 to 0.73 — phantom signal. The
structural fix is pipelines: preprocessing refit within each training
fold.

**Q: Why scale features for logistic regression but not random forest?**
Logistic regression's L2 penalty and gradient optimization are
scale-sensitive; unscaled, large-magnitude features dominate. Trees
split on order statistics, so monotone rescaling doesn't change the
partitions they can express.

**Q: Your permutation importances are tiny. Are the features useless?**
No — the features are highly correlated (radius/perimeter/area), so
shuffling one lets its twins compensate. Permutation importance
understates importance under correlation; grouped permutation or
drop-column importance would show the size block matters a lot.

**Q: Precision is 1.0 for the forest. Is it perfect?**
No. Precision 1.0 means no false alarms *on this test set at threshold
0.5*; recall is 0.929 — it still misses 3 of 42 malignancies. A model
can have perfect precision by being conservative. That's why the
confusion matrix and recall must accompany it.

**Q: What does ROC-AUC 0.996 actually mean?**
Given a random malignant and a random benign case, the model ranks the
malignant one higher 99.6% of the time. It's threshold-free ranking
quality — it doesn't tell you the error rates at the threshold you'll
deploy, or whether the probabilities are calibrated.

**Q: How would you choose the decision threshold for screening?**
From costs, on validation data: e.g., pick the lowest threshold
achieving ≥98% recall in CV, accepting more false alarms, then verify
once on the test set. Never tune it on the test set — that's leakage
by hand.

**Q: What would you do next with more time?**
Nested CV for hyperparameter tuning (C for LR; depth/leaf size for RF)
without contaminating the estimate; probability calibration
(Platt/isotonic) checked with a reliability curve; grouped permutation
importance for the correlated size features; and a learning-curve
analysis to see whether more data would help.

**Q: Why not just report accuracy?**
A classifier that labels everything benign gets 62.7% accuracy and
catches zero cancers. Accuracy weights both error types equally and
hides the class-conditional behavior that matters here.

## 8. Numbers to know cold

- 569 samples, 30 features, 212 malignant (37.3%); split 455/114, seed 42
- CV ROC-AUC: LR 0.9958 ± 0.005, RF 0.9880 ± 0.007 (train only)
- Test: LR AUC 0.9960, acc 0.9649, P 0.975, R 0.929, F1 0.951, CM [[71,1],[3,39]]
- Test: RF AUC 0.9944, acc 0.9737, P 1.000, R 0.929, F1 0.963, CM [[72,0],[3,39]]
- Leakage: noise demo 0.479 honest vs 0.726 leaky (+0.247); real-data
  preprocessing leak +0.0000 (strong signal — luck, not safety)
- Top features: "worst" size/shape measurements; importances small due
  to feature correlation
