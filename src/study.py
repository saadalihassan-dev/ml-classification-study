"""Core logic for the honest ML classification study.

The study compares logistic regression and random forest on scikit-learn's
breast cancer dataset. The point is *methodology*: a stratified split,
cross-validation confined to the training set, preprocessing inside
pipelines (so nothing about the test set can leak into training), and a
deliberate leakage demonstration showing how evaluation goes wrong when
that discipline is dropped.

Positive class convention: 1 = malignant. Recall therefore means
"sensitivity" -- the fraction of malignant cases the model catches --
which is the clinically meaningful direction for this dataset.
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_CV_SPLITS = 5


def load_data():
    """Load the breast cancer dataset with malignant as the positive class.

    scikit-learn encodes the target as 0 = malignant, 1 = benign. We flip
    it so that 1 = malignant, which makes precision/recall read the way a
    clinician would: recall = share of malignant cases caught.
    """
    bunch = load_breast_cancer()
    X = bunch.data
    y = 1 - bunch.target  # 1 = malignant (positive), 0 = benign
    return X, y, list(bunch.feature_names)


def split_data(X, y):
    """Stratified train/test split: both parts keep the class ratio."""
    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )


def make_models():
    """The two models under comparison.

    Logistic regression gets a StandardScaler *inside* its pipeline, so
    during cross-validation the scaler is refit on each training fold only
    -- the held-out fold never influences the scaling. Random forest needs
    no scaling (tree splits are scale-invariant), so it is used bare; the
    contrast is deliberate and explained in LEARN.md.
    """
    return {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000)),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE
        ),
    }


def _test_metrics(y_true, y_pred, y_proba):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def _threshold_sweep(y_true, y_proba, thresholds=(0.3, 0.5, 0.7)):
    """Precision/recall at several decision thresholds.

    Shows the tradeoff explicitly: lowering the threshold catches more
    malignant cases (higher recall) at the cost of more false alarms
    (lower precision). The 0.5 default is a convention, not a law.
    """
    rows = []
    for t in thresholds:
        pred = (y_proba >= t).astype(int)
        rows.append(
            {
                "threshold": t,
                "precision": float(precision_score(y_true, pred)),
                "recall": float(recall_score(y_true, pred)),
                "f1": float(f1_score(y_true, pred)),
            }
        )
    return rows


def evaluate_models(X_train, X_test, y_train, y_test, feature_names):
    """Cross-validate on the training set, then score once on the test set.

    Returns (results, fitted_models, roc_data). The test set is touched
    exactly once per model, after all model selection decisions are made
    from training-set cross-validation.
    """
    cv = StratifiedKFold(
        n_splits=N_CV_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )
    results = {}
    fitted = {}
    roc_data = {}

    for name, model in make_models().items():
        cv_auc = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
        cv_f1 = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1")

        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        pred = model.predict(X_test)

        # Permutation importance on the test set: shuffle one feature at a
        # time and measure the ROC-AUC drop. Model-agnostic, and measured
        # on held-out data so it reflects generalization, not memorization.
        perm = permutation_importance(
            model, X_test, y_test, n_repeats=20,
            random_state=RANDOM_STATE, scoring="roc_auc",
        )
        order = np.argsort(perm.importances_mean)[::-1]
        top = [
            {
                "feature": feature_names[i],
                "importance_mean": float(perm.importances_mean[i]),
                "importance_std": float(perm.importances_std[i]),
            }
            for i in order[:10]
        ]

        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_data[name] = (fpr, tpr)

        results[name] = {
            "cv_roc_auc_mean": float(cv_auc.mean()),
            "cv_roc_auc_std": float(cv_auc.std()),
            "cv_f1_mean": float(cv_f1.mean()),
            "cv_f1_std": float(cv_f1.std()),
            "test": _test_metrics(y_test, pred, proba),
            "threshold_sweep": _threshold_sweep(y_test, proba),
            "permutation_importance_top10": top,
        }
        fitted[name] = model

    return results, fitted, roc_data


def leakage_demo_real_data(X, y):
    """Preprocessing leakage on the real dataset (the mild, common kind).

    Mistake: fit feature selection + scaling on the FULL dataset, then
    split. The test rows have already influenced which features survive
    and how they are scaled, so the test score is optimistic. On this
    dataset the inflation turns out to be tiny -- the signal is strong
    and feature selection is stable -- which is itself the lesson: you
    cannot know the size of the bias in advance, so the pipeline
    discipline is what protects you when it would have mattered.
    """
    k = 10
    # Honest: selection + scaling inside the pipeline, CV on train only.
    X_train, X_test, y_train, y_test = split_data(X, y)
    honest = Pipeline(
        [
            ("sel", SelectKBest(f_classif, k=k)),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    honest.fit(X_train, y_train)
    honest_auc = roc_auc_score(y_test, honest.predict_proba(X_test)[:, 1])

    # Leaky: selection + scaling fit on all rows (test labels included),
    # then split the already-transformed data.
    sel = SelectKBest(f_classif, k=k).fit(X, y)
    scaler = StandardScaler().fit(sel.transform(X))
    X_leaky = scaler.transform(sel.transform(X))
    Xl_train, Xl_test, yl_train, yl_test = split_data(X_leaky, y)
    leaky = LogisticRegression(max_iter=1000).fit(Xl_train, yl_train)
    leaky_auc = roc_auc_score(yl_test, leaky.predict_proba(Xl_test)[:, 1])

    return {
        "k_features": k,
        "honest_test_roc_auc": float(honest_auc),
        "leaky_test_roc_auc": float(leaky_auc),
        "inflation": float(leaky_auc - honest_auc),
    }


def leakage_demo_noise(n_samples=200, n_features=500, k=10):
    """Selection leakage on pure noise (the dramatic kind).

    Simulated data with NO real signal: random features, random labels.
    Honest cross-validation correctly reports chance performance
    (ROC-AUC ~ 0.5). But if feature selection is fit on the full dataset
    first -- peeking at every label to pick the 10 "best" noise features
    -- cross-validation afterwards reports a phantom ROC-AUC around 0.7.
    With enough features, selection outside the loop manufactures signal
    out of nothing. This is the classic selection-bias trap.
    """
    rng = np.random.RandomState(RANDOM_STATE)
    X = rng.randn(n_samples, n_features)
    y = rng.randint(0, 2, n_samples)
    cv = StratifiedKFold(
        n_splits=N_CV_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )

    honest = Pipeline(
        [
            ("sel", SelectKBest(f_classif, k=k)),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    honest_scores = cross_val_score(honest, X, y, cv=cv, scoring="roc_auc")

    sel = SelectKBest(f_classif, k=k).fit(X, y)  # <-- the leak
    leaky_scores = cross_val_score(
        LogisticRegression(max_iter=1000), sel.transform(X), y, cv=cv,
        scoring="roc_auc",
    )

    return {
        "n_samples": n_samples,
        "n_features": n_features,
        "k_features": k,
        "honest_cv_roc_auc": float(honest_scores.mean()),
        "leaky_cv_roc_auc": float(leaky_scores.mean()),
        "inflation": float(leaky_scores.mean() - honest_scores.mean()),
    }
