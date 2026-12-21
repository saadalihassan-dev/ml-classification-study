"""Tests for the ML classification study.

Fixed seeds throughout (RANDOM_STATE = 42), so these are deterministic.
Run:  python -m pytest tests/ -v
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from study import (
    evaluate_models,
    leakage_demo_noise,
    leakage_demo_real_data,
    load_data,
    make_models,
    split_data,
)


def _split():
    X, y, names = load_data()
    return (*split_data(X, y), names)


def test_dataset_shape_and_classes():
    X, y, names = load_data()
    assert X.shape == (569, 30)
    assert len(names) == 30
    assert set(y) == {0, 1}
    # 212 malignant of 569 in the source data.
    assert y.sum() == 212


def test_split_is_stratified():
    X_train, X_test, y_train, y_test, _ = _split()
    assert len(y_train) == 455 and len(y_test) == 114
    # Class ratio preserved within a percentage point.
    assert abs(y_train.mean() - y_test.mean()) < 0.01


def test_pipelines_train_end_to_end():
    X_train, X_test, y_train, y_test, _ = _split()
    for model in make_models().values():
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)
        assert proba.shape == (len(y_test), 2)
        assert ((proba >= 0) & (proba <= 1)).all()


def test_test_roc_auc_above_floor():
    X_train, X_test, y_train, y_test, names = _split()
    results, _, _ = evaluate_models(X_train, X_test, y_train, y_test, names)
    for res in results.values():
        assert res["test"]["roc_auc"] > 0.95
        # Confusion matrix accounts for every test row.
        cm = res["test"]["confusion_matrix"]
        assert sum(sum(row) for row in cm) == len(y_test)


def test_noise_leakage_inflates_score():
    """The headline leakage check: selection outside CV manufactures
    signal from pure noise, so the leaky score must beat the honest one
    by a wide margin, while the honest score stays near chance."""
    demo = leakage_demo_noise()
    assert demo["leaky_cv_roc_auc"] > demo["honest_cv_roc_auc"] + 0.1
    assert demo["honest_cv_roc_auc"] < 0.6  # honest eval finds no signal


def test_real_data_leakage_demo_runs_and_is_directional():
    """On the real data the preprocessing leak is small (strong, stable
    signal), but the leaky score must not be *below* the honest one by
    more than noise -- leakage biases upward or not at all."""
    X, y, _ = load_data()
    demo = leakage_demo_real_data(X, y)
    assert demo["leaky_test_roc_auc"] >= demo["honest_test_roc_auc"] - 0.01
    assert demo["honest_test_roc_auc"] > 0.95
