"""Run the full study: evaluate both models, run the leakage demos,
write figures and results/metrics.json, and print a summary table.

Usage:  python run_study.py
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from plotting import (
    plot_confusion_matrices,
    plot_permutation_importance,
    plot_roc_curves,
)
from study import (
    evaluate_models,
    leakage_demo_noise,
    leakage_demo_real_data,
    load_data,
    split_data,
)

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    X, y, feature_names = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    results, _fitted, roc_data = evaluate_models(
        X_train, X_test, y_train, y_test, feature_names
    )
    leak_real = leakage_demo_real_data(X, y)
    leak_noise = leakage_demo_noise()

    figures = os.path.join(HERE, "figures")
    os.makedirs(figures, exist_ok=True)
    plot_roc_curves(roc_data, results, os.path.join(figures, "roc_curves.png"))
    plot_confusion_matrices(results, os.path.join(figures, "confusion_matrices.png"))
    plot_permutation_importance(
        results, os.path.join(figures, "permutation_importance.png")
    )

    report = {
        "dataset": {
            "name": "scikit-learn breast cancer (Wisconsin)",
            "n_samples": int(X.shape[0]),
            "n_features": int(X.shape[1]),
            "positive_class": "malignant",
            "malignant_fraction": float(y.mean()),
            "n_train": int(X_train.shape[0]),
            "n_test": int(X_test.shape[0]),
        },
        "models": results,
        "leakage_demo_real_data": leak_real,
        "leakage_demo_noise": leak_noise,
    }
    results_dir = os.path.join(HERE, "results")
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "metrics.json"), "w") as f:
        json.dump(report, f, indent=2)

    # Console summary -----------------------------------------------------
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features "
          f"({y.mean():.1%} malignant); train {len(y_train)}, test {len(y_test)}")
    print(f"{'model':<22}{'CV AUC':>14}{'test AUC':>10}{'acc':>8}"
          f"{'prec':>8}{'rec':>8}{'F1':>8}")
    for name, res in results.items():
        t = res["test"]
        print(f"{name:<22}{res['cv_roc_auc_mean']:>8.4f}±{res['cv_roc_auc_std']:.3f}"
              f"{t['roc_auc']:>10.4f}{t['accuracy']:>8.4f}{t['precision']:>8.4f}"
              f"{t['recall']:>8.4f}{t['f1']:>8.4f}")
    print("\nLeakage demo (real data, preprocessing fit before split): "
          f"honest AUC {leak_real['honest_test_roc_auc']:.4f} vs "
          f"leaky AUC {leak_real['leaky_test_roc_auc']:.4f} "
          f"(inflation {leak_real['inflation']:+.4f})")
    print("Leakage demo (pure noise, selection outside CV): "
          f"honest CV AUC {leak_noise['honest_cv_roc_auc']:.4f} vs "
          f"leaky CV AUC {leak_noise['leaky_cv_roc_auc']:.4f} "
          f"(inflation {leak_noise['inflation']:+.4f})")
    print("\nFigures -> figures/   Metrics -> results/metrics.json")


if __name__ == "__main__":
    main()
