"""Plotting helpers for the ML classification study (matplotlib, PNG output)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless: write files, never open a window
import matplotlib.pyplot as plt
import numpy as np

MODEL_LABELS = {
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
}


def plot_roc_curves(roc_data, results, path):
    """ROC curves for both models on the held-out test set."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for name, (fpr, tpr) in roc_data.items():
        auc = results[name]["test"]["roc_auc"]
        ax.plot(fpr, tpr, lw=2, label=f"{MODEL_LABELS[name]} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance (AUC = 0.500)")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title("ROC curves — held-out test set")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_matrices(results, path):
    """Side-by-side confusion matrices. Positive class = malignant."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    labels = ["benign", "malignant"]
    for ax, (name, res) in zip(axes, results.items()):
        cm = np.array(res["test"]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=13,
                )
        ax.set_xticks([0, 1], labels)
        ax.set_yticks([0, 1], labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(MODEL_LABELS[name])
    fig.suptitle("Confusion matrices — held-out test set (n=114)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_permutation_importance(results, path):
    """Top-10 permutation importances (test-set ROC-AUC drop), both models."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True)
    for ax, (name, res) in zip(axes, results.items()):
        top = res["permutation_importance_top10"][::-1]  # ascending for barh
        feats = [t["feature"] for t in top]
        means = [t["importance_mean"] for t in top]
        stds = [t["importance_std"] for t in top]
        ax.barh(feats, means, xerr=stds, color="steelblue", ecolor="gray")
        ax.set_xlabel("ROC-AUC drop when shuffled")
        ax.set_title(MODEL_LABELS[name])
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Permutation importance — held-out test set (20 repeats)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
