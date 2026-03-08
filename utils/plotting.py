import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from persim import plot_diagrams

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from config import FIGURE_DPI


def plot_accuracy_comparison(baseline, tda_only, combined, classifier_names, save_path):
    x = np.arange(len(classifier_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width, baseline, width, label="Baseline", color="#4C72B0")
    ax.bar(x, tda_only, width, label="TDA Only", color="#DD8452")
    ax.bar(x + width, combined, width, label="Combined", color="#55A868")

    ax.set_ylabel("Accuracy")
    ax.set_title("Classifier Accuracy Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(classifier_names)
    ax.legend()
    ax.set_ylim(0, 1.05)

    plt.tight_layout()
    fig.savefig(save_path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_persistence_diagrams(diagrams, title, save_path):
    fig, ax = plt.subplots(figsize=(6, 6))
    plot_diagrams(diagrams, ax=ax, show=False)
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(save_path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_clustering_comparison(X_2d, labels_dict, save_path):
    n_methods = len(labels_dict)
    fig, axes = plt.subplots(1, n_methods, figsize=(5 * n_methods, 5))
    if n_methods == 1:
        axes = [axes]

    for ax, (name, labels) in zip(axes, labels_dict.items()):
        scatter = ax.scatter(
            X_2d[:, 0], X_2d[:, 1],
            c=labels, cmap="tab10", s=10, alpha=0.7
        )
        ax.set_title(name)
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    fig.savefig(save_path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_feature_importance(importances, feature_names, save_path):
    idx = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(8, max(4, len(feature_names) * 0.3)))
    ax.barh(np.array(feature_names)[idx], np.array(importances)[idx], color="#4C72B0")
    ax.set_xlabel("Importance")
    ax.set_title("Feature Importances")

    plt.tight_layout()
    fig.savefig(save_path, dpi=FIGURE_DPI)
    plt.close(fig)
