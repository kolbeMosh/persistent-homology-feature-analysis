"""
TDA Benchmark Study -- Unsupervised Experiment: Anisotropic Blobs
Dataset: Gaussian blobs with random linear transform (1000 samples, 2 features, 3 clusters)
Source: sklearn.datasets.make_blobs + linear transform
Type: SYNTHETIC
"""
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

import numpy as np
from sklearn.datasets import make_blobs

from config import *
from utils.tda_features import compute_tda_feature_matrix_unsupervised
from utils.baseline import run_unsupervised_baseline, run_unsupervised_tda_enhanced
from utils.evaluation import compare_results, generate_results_table, dataset_metadata
from utils.plotting import plot_persistence_diagrams, plot_clustering_comparison

DATASET_NAME = "Anisotropic Blobs"
FIGURES_DIR = Path(__file__).parent / "figures"
SOURCE_TYPE = "synthetic"
TRUE_K = 3


def load_data():
    X, y = make_blobs(n_samples=1000, centers=3, random_state=RANDOM_SEED)
    # Apply a random linear transformation to create anisotropy
    rng = np.random.RandomState(RANDOM_SEED)
    transformation = rng.randn(2, 2) * 0.6 + np.eye(2) * 0.5
    X = X @ transformation
    meta = dataset_metadata(DATASET_NAME, X, y, SOURCE_TYPE)
    return X, y, meta


def run_experiment():
    print(f"{'='*70}")
    print(f"EXPERIMENT: {DATASET_NAME} ({SOURCE_TYPE.upper()} dataset)")
    print(f"{'='*70}")

    X, y_true, metadata = load_data()
    print(f"Dataset: {metadata}")

    print("\nRunning baseline clustering...")
    baseline_results = run_unsupervised_baseline(X, true_labels=y_true, n_clusters=TRUE_K)

    print("\nComputing TDA features...")
    diagrams, tda_estimated_k, tda_feature_matrix, n_components = compute_tda_feature_matrix_unsupervised(X)
    print(f"TDA estimated k: {tda_estimated_k} (true k: {TRUE_K})")
    print(f"TDA ambient dimension: {n_components}")

    print("\nRunning TDA-enhanced clustering...")
    tda_results = run_unsupervised_tda_enhanced(X, tda_feature_matrix, tda_estimated_k, true_labels=y_true)

    comparison = compare_results(baseline_results, tda_results["tda_k_baseline"])
    results_table = generate_results_table(comparison)
    print(f"\nResults:\n{results_table}")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_persistence_diagrams(diagrams, f"Persistence Diagrams - {DATASET_NAME}",
                              FIGURES_DIR / "persistence_diagrams.png")
    labels_dict = {name: res["labels"] for name, res in baseline_results.items()}
    plot_clustering_comparison(X[:, :2], labels_dict, FIGURES_DIR / "clustering_comparison.png")

    return {
        'dataset': DATASET_NAME, 'source_type': SOURCE_TYPE, 'metadata': metadata,
        'baseline': baseline_results, 'tda_results': tda_results,
        'comparison': comparison, 'true_k': TRUE_K,
        'tda_estimated_k': tda_estimated_k, 'tda_ambient_dim': n_components,
    }


if __name__ == "__main__":
    results = run_experiment()
