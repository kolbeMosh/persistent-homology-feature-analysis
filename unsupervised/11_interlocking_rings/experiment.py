"""
TDA Benchmark Study -- Unsupervised Experiment: Interlocking Rings
Dataset: Two linked rings in 3D (1000 samples, 3 features, 2 clusters)
Source: Numpy parametric construction
Type: SYNTHETIC
"""
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

import numpy as np

from config import *
from utils.tda_features import compute_tda_feature_matrix_unsupervised
from utils.baseline import run_unsupervised_baseline, run_unsupervised_tda_enhanced
from utils.evaluation import compare_results, generate_results_table, dataset_metadata
from utils.plotting import plot_persistence_diagrams, plot_clustering_comparison

DATASET_NAME = "Interlocking Rings"
FIGURES_DIR = Path(__file__).parent / "figures"
SOURCE_TYPE = "synthetic"
TRUE_K = 2


def load_data():
    rng = np.random.RandomState(RANDOM_SEED)
    n = 500
    noise = 0.05

    # Ring 1: circle in the XY-plane centered at origin
    t1 = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring1 = np.column_stack([np.cos(t1), np.sin(t1), np.zeros(n)])

    # Ring 2: circle in the XZ-plane, offset along X so it links through ring 1
    t2 = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring2 = np.column_stack([0.5 + np.cos(t2), np.zeros(n), np.sin(t2)])

    X = np.vstack([ring1, ring2]) + rng.randn(2 * n, 3) * noise
    y = np.array([0] * n + [1] * n)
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
