"""
TDA Benchmark Study -- Unsupervised Experiment: Nested Spheres
Dataset: Two concentric spheres in 3D at different radii (1000 samples, 3 features, 2 clusters)
Source: Numpy construction (uniform sampling on spheres)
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

DATASET_NAME = "Nested Spheres"
FIGURES_DIR = Path(__file__).parent / "figures"
SOURCE_TYPE = "synthetic"
TRUE_K = 2


def _sample_sphere(n, radius, rng, noise=0.05):
    """Sample n points uniformly on a sphere of given radius with noise."""
    # Uniform sphere sampling via Gaussian projection
    pts = rng.randn(n, 3)
    pts = pts / np.linalg.norm(pts, axis=1, keepdims=True) * radius
    pts += rng.randn(n, 3) * noise
    return pts


def load_data():
    rng = np.random.RandomState(RANDOM_SEED)
    n = 500

    inner = _sample_sphere(n, radius=1.0, rng=rng)
    outer = _sample_sphere(n, radius=3.0, rng=rng)

    X = np.vstack([inner, outer])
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
