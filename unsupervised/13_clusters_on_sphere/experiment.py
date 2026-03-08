"""
TDA Benchmark Study -- Unsupervised Experiment: Clusters on Sphere
Dataset: Gaussian clusters on the surface of a 2-sphere (1000 samples, 3 features, 5 clusters)
Source: Numpy construction (cluster centers on sphere + tangent-plane noise)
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

DATASET_NAME = "Clusters on Sphere"
FIGURES_DIR = Path(__file__).parent / "figures"
SOURCE_TYPE = "synthetic"
TRUE_K = 5


def load_data():
    rng = np.random.RandomState(RANDOM_SEED)
    n_per_cluster = 200
    noise = 0.08

    # Pick cluster centers spread on the unit sphere
    centers_phi = rng.uniform(0, 2 * np.pi, TRUE_K)
    centers_theta = np.arccos(rng.uniform(-1, 1, TRUE_K))
    centers = np.column_stack([
        np.sin(centers_theta) * np.cos(centers_phi),
        np.sin(centers_theta) * np.sin(centers_phi),
        np.cos(centers_theta),
    ])

    X_list, y_list = [], []
    for i, c in enumerate(centers):
        pts = rng.randn(n_per_cluster, 3) * noise + c
        # Project onto unit sphere
        pts = pts / np.linalg.norm(pts, axis=1, keepdims=True)
        X_list.append(pts)
        y_list.append(np.full(n_per_cluster, i))

    X = np.vstack(X_list)
    y = np.concatenate(y_list)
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
