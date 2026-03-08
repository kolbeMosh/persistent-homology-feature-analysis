"""
TDA Benchmark Study -- Supervised Experiment: Covertype
Dataset: Forest cover type prediction (subsampled to 5000, 54 features, 7 classes)
Source: sklearn fetch_covtype (Real-world dataset)
"""
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

import numpy as np
from sklearn.datasets import fetch_covtype
from sklearn.utils import resample

from config import *
from utils.tda_features import reduce_for_tda, compute_persistence_diagrams, extract_topological_features, compute_tda_feature_matrix_supervised
from utils.baseline import run_supervised_baseline, run_supervised_tda_enhanced
from utils.evaluation import compare_results, generate_results_table, dataset_metadata
from utils.plotting import plot_accuracy_comparison, plot_persistence_diagrams, plot_feature_importance

DATASET_NAME = "Covertype"
FIGURES_DIR = Path(__file__).parent / "figures"
SOURCE_TYPE = "real"


def load_data():
    """Load the Covertype dataset, subsampled to MAX_SAMPLES."""
    try:
        data = fetch_covtype()
    except Exception as e:
        print(f"ERROR: Failed to fetch Covertype dataset: {e}")
        sys.exit(1)
    X, y = data.data, data.target
    if X.shape[0] > MAX_SAMPLES:
        X, y = resample(X, y, n_samples=MAX_SAMPLES, random_state=RANDOM_SEED, stratify=y)
    meta = dataset_metadata(DATASET_NAME, X, y, SOURCE_TYPE)
    return X, y, meta


def run_experiment():
    """Run the full experiment."""
    print(f"{'='*70}")
    print(f"EXPERIMENT: {DATASET_NAME}")
    print(f"{'='*70}")

    X, y, metadata = load_data()
    print(f"Dataset: {metadata}")

    print("\nRunning baseline classifiers...")
    baseline_results = run_supervised_baseline(X, y)

    print("\nExtracting TDA features...")
    X_tda, tda_feature_names, n_components = compute_tda_feature_matrix_supervised(X, y)
    print(f"TDA ambient dimension: {n_components}")
    print(f"TDA feature vector length: {X_tda.shape[1]}")

    print("\nRunning TDA-enhanced classifiers...")
    tda_results = run_supervised_tda_enhanced(X, X_tda, y)

    comparison = compare_results(baseline_results, tda_results["combined"])
    results_table = generate_results_table(comparison)
    print("\nResults:")
    print(results_table)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    clf_names = list(baseline_results.keys())
    baseline_accs = [baseline_results[c]["accuracy"] for c in clf_names]
    tda_only_accs = [tda_results["tda_only"][c]["accuracy"] for c in clf_names]
    combined_accs = [tda_results["combined"][c]["accuracy"] for c in clf_names]
    plot_accuracy_comparison(baseline_accs, tda_only_accs, combined_accs, clf_names,
                            FIGURES_DIR / "accuracy_comparison.png")

    X_red, _, _ = reduce_for_tda(X)
    rip = compute_persistence_diagrams(X_red[:min(500, len(X_red))])
    plot_persistence_diagrams(rip["dgms"], f"Persistence Diagrams - {DATASET_NAME}",
                              FIGURES_DIR / "persistence_diagrams.png")

    return {
        'dataset': DATASET_NAME, 'source_type': SOURCE_TYPE, 'metadata': metadata,
        'baseline': baseline_results, 'tda_results': tda_results,
        'comparison': comparison, 'tda_ambient_dim': n_components,
    }


if __name__ == "__main__":
    results = run_experiment()
