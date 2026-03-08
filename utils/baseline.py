import time
import warnings
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from config import RANDOM_SEED, CV_FOLDS


def _build_classifiers():
    return {
        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=100, random_state=RANDOM_SEED, n_jobs=-1
            )),
        ]),
        "SVM_RBF": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", random_state=RANDOM_SEED)),
        ]),
        "kNN": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=5)),
        ]),
    }


def run_supervised_baseline(X, y, cv_folds=CV_FOLDS):
    classifiers = _build_classifiers()
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_SEED)
    results = {}

    for name, pipeline in classifiers.items():
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores = cross_validate(
                pipeline, X, y, cv=cv,
                scoring=["accuracy", "f1_macro"],
                return_train_score=False,
                n_jobs=-1,
            )
        elapsed = time.time() - t0
        results[name] = {
            "accuracy": float(np.mean(scores["test_accuracy"])),
            "f1_macro": float(np.mean(scores["test_f1_macro"])),
            "train_time": elapsed,
        }

    return results


def run_supervised_tda_enhanced(X_original, X_tda, y, cv_folds=CV_FOLDS):
    X_combined = np.hstack([X_original, X_tda])

    results = {
        "tda_only": run_supervised_baseline(X_tda, y, cv_folds),
        "combined": run_supervised_baseline(X_combined, y, cv_folds),
    }
    return results


def _clustering_metrics(X, labels, true_labels=None):
    n_clusters = len(set(labels) - {-1})
    metrics = {}

    if true_labels is not None:
        metrics["ari"] = float(adjusted_rand_score(true_labels, labels))
        metrics["nmi"] = float(normalized_mutual_info_score(true_labels, labels))
    else:
        metrics["ari"] = None
        metrics["nmi"] = None

    if n_clusters >= 2 and n_clusters < X.shape[0]:
        non_noise = labels != -1
        if non_noise.sum() > n_clusters:
            metrics["silhouette"] = float(
                silhouette_score(X[non_noise], labels[non_noise])
            )
        else:
            metrics["silhouette"] = None
    else:
        metrics["silhouette"] = None

    metrics["labels"] = labels
    return metrics


def run_unsupervised_baseline(X, true_labels=None, n_clusters=None):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    if n_clusters is None:
        if true_labels is not None:
            n_clusters = len(np.unique(true_labels))
        else:
            n_clusters = 3

    results = {}

    # K-Means
    km = KMeans(n_clusters=n_clusters, random_state=RANDOM_SEED, n_init=10)
    km_labels = km.fit_predict(X_scaled)
    results["KMeans"] = _clustering_metrics(X_scaled, km_labels, true_labels)

    # DBSCAN
    db = DBSCAN(eps=0.5, min_samples=5)
    db_labels = db.fit_predict(X_scaled)
    results["DBSCAN"] = _clustering_metrics(X_scaled, db_labels, true_labels)

    # Agglomerative
    agg = AgglomerativeClustering(n_clusters=n_clusters)
    agg_labels = agg.fit_predict(X_scaled)
    results["Agglomerative"] = _clustering_metrics(X_scaled, agg_labels, true_labels)

    return results


def run_unsupervised_tda_enhanced(X, X_tda, tda_estimated_k, true_labels=None):
    results = {}

    # Use TDA-estimated k with original features
    results["tda_k_baseline"] = run_unsupervised_baseline(
        X, true_labels=true_labels, n_clusters=tda_estimated_k
    )

    # If X_tda is a 1-D feature vector, broadcast it to all samples
    X_tda = np.asarray(X_tda)
    if X_tda.ndim == 1:
        X_tda = np.tile(X_tda, (X.shape[0], 1))

    if X_tda.shape[0] == X.shape[0]:
        X_combined = np.hstack([X, X_tda])
        results["tda_k_combined"] = run_unsupervised_baseline(
            X_combined, true_labels=true_labels, n_clusters=tda_estimated_k
        )
    else:
        results["tda_k_combined"] = results["tda_k_baseline"]

    return results
