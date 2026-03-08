import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler
from ripser import ripser

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from config import RANDOM_SEED, PCA_COMPONENTS_FOR_TDA, RIPSER_MAXDIM, RIPSER_THRESH


def reduce_for_tda(X, max_components=PCA_COMPONENTS_FOR_TDA):
    X = np.asarray(X, dtype=np.float64)

    # Handle NaN / infinite values
    mask = np.isfinite(X).all(axis=1)
    if not mask.all():
        X = X[mask]
    if X.shape[0] < 2:
        raise ValueError("Too few finite samples to perform TDA.")

    # Robust scaling
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)

    n_features = X_scaled.shape[1]
    if n_features <= max_components:
        return X_scaled, n_features, None

    n_components = min(max_components, X_scaled.shape[0] - 1, n_features)
    pca = PCA(n_components=n_components, random_state=RANDOM_SEED)
    X_reduced = pca.fit_transform(X_scaled)
    return X_reduced, n_components, pca


def compute_persistence_diagrams(X, maxdim=RIPSER_MAXDIM, thresh=RIPSER_THRESH):
    X = np.asarray(X, dtype=np.float64)
    if X.shape[0] < 2:
        raise ValueError("Need at least 2 points to compute persistence.")

    result = ripser(X, maxdim=maxdim, thresh=thresh)
    return result


def _persistence_entropy(lifespans):
    """Compute persistence entropy from an array of lifespans."""
    lifespans = lifespans[lifespans > 0]
    if len(lifespans) == 0:
        return 0.0
    total = lifespans.sum()
    if total == 0:
        return 0.0
    probs = lifespans / total
    return -np.sum(probs * np.log(probs + 1e-16))


def extract_topological_features(diagrams, maxdim=RIPSER_MAXDIM):
    features = {}
    for dim in range(maxdim + 1):
        prefix = f"H{dim}"
        if dim < len(diagrams):
            dgm = diagrams[dim]
            # Keep only finite features
            finite_mask = np.isfinite(dgm).all(axis=1)
            dgm_finite = dgm[finite_mask]
            lifespans = dgm_finite[:, 1] - dgm_finite[:, 0] if len(dgm_finite) > 0 else np.array([])
        else:
            lifespans = np.array([])

        n = len(lifespans)
        features[f"{prefix}_count"] = n
        if n > 0:
            features[f"{prefix}_mean"] = float(np.mean(lifespans))
            features[f"{prefix}_std"] = float(np.std(lifespans))
            features[f"{prefix}_max"] = float(np.max(lifespans))
            features[f"{prefix}_sum"] = float(np.sum(lifespans))
            features[f"{prefix}_entropy"] = float(_persistence_entropy(lifespans))
        else:
            features[f"{prefix}_mean"] = 0.0
            features[f"{prefix}_std"] = 0.0
            features[f"{prefix}_max"] = 0.0
            features[f"{prefix}_sum"] = 0.0
            features[f"{prefix}_entropy"] = 0.0

    return features


def compute_tda_feature_matrix_supervised(X, y=None, n_neighbors=25,
                                          max_tda_samples=1500,
                                          max_components=PCA_COMPONENTS_FOR_TDA):

    from sklearn.neighbors import NearestNeighbors

    X = np.asarray(X, dtype=np.float64)
    n_samples = X.shape[0]

    # Dimensionality reduction on whole dataset (label-free)
    X_red, n_components_used, _ = reduce_for_tda(X, max_components)

    # Feature names
    dummy_names = list(extract_topological_features(
        [np.zeros((0, 2))] * (RIPSER_MAXDIM + 1), maxdim=RIPSER_MAXDIM
    ).keys())

    # Build kNN index
    k = min(n_neighbors, n_samples - 1)
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="auto")
    nn.fit(X_red)

    # Choose which samples to compute TDA on
    rng = np.random.RandomState(RANDOM_SEED)
    if n_samples > max_tda_samples:
        sample_idx = rng.choice(n_samples, max_tda_samples, replace=False)
    else:
        sample_idx = np.arange(n_samples)

    tda_matrix = np.zeros((n_samples, len(dummy_names)))

    for i in sample_idx:
        _, indices = nn.kneighbors(X_red[i:i + 1])
        local_cloud = X_red[indices[0]]  # includes self + k neighbors

        if local_cloud.shape[0] < 2:
            continue

        result = compute_persistence_diagrams(local_cloud)
        feats = extract_topological_features(result["dgms"])
        tda_matrix[i] = [feats[fname] for fname in dummy_names]

    # Interpolate remaining samples from their nearest computed neighbour
    if n_samples > max_tda_samples:
        computed_set = set(sample_idx.tolist())
        remaining = np.array([i for i in range(n_samples) if i not in computed_set])
        if len(remaining) > 0:
            nn_comp = NearestNeighbors(n_neighbors=1, algorithm="auto")
            nn_comp.fit(X_red[sample_idx])
            _, closest = nn_comp.kneighbors(X_red[remaining])
            tda_matrix[remaining] = tda_matrix[sample_idx[closest.ravel()]]

    return tda_matrix, dummy_names, n_components_used


def compute_tda_feature_matrix_unsupervised(X, max_components=PCA_COMPONENTS_FOR_TDA,
                                             max_global_samples=500):
    X = np.asarray(X, dtype=np.float64)
    n_samples = X.shape[0]

    X_red, n_components_used, _ = reduce_for_tda(X, max_components)

    # --- Global persistence for k-estimation (on subsample) ---
    rng = np.random.RandomState(RANDOM_SEED)
    if n_samples > max_global_samples:
        g_idx = rng.choice(n_samples, max_global_samples, replace=False)
        X_global = X_red[g_idx]
    else:
        X_global = X_red

    result = compute_persistence_diagrams(X_global)
    diagrams = result["dgms"]

    # Estimate k from H0
    h0 = diagrams[0]
    lifespans = h0[:, 1] - h0[:, 0]
    lifespans = np.where(np.isfinite(lifespans), lifespans, 0.0)
    if len(lifespans) > 1:
        # Use persistence gap: sort lifespans descending, find largest gap
        sorted_life = np.sort(lifespans[lifespans > 0])[::-1]
        if len(sorted_life) > 1:
            gaps = sorted_life[:-1] - sorted_life[1:]
            gap_idx = np.argmax(gaps)
            estimated_k = gap_idx + 2  # +1 for infinite component, +1 for 0-index
            estimated_k = max(2, min(estimated_k, 20))
        else:
            estimated_k = 2
    else:
        estimated_k = 2

    # --- Per-sample local TDA features ---
    tda_matrix, _, _ = compute_tda_feature_matrix_supervised(
        X, n_neighbors=25, max_tda_samples=min(n_samples, 1500),
        max_components=max_components
    )

    return diagrams, estimated_k, tda_matrix, n_components_used
