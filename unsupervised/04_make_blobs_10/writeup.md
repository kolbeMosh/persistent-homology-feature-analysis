# Make Blobs (10 centers)

## Dataset Description
- **Source**: sklearn / numpy construction
- **Type**: Synthetic
- **Samples**: 1000
- **Features**: 2
- **Clusters**: 10

## TDA Configuration
- **Ambient dimension for persistent homology**: 2 (original 2 dimensions used directly)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Method | Config | ARI | NMI | Silhouette |
|--------|--------|-----|-----|-----------|
| KMeans | Baseline (k=10) | 0.8026 | 0.8784 | 0.5413 |
| DBSCAN | Baseline (k=10) | 0.0472 | 0.2474 | 0.3249 |
| Agglomerative | Baseline (k=10) | 0.8055 | 0.8808 | 0.5354 |
| KMeans | TDA-k=4 (orig features) | 0.4063 | 0.6992 | 0.5982 |
| DBSCAN | TDA-k=4 (orig features) | 0.0472 | 0.2474 | 0.3249 |
| Agglomerative | TDA-k=4 (orig features) | 0.4096 | 0.7145 | 0.6006 |
| KMeans | TDA-k=4 (combined features) | 0.0371 | 0.0838 | 0.2029 |
| DBSCAN | TDA-k=4 (combined features) | 0.0008 | 0.0698 | 0.8011 |
| Agglomerative | TDA-k=4 (combined features) | 0.0365 | 0.1211 | 0.1757 |

## Analysis

The TDA-guided approach decreased clustering performance on the Make Blobs (10 centers) dataset. The TDA-estimated number of clusters was 4, which underestimated (estimated 4 vs true 10) the true count of 10.

Persistent homology was computed on the full point cloud in 2 dimensions. The H0 persistence diagram was used to estimate the number of clusters, while the full topological feature vector was concatenated with original features for the combined approach.

The baseline clustering with the true k achieved a best ARI of 0.8055, while the TDA-combined approach achieved 0.0371 (change: -0.7684). Note that the TDA approach used an estimated k rather than the true k, so differences partly reflect k estimation quality.

## Thesis-Ready Summary

On the Make Blobs (10 centers) dataset (1000 samples, 2 features, 10 true clusters, synthetic), persistent homology was computed in 2 ambient dimensions (H0 and H1, threshold 2.0). TDA estimated 4 clusters (true: 10). Using TDA-estimated k with combined features, the best ARI changed from 0.8055 to 0.0371 (-0.7684), suggesting that the topological signal did not improve standard clustering for this geometry.
