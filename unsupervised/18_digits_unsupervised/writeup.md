# Digits (Unsupervised)

## Dataset Description
- **Source**: sklearn / numpy construction
- **Type**: Real-world
- **Samples**: 1000
- **Features**: 64
- **Clusters**: 10

## TDA Configuration
- **Ambient dimension for persistent homology**: 8 (after PCA from 64 dimensions)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Method | Config | ARI | NMI | Silhouette |
|--------|--------|-----|-----|-----------|
| KMeans | Baseline (k=10) | 0.4562 | 0.6154 | 0.1322 |
| DBSCAN | Baseline (k=10) | 0.0000 | 0.0000 | N/A |
| Agglomerative | Baseline (k=10) | 0.4675 | 0.7126 | 0.1281 |
| KMeans | TDA-k=20 (orig features) | 0.5594 | 0.6974 | 0.1427 |
| DBSCAN | TDA-k=20 (orig features) | 0.0000 | 0.0000 | N/A |
| Agglomerative | TDA-k=20 (orig features) | 0.6669 | 0.7722 | 0.1614 |
| KMeans | TDA-k=20 (combined features) | 0.4057 | 0.5893 | 0.1283 |
| DBSCAN | TDA-k=20 (combined features) | 0.0000 | 0.0000 | N/A |
| Agglomerative | TDA-k=20 (combined features) | 0.4351 | 0.6276 | 0.1334 |

## Analysis

The TDA-guided approach marginally affected clustering performance on the Digits (Unsupervised) dataset. The TDA-estimated number of clusters was 20, which overestimated (estimated 20 vs true 10) the true count of 10.

Persistent homology was computed on the full point cloud in 8 dimensions. The H0 persistence diagram was used to estimate the number of clusters, while the full topological feature vector was concatenated with original features for the combined approach.

The baseline clustering with the true k achieved a best ARI of 0.4675, while the TDA-combined approach achieved 0.4351 (change: -0.0323). Note that the TDA approach used an estimated k rather than the true k, so differences partly reflect k estimation quality.

## Thesis-Ready Summary

On the Digits (Unsupervised) dataset (1000 samples, 64 features, 10 true clusters, real), persistent homology was computed in 8 ambient dimensions (H0 and H1, threshold 2.0). TDA estimated 20 clusters (true: 10). Using TDA-estimated k with combined features, the best ARI changed from 0.4675 to 0.4351 (-0.0323), suggesting that the topological signal did not improve standard clustering for this geometry.
