# Breast Cancer (Unsupervised)

## Dataset Description
- **Source**: sklearn / numpy construction
- **Type**: Real-world
- **Samples**: 569
- **Features**: 30
- **Clusters**: 2

## TDA Configuration
- **Ambient dimension for persistent homology**: 8 (after PCA from 30 dimensions)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Method | Config | ARI | NMI | Silhouette |
|--------|--------|-----|-----|-----------|
| KMeans | Baseline (k=2) | 0.6536 | 0.5324 | 0.3434 |
| DBSCAN | Baseline (k=2) | 0.0000 | 0.0000 | N/A |
| Agglomerative | Baseline (k=2) | 0.5750 | 0.4569 | 0.3394 |
| KMeans | TDA-k=20 (orig features) | 0.1105 | 0.3167 | 0.1000 |
| DBSCAN | TDA-k=20 (orig features) | 0.0000 | 0.0000 | N/A |
| Agglomerative | TDA-k=20 (orig features) | 0.0978 | 0.2816 | 0.0710 |
| KMeans | TDA-k=20 (combined features) | 0.1037 | 0.2803 | 0.1263 |
| DBSCAN | TDA-k=20 (combined features) | 0.0000 | 0.0000 | N/A |
| Agglomerative | TDA-k=20 (combined features) | 0.1077 | 0.2865 | 0.1080 |

## Analysis

The TDA-guided approach decreased clustering performance on the Breast Cancer (Unsupervised) dataset. The TDA-estimated number of clusters was 20, which overestimated (estimated 20 vs true 2) the true count of 2.

Persistent homology was computed on the full point cloud in 8 dimensions. The H0 persistence diagram was used to estimate the number of clusters, while the full topological feature vector was concatenated with original features for the combined approach.

The baseline clustering with the true k achieved a best ARI of 0.6536, while the TDA-combined approach achieved 0.1077 (change: -0.5459). Note that the TDA approach used an estimated k rather than the true k, so differences partly reflect k estimation quality.

## Thesis-Ready Summary

On the Breast Cancer (Unsupervised) dataset (569 samples, 30 features, 2 true clusters, real), persistent homology was computed in 8 ambient dimensions (H0 and H1, threshold 2.0). TDA estimated 20 clusters (true: 2). Using TDA-estimated k with combined features, the best ARI changed from 0.6536 to 0.1077 (-0.5459), suggesting that the topological signal did not improve standard clustering for this geometry.
