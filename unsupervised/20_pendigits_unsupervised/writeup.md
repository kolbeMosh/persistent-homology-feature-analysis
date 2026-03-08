# Pendigits (Unsupervised)

## Dataset Description
- **Source**: sklearn / numpy construction
- **Type**: Real-world
- **Samples**: 1000
- **Features**: 16
- **Clusters**: 10

## TDA Configuration
- **Ambient dimension for persistent homology**: 8 (after PCA from 16 dimensions)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Method | Config | ARI | NMI | Silhouette |
|--------|--------|-----|-----|-----------|
| KMeans | Baseline (k=10) | 0.5771 | 0.7323 | 0.2919 |
| DBSCAN | Baseline (k=10) | 0.0000 | 0.0000 | N/A |
| Agglomerative | Baseline (k=10) | 0.5875 | 0.7542 | 0.2827 |
| KMeans | TDA-k=3 (orig features) | 0.2233 | 0.4256 | 0.2152 |
| DBSCAN | TDA-k=3 (orig features) | 0.0000 | 0.0000 | N/A |
| Agglomerative | TDA-k=3 (orig features) | 0.2049 | 0.4321 | 0.2134 |
| KMeans | TDA-k=3 (combined features) | 0.2006 | 0.3529 | 0.1614 |
| DBSCAN | TDA-k=3 (combined features) | 0.0000 | 0.0000 | N/A |
| Agglomerative | TDA-k=3 (combined features) | 0.1823 | 0.3794 | 0.1688 |

## Analysis

The TDA-guided approach decreased clustering performance on the Pendigits (Unsupervised) dataset. The TDA-estimated number of clusters was 3, which underestimated (estimated 3 vs true 10) the true count of 10.

Persistent homology was computed on the full point cloud in 8 dimensions. The H0 persistence diagram was used to estimate the number of clusters, while the full topological feature vector was concatenated with original features for the combined approach.

The baseline clustering with the true k achieved a best ARI of 0.5875, while the TDA-combined approach achieved 0.2006 (change: -0.3869). Note that the TDA approach used an estimated k rather than the true k, so differences partly reflect k estimation quality.

## Thesis-Ready Summary

On the Pendigits (Unsupervised) dataset (1000 samples, 16 features, 10 true clusters, real), persistent homology was computed in 8 ambient dimensions (H0 and H1, threshold 2.0). TDA estimated 3 clusters (true: 10). Using TDA-estimated k with combined features, the best ARI changed from 0.5875 to 0.2006 (-0.3869), suggesting that the topological signal did not improve standard clustering for this geometry.
