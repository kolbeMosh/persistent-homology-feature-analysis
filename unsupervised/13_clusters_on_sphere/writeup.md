# Clusters on Sphere

## Dataset Description
- **Source**: sklearn / numpy construction
- **Type**: Synthetic
- **Samples**: 1000
- **Features**: 3
- **Clusters**: 5

## TDA Configuration
- **Ambient dimension for persistent homology**: 3 (original 3 dimensions used directly)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Method | Config | ARI | NMI | Silhouette |
|--------|--------|-----|-----|-----------|
| KMeans | Baseline (k=5) | 1.0000 | 1.0000 | 0.8736 |
| DBSCAN | Baseline (k=5) | 1.0000 | 1.0000 | 0.8736 |
| Agglomerative | Baseline (k=5) | 1.0000 | 1.0000 | 0.8736 |
| KMeans | TDA-k=4 (orig features) | 0.7819 | 0.9057 | 0.7886 |
| DBSCAN | TDA-k=4 (orig features) | 1.0000 | 1.0000 | 0.8736 |
| Agglomerative | TDA-k=4 (orig features) | 0.7819 | 0.9057 | 0.7886 |
| KMeans | TDA-k=4 (combined features) | 0.0709 | 0.0943 | 0.1823 |
| DBSCAN | TDA-k=4 (combined features) | 0.0005 | 0.0727 | 0.9070 |
| Agglomerative | TDA-k=4 (combined features) | 0.1346 | 0.2090 | 0.1612 |

## Analysis

The TDA-guided approach decreased clustering performance on the Clusters on Sphere dataset. The TDA-estimated number of clusters was 4, which accurately estimated the true count of 5.

Persistent homology was computed on the full point cloud in 3 dimensions. The H0 persistence diagram was used to estimate the number of clusters, while the full topological feature vector was concatenated with original features for the combined approach.

The baseline clustering with the true k achieved a best ARI of 1.0000, while the TDA-combined approach achieved 0.1346 (change: -0.8654). 

## Thesis-Ready Summary

On the Clusters on Sphere dataset (1000 samples, 3 features, 5 true clusters, synthetic), persistent homology was computed in 3 ambient dimensions (H0 and H1, threshold 2.0). TDA estimated 4 clusters (true: 5). Using TDA-estimated k with combined features, the best ARI changed from 1.0000 to 0.1346 (-0.8654), suggesting that the topological signal did not improve standard clustering for this geometry.
