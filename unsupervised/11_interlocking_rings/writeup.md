# Interlocking Rings

## Dataset Description
- **Source**: sklearn / numpy construction
- **Type**: Synthetic
- **Samples**: 1000
- **Features**: 3
- **Clusters**: 2

## TDA Configuration
- **Ambient dimension for persistent homology**: 3 (original 3 dimensions used directly)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Method | Config | ARI | NMI | Silhouette |
|--------|--------|-----|-----|-----------|
| KMeans | Baseline (k=2) | 0.0017 | 0.0020 | 0.2748 |
| DBSCAN | Baseline (k=2) | 0.0000 | 0.0000 | N/A |
| Agglomerative | Baseline (k=2) | 0.0072 | 0.0066 | 0.2477 |
| KMeans | TDA-k=2 (orig features) | 0.0017 | 0.0020 | 0.2748 |
| DBSCAN | TDA-k=2 (orig features) | 0.0000 | 0.0000 | N/A |
| Agglomerative | TDA-k=2 (orig features) | 0.0072 | 0.0066 | 0.2477 |
| KMeans | TDA-k=2 (combined features) | 0.0037 | 0.0035 | 0.2259 |
| DBSCAN | TDA-k=2 (combined features) | 0.0008 | 0.0951 | 0.8511 |
| Agglomerative | TDA-k=2 (combined features) | 0.0068 | 0.0059 | 0.1641 |

## Analysis

The TDA-guided approach marginally affected clustering performance on the Interlocking Rings dataset. The TDA-estimated number of clusters was 2, which accurately estimated the true count of 2.

Persistent homology was computed on the full point cloud in 3 dimensions. The H0 persistence diagram was used to estimate the number of clusters, while the full topological feature vector was concatenated with original features for the combined approach.

The baseline clustering with the true k achieved a best ARI of 0.0072, while the TDA-combined approach achieved 0.0068 (change: -0.0004). 

## Thesis-Ready Summary

On the Interlocking Rings dataset (1000 samples, 3 features, 2 true clusters, synthetic), persistent homology was computed in 3 ambient dimensions (H0 and H1, threshold 2.0). TDA estimated 2 clusters (true: 2). Using TDA-estimated k with combined features, the best ARI changed from 0.0072 to 0.0068 (-0.0004), suggesting that the topological signal did not improve standard clustering for this geometry.
