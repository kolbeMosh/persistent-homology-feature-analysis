# Noisy Moons

## Dataset Description
- **Source**: sklearn / numpy construction
- **Type**: Synthetic
- **Samples**: 1000
- **Features**: 2
- **Clusters**: 2

## TDA Configuration
- **Ambient dimension for persistent homology**: 2 (original 2 dimensions used directly)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Method | Config | ARI | NMI | Silhouette |
|--------|--------|-----|-----|-----------|
| KMeans | Baseline (k=2) | 0.4701 | 0.3730 | 0.4815 |
| DBSCAN | Baseline (k=2) | 0.0000 | 0.0000 | N/A |
| Agglomerative | Baseline (k=2) | 0.6953 | 0.6549 | 0.4341 |
| KMeans | TDA-k=3 (orig features) | 0.3764 | 0.3426 | 0.4317 |
| DBSCAN | TDA-k=3 (orig features) | 0.0000 | 0.0000 | N/A |
| Agglomerative | TDA-k=3 (orig features) | 0.5253 | 0.5575 | 0.3579 |
| KMeans | TDA-k=3 (combined features) | 0.0317 | 0.0363 | 0.1986 |
| DBSCAN | TDA-k=3 (combined features) | 0.0015 | 0.0653 | 0.7757 |
| Agglomerative | TDA-k=3 (combined features) | 0.0273 | 0.0897 | 0.1711 |

## Analysis

The TDA-guided approach decreased clustering performance on the Noisy Moons dataset. The TDA-estimated number of clusters was 3, which accurately estimated the true count of 2.

Persistent homology was computed on the full point cloud in 2 dimensions. The H0 persistence diagram was used to estimate the number of clusters, while the full topological feature vector was concatenated with original features for the combined approach.

The baseline clustering with the true k achieved a best ARI of 0.6953, while the TDA-combined approach achieved 0.0317 (change: -0.6636). 

## Thesis-Ready Summary

On the Noisy Moons dataset (1000 samples, 2 features, 2 true clusters, synthetic), persistent homology was computed in 2 ambient dimensions (H0 and H1, threshold 2.0). TDA estimated 3 clusters (true: 2). Using TDA-estimated k with combined features, the best ARI changed from 0.6953 to 0.0317 (-0.6636), suggesting that the topological signal did not improve standard clustering for this geometry.
