# Torus

## Dataset Description
- **Source**: sklearn / numpy construction
- **Type**: Synthetic
- **Samples**: 1000
- **Features**: 3
- **Clusters**: 4

## TDA Configuration
- **Ambient dimension for persistent homology**: 3 (original 3 dimensions used directly)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Method | Config | ARI | NMI | Silhouette |
|--------|--------|-----|-----|-----------|
| KMeans | Baseline (k=4) | 0.3957 | 0.4293 | 0.3333 |
| DBSCAN | Baseline (k=4) | 0.0000 | 0.0000 | N/A |
| Agglomerative | Baseline (k=4) | 0.5189 | 0.5312 | 0.2816 |
| KMeans | TDA-k=4 (orig features) | 0.3957 | 0.4293 | 0.3333 |
| DBSCAN | TDA-k=4 (orig features) | 0.0000 | 0.0000 | N/A |
| Agglomerative | TDA-k=4 (orig features) | 0.5189 | 0.5312 | 0.2816 |
| KMeans | TDA-k=4 (combined features) | 0.0365 | 0.0435 | 0.1791 |
| DBSCAN | TDA-k=4 (combined features) | 0.0000 | 0.0604 | 0.8922 |
| Agglomerative | TDA-k=4 (combined features) | 0.0258 | 0.0310 | 0.1629 |

## Analysis

The TDA-guided approach decreased clustering performance on the Torus dataset. The TDA-estimated number of clusters was 4, which accurately estimated the true count of 4.

Persistent homology was computed on the full point cloud in 3 dimensions. The H0 persistence diagram was used to estimate the number of clusters, while the full topological feature vector was concatenated with original features for the combined approach.

The baseline clustering with the true k achieved a best ARI of 0.5189, while the TDA-combined approach achieved 0.0365 (change: -0.4824). 

## Thesis-Ready Summary

On the Torus dataset (1000 samples, 3 features, 4 true clusters, synthetic), persistent homology was computed in 3 ambient dimensions (H0 and H1, threshold 2.0). TDA estimated 4 clusters (true: 4). Using TDA-estimated k with combined features, the best ARI changed from 0.5189 to 0.0365 (-0.4824), suggesting that the topological signal did not improve standard clustering for this geometry.
