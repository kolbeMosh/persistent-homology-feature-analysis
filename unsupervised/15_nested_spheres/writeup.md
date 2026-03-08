# Nested Spheres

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
| KMeans | Baseline (k=2) | 0.0061 | 0.0051 | 0.2053 |
| DBSCAN | Baseline (k=2) | 0.9099 | 0.8609 | 0.0876 |
| Agglomerative | Baseline (k=2) | 0.1725 | 0.2853 | 0.2789 |
| KMeans | TDA-k=2 (orig features) | 0.0061 | 0.0051 | 0.2053 |
| DBSCAN | TDA-k=2 (orig features) | 0.9099 | 0.8609 | 0.0876 |
| Agglomerative | TDA-k=2 (orig features) | 0.1725 | 0.2853 | 0.2789 |
| KMeans | TDA-k=2 (combined features) | 0.9880 | 0.9735 | 0.3756 |
| DBSCAN | TDA-k=2 (combined features) | 0.0173 | 0.1098 | 0.5364 |
| Agglomerative | TDA-k=2 (combined features) | 1.0000 | 1.0000 | 0.3753 |

## Analysis

The TDA-guided approach improved clustering performance on the Nested Spheres dataset. The TDA-estimated number of clusters was 2, which accurately estimated the true count of 2.

Persistent homology was computed on the full point cloud in 3 dimensions. The H0 persistence diagram was used to estimate the number of clusters, while the full topological feature vector was concatenated with original features for the combined approach.

The baseline clustering with the true k achieved a best ARI of 0.9099, while the TDA-combined approach achieved 1.0000 (change: +0.0901). 

## Thesis-Ready Summary

On the Nested Spheres dataset (1000 samples, 3 features, 2 true clusters, synthetic), persistent homology was computed in 3 ambient dimensions (H0 and H1, threshold 2.0). TDA estimated 2 clusters (true: 2). Using TDA-estimated k with combined features, the best ARI improved from 0.9099 to 1.0000 (+0.0901), demonstrating that topological information can guide unsupervised discovery.
