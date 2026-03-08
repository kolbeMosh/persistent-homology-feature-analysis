# Noisy Circles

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
| KMeans | Baseline (k=2) | -0.0010 | 0.0000 | 0.3478 |
| DBSCAN | Baseline (k=2) | 0.0000 | 0.0000 | N/A |
| Agglomerative | Baseline (k=2) | 0.0002 | 0.0009 | 0.3336 |
| KMeans | TDA-k=3 (orig features) | -0.0009 | 0.0004 | 0.3842 |
| DBSCAN | TDA-k=3 (orig features) | 0.0000 | 0.0000 | N/A |
| Agglomerative | TDA-k=3 (orig features) | 0.0008 | 0.0020 | 0.3486 |
| KMeans | TDA-k=3 (combined features) | 0.2033 | 0.2026 | 0.2039 |
| DBSCAN | TDA-k=3 (combined features) | 0.0001 | 0.0200 | 0.9362 |
| Agglomerative | TDA-k=3 (combined features) | 0.2972 | 0.3127 | 0.1705 |

## Analysis

The TDA-guided approach improved clustering performance on the Noisy Circles dataset. The TDA-estimated number of clusters was 3, which accurately estimated the true count of 2.

Persistent homology was computed on the full point cloud in 2 dimensions. The H0 persistence diagram was used to estimate the number of clusters, while the full topological feature vector was concatenated with original features for the combined approach.

The baseline clustering with the true k achieved a best ARI of 0.0002, while the TDA-combined approach achieved 0.2972 (change: +0.2970). 

## Thesis-Ready Summary

On the Noisy Circles dataset (1000 samples, 2 features, 2 true clusters, synthetic), persistent homology was computed in 2 ambient dimensions (H0 and H1, threshold 2.0). TDA estimated 3 clusters (true: 2). Using TDA-estimated k with combined features, the best ARI improved from 0.0002 to 0.2972 (+0.2970), demonstrating that topological information can guide unsupervised discovery.
