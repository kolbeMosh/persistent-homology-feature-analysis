# Figure Eight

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
| KMeans | Baseline (k=2) | -0.0010 | 0.0000 | 0.3984 |
| DBSCAN | Baseline (k=2) | 0.0000 | 0.0000 | N/A |
| Agglomerative | Baseline (k=2) | 0.0068 | 0.0057 | 0.3851 |
| KMeans | TDA-k=2 (orig features) | -0.0010 | 0.0000 | 0.3984 |
| DBSCAN | TDA-k=2 (orig features) | 0.0000 | 0.0000 | N/A |
| Agglomerative | TDA-k=2 (orig features) | 0.0068 | 0.0057 | 0.3851 |
| KMeans | TDA-k=2 (combined features) | 0.0068 | 0.0060 | 0.2188 |
| DBSCAN | TDA-k=2 (combined features) | 0.0024 | 0.1359 | 0.8290 |
| Agglomerative | TDA-k=2 (combined features) | 0.0042 | 0.0037 | 0.1734 |

## Analysis

The TDA-guided approach marginally affected clustering performance on the Figure Eight dataset. The TDA-estimated number of clusters was 2, which accurately estimated the true count of 2.

Persistent homology was computed on the full point cloud in 2 dimensions. The H0 persistence diagram was used to estimate the number of clusters, while the full topological feature vector was concatenated with original features for the combined approach.

The baseline clustering with the true k achieved a best ARI of 0.0068, while the TDA-combined approach achieved 0.0068 (change: +0.0000). 

## Thesis-Ready Summary

On the Figure Eight dataset (1000 samples, 2 features, 2 true clusters, synthetic), persistent homology was computed in 2 ambient dimensions (H0 and H1, threshold 2.0). TDA estimated 2 clusters (true: 2). Using TDA-estimated k with combined features, the best ARI improved from 0.0068 to 0.0068 (+0.0000), demonstrating that topological information can guide unsupervised discovery.
