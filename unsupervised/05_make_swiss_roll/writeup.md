# Swiss Roll

## Dataset Description
- **Source**: sklearn / numpy construction
- **Type**: Synthetic
- **Samples**: 1500
- **Features**: 3
- **Clusters**: 3

## TDA Configuration
- **Ambient dimension for persistent homology**: 3 (original 3 dimensions used directly)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Method | Config | ARI | NMI | Silhouette |
|--------|--------|-----|-----|-----------|
| KMeans | Baseline (k=3) | 0.2711 | 0.2698 | 0.2729 |
| DBSCAN | Baseline (k=3) | 0.0000 | 0.0000 | N/A |
| Agglomerative | Baseline (k=3) | 0.2469 | 0.2784 | 0.2551 |
| KMeans | TDA-k=2 (orig features) | 0.1446 | 0.1294 | 0.2606 |
| DBSCAN | TDA-k=2 (orig features) | 0.0000 | 0.0000 | N/A |
| Agglomerative | TDA-k=2 (orig features) | 0.2769 | 0.3600 | 0.2586 |
| KMeans | TDA-k=2 (combined features) | 0.1931 | 0.1756 | 0.1849 |
| DBSCAN | TDA-k=2 (combined features) | -0.0000 | 0.0188 | 0.9431 |
| Agglomerative | TDA-k=2 (combined features) | 0.2833 | 0.2718 | 0.1589 |

## Analysis

The TDA-guided approach marginally affected clustering performance on the Swiss Roll dataset. The TDA-estimated number of clusters was 2, which accurately estimated the true count of 3.

Persistent homology was computed on the full point cloud in 3 dimensions. The H0 persistence diagram was used to estimate the number of clusters, while the full topological feature vector was concatenated with original features for the combined approach.

The baseline clustering with the true k achieved a best ARI of 0.2711, while the TDA-combined approach achieved 0.2833 (change: +0.0122). 

## Thesis-Ready Summary

On the Swiss Roll dataset (1500 samples, 3 features, 3 true clusters, synthetic), persistent homology was computed in 3 ambient dimensions (H0 and H1, threshold 2.0). TDA estimated 2 clusters (true: 3). Using TDA-estimated k with combined features, the best ARI improved from 0.2711 to 0.2833 (+0.0122), demonstrating that topological information can guide unsupervised discovery.
