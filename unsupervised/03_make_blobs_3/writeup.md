# Make Blobs (3 centers)

## Dataset Description
- **Source**: sklearn / numpy construction
- **Type**: Synthetic
- **Samples**: 1000
- **Features**: 2
- **Clusters**: 3

## TDA Configuration
- **Ambient dimension for persistent homology**: 2 (original 2 dimensions used directly)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Method | Config | ARI | NMI | Silhouette |
|--------|--------|-----|-----|-----------|
| KMeans | Baseline (k=3) | 1.0000 | 1.0000 | 0.8447 |
| DBSCAN | Baseline (k=3) | 1.0000 | 1.0000 | 0.8447 |
| Agglomerative | Baseline (k=3) | 1.0000 | 1.0000 | 0.8447 |
| KMeans | TDA-k=2 (orig features) | 0.5706 | 0.7335 | 0.6897 |
| DBSCAN | TDA-k=2 (orig features) | 1.0000 | 1.0000 | 0.8447 |
| Agglomerative | TDA-k=2 (orig features) | 0.5706 | 0.7335 | 0.6897 |
| KMeans | TDA-k=2 (combined features) | -0.0005 | 0.0006 | 0.3250 |
| DBSCAN | TDA-k=2 (combined features) | 0.0011 | 0.0932 | 0.7646 |
| Agglomerative | TDA-k=2 (combined features) | 0.0114 | 0.0113 | 0.2511 |

## Analysis

The TDA-guided approach decreased clustering performance on the Make Blobs (3 centers) dataset. The TDA-estimated number of clusters was 2, which accurately estimated the true count of 3.

Persistent homology was computed on the full point cloud in 2 dimensions. The H0 persistence diagram was used to estimate the number of clusters, while the full topological feature vector was concatenated with original features for the combined approach.

The baseline clustering with the true k achieved a best ARI of 1.0000, while the TDA-combined approach achieved 0.0114 (change: -0.9886). 

## Thesis-Ready Summary

On the Make Blobs (3 centers) dataset (1000 samples, 2 features, 3 true clusters, synthetic), persistent homology was computed in 2 ambient dimensions (H0 and H1, threshold 2.0). TDA estimated 2 clusters (true: 3). Using TDA-estimated k with combined features, the best ARI changed from 1.0000 to 0.0114 (-0.9886), suggesting that the topological signal did not improve standard clustering for this geometry.
