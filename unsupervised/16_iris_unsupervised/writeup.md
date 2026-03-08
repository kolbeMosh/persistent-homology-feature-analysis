# Iris (Unsupervised)

## Dataset Description
- **Source**: sklearn / numpy construction
- **Type**: Real-world
- **Samples**: 150
- **Features**: 4
- **Clusters**: 3

## TDA Configuration
- **Ambient dimension for persistent homology**: 4 (original 4 dimensions used directly)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Method | Config | ARI | NMI | Silhouette |
|--------|--------|-----|-----|-----------|
| KMeans | Baseline (k=3) | 0.6201 | 0.6595 | 0.4599 |
| DBSCAN | Baseline (k=3) | 0.4421 | 0.5114 | 0.6559 |
| Agglomerative | Baseline (k=3) | 0.6153 | 0.6755 | 0.4467 |
| KMeans | TDA-k=2 (orig features) | 0.5681 | 0.7337 | 0.5818 |
| DBSCAN | TDA-k=2 (orig features) | 0.4421 | 0.5114 | 0.6559 |
| Agglomerative | TDA-k=2 (orig features) | 0.5438 | 0.6925 | 0.5770 |
| KMeans | TDA-k=2 (combined features) | 0.5343 | 0.6583 | 0.3494 |
| DBSCAN | TDA-k=2 (combined features) | 0.0790 | 0.2436 | 0.8090 |
| Agglomerative | TDA-k=2 (combined features) | 0.5490 | 0.6759 | 0.3528 |

## Analysis

The TDA-guided approach decreased clustering performance on the Iris (Unsupervised) dataset. The TDA-estimated number of clusters was 2, which accurately estimated the true count of 3.

Persistent homology was computed on the full point cloud in 4 dimensions. The H0 persistence diagram was used to estimate the number of clusters, while the full topological feature vector was concatenated with original features for the combined approach.

The baseline clustering with the true k achieved a best ARI of 0.6201, while the TDA-combined approach achieved 0.5490 (change: -0.0712). 

## Thesis-Ready Summary

On the Iris (Unsupervised) dataset (150 samples, 4 features, 3 true clusters, real), persistent homology was computed in 4 ambient dimensions (H0 and H1, threshold 2.0). TDA estimated 2 clusters (true: 3). Using TDA-estimated k with combined features, the best ARI changed from 0.6201 to 0.5490 (-0.0712), suggesting that the topological signal did not improve standard clustering for this geometry.
