# Make Moons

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
| KMeans | Baseline (k=2) | 0.4783 | 0.3803 | 0.4972 |
| DBSCAN | Baseline (k=2) | 1.0000 | 1.0000 | 0.3912 |
| Agglomerative | Baseline (k=2) | 0.6721 | 0.6440 | 0.4607 |
| KMeans | TDA-k=2 (orig features) | 0.4783 | 0.3803 | 0.4972 |
| DBSCAN | TDA-k=2 (orig features) | 1.0000 | 1.0000 | 0.3912 |
| Agglomerative | TDA-k=2 (orig features) | 0.6721 | 0.6440 | 0.4607 |
| KMeans | TDA-k=2 (combined features) | 0.0068 | 0.0060 | 0.1918 |
| DBSCAN | TDA-k=2 (combined features) | 0.0003 | 0.0556 | 0.9233 |
| Agglomerative | TDA-k=2 (combined features) | 0.0001 | 0.0008 | 0.1770 |

## Analysis

The TDA-guided approach decreased clustering performance on the Make Moons dataset. The TDA-estimated number of clusters was 2, which accurately estimated the true count of 2.

Persistent homology was computed on the full point cloud in 2 dimensions. The H0 persistence diagram was used to estimate the number of clusters, while the full topological feature vector was concatenated with original features for the combined approach.

The baseline clustering with the true k achieved a best ARI of 1.0000, while the TDA-combined approach achieved 0.0068 (change: -0.9932). 

## Thesis-Ready Summary

On the Make Moons dataset (1000 samples, 2 features, 2 true clusters, synthetic), persistent homology was computed in 2 ambient dimensions (H0 and H1, threshold 2.0). TDA estimated 2 clusters (true: 2). Using TDA-estimated k with combined features, the best ARI changed from 1.0000 to 0.0068 (-0.9932), suggesting that the topological signal did not improve standard clustering for this geometry.
