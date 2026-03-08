# Varied Variance Blobs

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
| KMeans | Baseline (k=3) | 0.9821 | 0.9726 | 0.7817 |
| DBSCAN | Baseline (k=3) | 0.5706 | 0.7335 | 0.6783 |
| Agglomerative | Baseline (k=3) | 0.9940 | 0.9889 | 0.7815 |
| KMeans | TDA-k=2 (orig features) | 0.5706 | 0.7335 | 0.6783 |
| DBSCAN | TDA-k=2 (orig features) | 0.5706 | 0.7335 | 0.6783 |
| Agglomerative | TDA-k=2 (orig features) | 0.5706 | 0.7335 | 0.6783 |
| KMeans | TDA-k=2 (combined features) | 0.3764 | 0.4608 | 0.3933 |
| DBSCAN | TDA-k=2 (combined features) | 0.0883 | 0.3031 | 0.3574 |
| Agglomerative | TDA-k=2 (combined features) | 0.4258 | 0.5357 | 0.3857 |

## Analysis

The TDA-guided approach decreased clustering performance on the Varied Variance Blobs dataset. The TDA-estimated number of clusters was 2, which accurately estimated the true count of 3.

Persistent homology was computed on the full point cloud in 2 dimensions. The H0 persistence diagram was used to estimate the number of clusters, while the full topological feature vector was concatenated with original features for the combined approach.

The baseline clustering with the true k achieved a best ARI of 0.9940, while the TDA-combined approach achieved 0.4258 (change: -0.5682). 

## Thesis-Ready Summary

On the Varied Variance Blobs dataset (1000 samples, 2 features, 3 true clusters, synthetic), persistent homology was computed in 2 ambient dimensions (H0 and H1, threshold 2.0). TDA estimated 2 clusters (true: 3). Using TDA-estimated k with combined features, the best ARI changed from 0.9940 to 0.4258 (-0.5682), suggesting that the topological signal did not improve standard clustering for this geometry.
