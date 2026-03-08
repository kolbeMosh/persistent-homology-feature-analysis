# S-Curve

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
| KMeans | Baseline (k=3) | 0.2755 | 0.3830 | 0.2883 |
| DBSCAN | Baseline (k=3) | 0.0000 | 0.0000 | N/A |
| Agglomerative | Baseline (k=3) | 0.2933 | 0.3963 | 0.2473 |
| KMeans | TDA-k=2 (orig features) | 0.4547 | 0.5227 | 0.2783 |
| DBSCAN | TDA-k=2 (orig features) | 0.0000 | 0.0000 | N/A |
| Agglomerative | TDA-k=2 (orig features) | 0.3109 | 0.3361 | 0.2388 |
| KMeans | TDA-k=2 (combined features) | 0.0041 | 0.0041 | 0.1852 |
| DBSCAN | TDA-k=2 (combined features) | 0.0001 | 0.0570 | 0.8597 |
| Agglomerative | TDA-k=2 (combined features) | 0.0298 | 0.0258 | 0.1430 |

## Analysis

The TDA-guided approach decreased clustering performance on the S-Curve dataset. The TDA-estimated number of clusters was 2, which accurately estimated the true count of 3.

Persistent homology was computed on the full point cloud in 3 dimensions. The H0 persistence diagram was used to estimate the number of clusters, while the full topological feature vector was concatenated with original features for the combined approach.

The baseline clustering with the true k achieved a best ARI of 0.2933, while the TDA-combined approach achieved 0.0298 (change: -0.2635). 

## Thesis-Ready Summary

On the S-Curve dataset (1500 samples, 3 features, 3 true clusters, synthetic), persistent homology was computed in 3 ambient dimensions (H0 and H1, threshold 2.0). TDA estimated 2 clusters (true: 3). Using TDA-estimated k with combined features, the best ARI changed from 0.2933 to 0.0298 (-0.2635), suggesting that the topological signal did not improve standard clustering for this geometry.
