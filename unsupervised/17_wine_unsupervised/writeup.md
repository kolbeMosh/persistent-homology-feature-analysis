# Wine (Unsupervised)

## Dataset Description
- **Source**: sklearn / numpy construction
- **Type**: Real-world
- **Samples**: 178
- **Features**: 13
- **Clusters**: 3

## TDA Configuration
- **Ambient dimension for persistent homology**: 8 (after PCA from 13 dimensions)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Method | Config | ARI | NMI | Silhouette |
|--------|--------|-----|-----|-----------|
| KMeans | Baseline (k=3) | 0.8975 | 0.8759 | 0.2849 |
| DBSCAN | Baseline (k=3) | 0.0000 | 0.0000 | N/A |
| Agglomerative | Baseline (k=3) | 0.7899 | 0.7865 | 0.2774 |
| KMeans | TDA-k=20 (orig features) | 0.1846 | 0.4968 | 0.1289 |
| DBSCAN | TDA-k=20 (orig features) | 0.0000 | 0.0000 | N/A |
| Agglomerative | TDA-k=20 (orig features) | 0.1838 | 0.4711 | 0.1300 |
| KMeans | TDA-k=20 (combined features) | 0.2005 | 0.4697 | 0.1179 |
| DBSCAN | TDA-k=20 (combined features) | 0.0000 | 0.0000 | N/A |
| Agglomerative | TDA-k=20 (combined features) | 0.2109 | 0.4895 | 0.1262 |

## Analysis

The TDA-guided approach decreased clustering performance on the Wine (Unsupervised) dataset. The TDA-estimated number of clusters was 20, which overestimated (estimated 20 vs true 3) the true count of 3.

Persistent homology was computed on the full point cloud in 8 dimensions. The H0 persistence diagram was used to estimate the number of clusters, while the full topological feature vector was concatenated with original features for the combined approach.

The baseline clustering with the true k achieved a best ARI of 0.8975, while the TDA-combined approach achieved 0.2109 (change: -0.6866). Note that the TDA approach used an estimated k rather than the true k, so differences partly reflect k estimation quality.

## Thesis-Ready Summary

On the Wine (Unsupervised) dataset (178 samples, 13 features, 3 true clusters, real), persistent homology was computed in 8 ambient dimensions (H0 and H1, threshold 2.0). TDA estimated 20 clusters (true: 3). Using TDA-estimated k with combined features, the best ARI changed from 0.8975 to 0.2109 (-0.6866), suggesting that the topological signal did not improve standard clustering for this geometry.
