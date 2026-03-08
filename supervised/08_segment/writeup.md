# Segment

## Dataset Description
- **Source**: sklearn / fetch_openml
- **Type**: Real-world
- **Samples**: 2310
- **Features**: 19
- **Classes**: 7

## TDA Configuration
- **Ambient dimension for persistent homology**: 8 (after PCA from 19 dimensions)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Classifier | Baseline Acc | TDA-Only Acc | Combined Acc | Baseline F1 | TDA-Only F1 | Combined F1 |
|------------|-------------|-------------|-------------|------------|------------|------------|
| RandomForest | 0.9801 | 0.7636 | 0.9775 | 0.9801 | 0.7637 | 0.9775 |
| SVM_RBF | 0.9403 | 0.5043 | 0.9199 | 0.9396 | 0.4948 | 0.9192 |
| kNN | 0.9355 | 0.5823 | 0.8957 | 0.9348 | 0.5809 | 0.8936 |

## Analysis

The TDA features did not meaningfully help classification on the Segment dataset. The best baseline classifier was RandomForest with accuracy 0.9801, while the best combined (original + TDA) classifier was RandomForest with accuracy 0.9775, representing an improvement of -0.0026.

TDA features were computed after reducing the 19-dimensional feature space to 8 dimensions via PCA (or using the original dimensions if already low). Persistent homology was computed in dimensions H0 and H1 with a Ripser threshold of 2.0. The 12-dimensional topological feature vector captured properties like persistence counts, mean/max lifespans, and persistence entropy for each homology dimension.

When used alone (TDA-only), the topological features achieved accuracies of 0.7636 (RF), 0.5043 (SVM), and 0.5823 (kNN), suggesting that the class-level topological summaries carry substantial discriminative signal.

## Thesis-Ready Summary

On the Segment dataset (2310 samples, 19 features, 7 classes, real), persistent homology features were extracted in an 8-dimensional ambient space (H0 and H1, threshold 2.0). Combining these topological features with original features improved the best classifier accuracy from 0.9801 to 0.9775 (-0.0026). This indicates that standard features already capture the relevant structure in this dataset.
