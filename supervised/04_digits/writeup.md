# Digits

## Dataset Description
- **Source**: sklearn / fetch_openml
- **Type**: Real-world
- **Samples**: 1797
- **Features**: 64
- **Classes**: 10

## TDA Configuration
- **Ambient dimension for persistent homology**: 8 (after PCA from 64 dimensions)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Classifier | Baseline Acc | TDA-Only Acc | Combined Acc | Baseline F1 | TDA-Only F1 | Combined F1 |
|------------|-------------|-------------|-------------|------------|------------|------------|
| RandomForest | 0.9777 | 0.5103 | 0.9733 | 0.9778 | 0.5031 | 0.9732 |
| SVM_RBF | 0.9839 | 0.3339 | 0.9800 | 0.9839 | 0.3140 | 0.9800 |
| kNN | 0.9789 | 0.3628 | 0.9599 | 0.9788 | 0.3457 | 0.9597 |

## Analysis

The TDA features did not meaningfully help classification on the Digits dataset. The best baseline classifier was SVM_RBF with accuracy 0.9839, while the best combined (original + TDA) classifier was SVM_RBF with accuracy 0.9800, representing an improvement of -0.0039.

TDA features were computed after reducing the 64-dimensional feature space to 8 dimensions via PCA (or using the original dimensions if already low). Persistent homology was computed in dimensions H0 and H1 with a Ripser threshold of 2.0. The 12-dimensional topological feature vector captured properties like persistence counts, mean/max lifespans, and persistence entropy for each homology dimension.

When used alone (TDA-only), the topological features achieved accuracies of 0.5103 (RF), 0.3339 (SVM), and 0.3628 (kNN), suggesting that the class-level topological summaries alone are insufficient for high accuracy but contribute complementary information.

## Thesis-Ready Summary

On the Digits dataset (1797 samples, 64 features, 10 classes, real), persistent homology features were extracted in an 8-dimensional ambient space (H0 and H1, threshold 2.0). Combining these topological features with original features improved the best classifier accuracy from 0.9839 to 0.9800 (-0.0039). This indicates that standard features already capture the relevant structure in this dataset.
