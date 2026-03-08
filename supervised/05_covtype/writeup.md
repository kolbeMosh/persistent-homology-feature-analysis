# Covertype

## Dataset Description
- **Source**: sklearn / fetch_openml
- **Type**: Real-world
- **Samples**: 5000
- **Features**: 54
- **Classes**: 7

## TDA Configuration
- **Ambient dimension for persistent homology**: 8 (after PCA from 54 dimensions)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Classifier | Baseline Acc | TDA-Only Acc | Combined Acc | Baseline F1 | TDA-Only F1 | Combined F1 |
|------------|-------------|-------------|-------------|------------|------------|------------|
| RandomForest | 0.7778 | 0.6338 | 0.7580 | 0.5866 | 0.4290 | 0.5586 |
| SVM_RBF | 0.7152 | 0.5050 | 0.7100 | 0.4535 | 0.1597 | 0.4314 |
| kNN | 0.7058 | 0.5628 | 0.6758 | 0.5156 | 0.2840 | 0.4769 |

## Analysis

The TDA features did not meaningfully help classification on the Covertype dataset. The best baseline classifier was RandomForest with accuracy 0.7778, while the best combined (original + TDA) classifier was RandomForest with accuracy 0.7580, representing an improvement of -0.0198.

TDA features were computed after reducing the 54-dimensional feature space to 8 dimensions via PCA (or using the original dimensions if already low). Persistent homology was computed in dimensions H0 and H1 with a Ripser threshold of 2.0. The 12-dimensional topological feature vector captured properties like persistence counts, mean/max lifespans, and persistence entropy for each homology dimension.

When used alone (TDA-only), the topological features achieved accuracies of 0.6338 (RF), 0.5050 (SVM), and 0.5628 (kNN), suggesting that the class-level topological summaries alone are insufficient for high accuracy but contribute complementary information.

## Thesis-Ready Summary

On the Covertype dataset (5000 samples, 54 features, 7 classes, real), persistent homology features were extracted in an 8-dimensional ambient space (H0 and H1, threshold 2.0). Combining these topological features with original features improved the best classifier accuracy from 0.7778 to 0.7580 (-0.0198). This indicates that standard features already capture the relevant structure in this dataset.
