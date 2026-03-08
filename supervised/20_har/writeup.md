# HAR

## Dataset Description
- **Source**: sklearn / fetch_openml
- **Type**: Real-world
- **Samples**: 5000
- **Features**: 561
- **Classes**: 6

## TDA Configuration
- **Ambient dimension for persistent homology**: 8 (after PCA from 561 dimensions)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Classifier | Baseline Acc | TDA-Only Acc | Combined Acc | Baseline F1 | TDA-Only F1 | Combined F1 |
|------------|-------------|-------------|-------------|------------|------------|------------|
| RandomForest | 0.9768 | 0.6724 | 0.9772 | 0.9763 | 0.6553 | 0.9767 |
| SVM_RBF | 0.9800 | 0.4560 | 0.9808 | 0.9806 | 0.3803 | 0.9814 |
| kNN | 0.9502 | 0.5944 | 0.9492 | 0.9519 | 0.5746 | 0.9507 |

## Analysis

The TDA features did not meaningfully help classification on the HAR dataset. The best baseline classifier was SVM_RBF with accuracy 0.9800, while the best combined (original + TDA) classifier was SVM_RBF with accuracy 0.9808, representing an improvement of +0.0008.

TDA features were computed after reducing the 561-dimensional feature space to 8 dimensions via PCA (or using the original dimensions if already low). Persistent homology was computed in dimensions H0 and H1 with a Ripser threshold of 2.0. The 12-dimensional topological feature vector captured properties like persistence counts, mean/max lifespans, and persistence entropy for each homology dimension.

When used alone (TDA-only), the topological features achieved accuracies of 0.6724 (RF), 0.4560 (SVM), and 0.5944 (kNN), suggesting that the class-level topological summaries alone are insufficient for high accuracy but contribute complementary information.

## Thesis-Ready Summary

On the HAR dataset (5000 samples, 561 features, 6 classes, real), persistent homology features were extracted in an 8-dimensional ambient space (H0 and H1, threshold 2.0). Combining these topological features with original features improved the best classifier accuracy from 0.9800 to 0.9808 (+0.0008). This indicates that standard features already capture the relevant structure in this dataset.
