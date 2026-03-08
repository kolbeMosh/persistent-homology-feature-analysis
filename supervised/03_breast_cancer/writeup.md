# Breast Cancer

## Dataset Description
- **Source**: sklearn / fetch_openml
- **Type**: Real-world
- **Samples**: 569
- **Features**: 30
- **Classes**: 2

## TDA Configuration
- **Ambient dimension for persistent homology**: 8 (after PCA from 30 dimensions)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Classifier | Baseline Acc | TDA-Only Acc | Combined Acc | Baseline F1 | TDA-Only F1 | Combined F1 |
|------------|-------------|-------------|-------------|------------|------------|------------|
| RandomForest | 0.9561 | 0.8753 | 0.9526 | 0.9529 | 0.8658 | 0.9487 |
| SVM_RBF | 0.9772 | 0.7979 | 0.9613 | 0.9754 | 0.7766 | 0.9583 |
| kNN | 0.9631 | 0.8014 | 0.9578 | 0.9599 | 0.7891 | 0.9544 |

## Analysis

The TDA features did not meaningfully help classification on the Breast Cancer dataset. The best baseline classifier was SVM_RBF with accuracy 0.9772, while the best combined (original + TDA) classifier was SVM_RBF with accuracy 0.9613, representing an improvement of -0.0158.

TDA features were computed after reducing the 30-dimensional feature space to 8 dimensions via PCA (or using the original dimensions if already low). Persistent homology was computed in dimensions H0 and H1 with a Ripser threshold of 2.0. The 12-dimensional topological feature vector captured properties like persistence counts, mean/max lifespans, and persistence entropy for each homology dimension.

When used alone (TDA-only), the topological features achieved accuracies of 0.8753 (RF), 0.7979 (SVM), and 0.8014 (kNN), suggesting that the class-level topological summaries carry substantial discriminative signal.

## Thesis-Ready Summary

On the Breast Cancer dataset (569 samples, 30 features, 2 classes, real), persistent homology features were extracted in an 8-dimensional ambient space (H0 and H1, threshold 2.0). Combining these topological features with original features improved the best classifier accuracy from 0.9772 to 0.9613 (-0.0158). This indicates that standard features already capture the relevant structure in this dataset.
