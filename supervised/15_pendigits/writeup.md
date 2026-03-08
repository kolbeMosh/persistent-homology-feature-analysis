# Pendigits

## Dataset Description
- **Source**: sklearn / fetch_openml
- **Type**: Real-world
- **Samples**: 5000
- **Features**: 16
- **Classes**: 10

## TDA Configuration
- **Ambient dimension for persistent homology**: 8 (after PCA from 16 dimensions)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Classifier | Baseline Acc | TDA-Only Acc | Combined Acc | Baseline F1 | TDA-Only F1 | Combined F1 |
|------------|-------------|-------------|-------------|------------|------------|------------|
| RandomForest | 0.9906 | 0.9270 | 0.9890 | 0.9907 | 0.9272 | 0.9891 |
| SVM_RBF | 0.9926 | 0.4778 | 0.9828 | 0.9927 | 0.4760 | 0.9828 |
| kNN | 0.9880 | 0.7140 | 0.9656 | 0.9880 | 0.7136 | 0.9657 |

## Analysis

The TDA features did not meaningfully help classification on the Pendigits dataset. The best baseline classifier was SVM_RBF with accuracy 0.9926, while the best combined (original + TDA) classifier was RandomForest with accuracy 0.9890, representing an improvement of -0.0036.

TDA features were computed after reducing the 16-dimensional feature space to 8 dimensions via PCA (or using the original dimensions if already low). Persistent homology was computed in dimensions H0 and H1 with a Ripser threshold of 2.0. The 12-dimensional topological feature vector captured properties like persistence counts, mean/max lifespans, and persistence entropy for each homology dimension.

When used alone (TDA-only), the topological features achieved accuracies of 0.9270 (RF), 0.4778 (SVM), and 0.7140 (kNN), suggesting that the class-level topological summaries carry substantial discriminative signal.

## Thesis-Ready Summary

On the Pendigits dataset (5000 samples, 16 features, 10 classes, real), persistent homology features were extracted in an 8-dimensional ambient space (H0 and H1, threshold 2.0). Combining these topological features with original features improved the best classifier accuracy from 0.9926 to 0.9890 (-0.0036). This indicates that standard features already capture the relevant structure in this dataset.
