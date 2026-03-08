# Optdigits

## Dataset Description
- **Source**: sklearn / fetch_openml
- **Type**: Real-world
- **Samples**: 5000
- **Features**: 64
- **Classes**: 10

## TDA Configuration
- **Ambient dimension for persistent homology**: 8 (after PCA from 64 dimensions)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Classifier | Baseline Acc | TDA-Only Acc | Combined Acc | Baseline F1 | TDA-Only F1 | Combined F1 |
|------------|-------------|-------------|-------------|------------|------------|------------|
| RandomForest | 0.9920 | 0.8102 | 0.9894 | 0.9920 | 0.8094 | 0.9894 |
| SVM_RBF | 0.9892 | 0.3916 | 0.9890 | 0.9892 | 0.3740 | 0.9890 |
| kNN | 0.9758 | 0.6384 | 0.9628 | 0.9758 | 0.6319 | 0.9626 |

## Analysis

The TDA features did not meaningfully help classification on the Optdigits dataset. The best baseline classifier was RandomForest with accuracy 0.9920, while the best combined (original + TDA) classifier was RandomForest with accuracy 0.9894, representing an improvement of -0.0026.

TDA features were computed after reducing the 64-dimensional feature space to 8 dimensions via PCA (or using the original dimensions if already low). Persistent homology was computed in dimensions H0 and H1 with a Ripser threshold of 2.0. The 12-dimensional topological feature vector captured properties like persistence counts, mean/max lifespans, and persistence entropy for each homology dimension.

When used alone (TDA-only), the topological features achieved accuracies of 0.8102 (RF), 0.3916 (SVM), and 0.6384 (kNN), suggesting that the class-level topological summaries carry substantial discriminative signal.

## Thesis-Ready Summary

On the Optdigits dataset (5000 samples, 64 features, 10 classes, real), persistent homology features were extracted in an 8-dimensional ambient space (H0 and H1, threshold 2.0). Combining these topological features with original features improved the best classifier accuracy from 0.9920 to 0.9894 (-0.0026). This indicates that standard features already capture the relevant structure in this dataset.
