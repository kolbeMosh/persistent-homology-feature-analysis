# Ionosphere

## Dataset Description
- **Source**: sklearn / fetch_openml
- **Type**: Real-world
- **Samples**: 351
- **Features**: 34
- **Classes**: 2

## TDA Configuration
- **Ambient dimension for persistent homology**: 8 (after PCA from 34 dimensions)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Classifier | Baseline Acc | TDA-Only Acc | Combined Acc | Baseline F1 | TDA-Only F1 | Combined F1 |
|------------|-------------|-------------|-------------|------------|------------|------------|
| RandomForest | 0.9344 | 0.8804 | 0.9288 | 0.9280 | 0.8686 | 0.9212 |
| SVM_RBF | 0.9401 | 0.8576 | 0.9231 | 0.9330 | 0.8478 | 0.9146 |
| kNN | 0.8404 | 0.8661 | 0.8632 | 0.8071 | 0.8489 | 0.8410 |

## Analysis

The TDA features did not meaningfully help classification on the Ionosphere dataset. The best baseline classifier was SVM_RBF with accuracy 0.9401, while the best combined (original + TDA) classifier was RandomForest with accuracy 0.9288, representing an improvement of -0.0113.

TDA features were computed after reducing the 34-dimensional feature space to 8 dimensions via PCA (or using the original dimensions if already low). Persistent homology was computed in dimensions H0 and H1 with a Ripser threshold of 2.0. The 12-dimensional topological feature vector captured properties like persistence counts, mean/max lifespans, and persistence entropy for each homology dimension.

When used alone (TDA-only), the topological features achieved accuracies of 0.8804 (RF), 0.8576 (SVM), and 0.8661 (kNN), suggesting that the class-level topological summaries carry substantial discriminative signal.

## Thesis-Ready Summary

On the Ionosphere dataset (351 samples, 34 features, 2 classes, real), persistent homology features were extracted in an 8-dimensional ambient space (H0 and H1, threshold 2.0). Combining these topological features with original features improved the best classifier accuracy from 0.9401 to 0.9288 (-0.0113). This indicates that standard features already capture the relevant structure in this dataset.
