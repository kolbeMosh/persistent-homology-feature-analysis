# Wine

## Dataset Description
- **Source**: sklearn / fetch_openml
- **Type**: Real-world
- **Samples**: 178
- **Features**: 13
- **Classes**: 3

## TDA Configuration
- **Ambient dimension for persistent homology**: 8 (after PCA from 13 dimensions)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Classifier | Baseline Acc | TDA-Only Acc | Combined Acc | Baseline F1 | TDA-Only F1 | Combined F1 |
|------------|-------------|-------------|-------------|------------|------------|------------|
| RandomForest | 0.9775 | 0.8200 | 0.9662 | 0.9784 | 0.8232 | 0.9679 |
| SVM_RBF | 0.9833 | 0.8311 | 0.9721 | 0.9834 | 0.8322 | 0.9721 |
| kNN | 0.9717 | 0.8370 | 0.9384 | 0.9721 | 0.8392 | 0.9396 |

## Analysis

The TDA features did not meaningfully help classification on the Wine dataset. The best baseline classifier was SVM_RBF with accuracy 0.9833, while the best combined (original + TDA) classifier was SVM_RBF with accuracy 0.9721, representing an improvement of -0.0113.

TDA features were computed after reducing the 13-dimensional feature space to 8 dimensions via PCA (or using the original dimensions if already low). Persistent homology was computed in dimensions H0 and H1 with a Ripser threshold of 2.0. The 12-dimensional topological feature vector captured properties like persistence counts, mean/max lifespans, and persistence entropy for each homology dimension.

When used alone (TDA-only), the topological features achieved accuracies of 0.8200 (RF), 0.8311 (SVM), and 0.8370 (kNN), suggesting that the class-level topological summaries carry substantial discriminative signal.

## Thesis-Ready Summary

On the Wine dataset (178 samples, 13 features, 3 classes, real), persistent homology features were extracted in an 8-dimensional ambient space (H0 and H1, threshold 2.0). Combining these topological features with original features improved the best classifier accuracy from 0.9833 to 0.9721 (-0.0113). This indicates that standard features already capture the relevant structure in this dataset.
