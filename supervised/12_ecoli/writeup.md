# Ecoli

## Dataset Description
- **Source**: sklearn / fetch_openml
- **Type**: Real-world
- **Samples**: 336
- **Features**: 7
- **Classes**: 8

## TDA Configuration
- **Ambient dimension for persistent homology**: 7 (original 7 dimensions used directly)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Classifier | Baseline Acc | TDA-Only Acc | Combined Acc | Baseline F1 | TDA-Only F1 | Combined F1 |
|------------|-------------|-------------|-------------|------------|------------|------------|
| RandomForest | 0.8779 | 0.7146 | 0.8543 | 0.7132 | 0.4619 | 0.6555 |
| SVM_RBF | 0.8722 | 0.7055 | 0.8514 | 0.7536 | 0.4431 | 0.7117 |
| kNN | 0.8662 | 0.6966 | 0.8393 | 0.7162 | 0.4646 | 0.7073 |

## Analysis

The TDA features did not meaningfully help classification on the Ecoli dataset. The best baseline classifier was RandomForest with accuracy 0.8779, while the best combined (original + TDA) classifier was RandomForest with accuracy 0.8543, representing an improvement of -0.0237.

TDA features were computed after reducing the 7-dimensional feature space to 7 dimensions via PCA (or using the original dimensions if already low). Persistent homology was computed in dimensions H0 and H1 with a Ripser threshold of 2.0. The 12-dimensional topological feature vector captured properties like persistence counts, mean/max lifespans, and persistence entropy for each homology dimension.

When used alone (TDA-only), the topological features achieved accuracies of 0.7146 (RF), 0.7055 (SVM), and 0.6966 (kNN), suggesting that the class-level topological summaries carry substantial discriminative signal.

## Thesis-Ready Summary

On the Ecoli dataset (336 samples, 7 features, 8 classes, real), persistent homology features were extracted in an 7-dimensional ambient space (H0 and H1, threshold 2.0). Combining these topological features with original features improved the best classifier accuracy from 0.8779 to 0.8543 (-0.0237). This indicates that standard features already capture the relevant structure in this dataset.
