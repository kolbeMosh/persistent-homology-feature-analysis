# Iris

## Dataset Description
- **Source**: sklearn / fetch_openml
- **Type**: Real-world
- **Samples**: 150
- **Features**: 4
- **Classes**: 3

## TDA Configuration
- **Ambient dimension for persistent homology**: 4 (original 4 dimensions used directly)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Classifier | Baseline Acc | TDA-Only Acc | Combined Acc | Baseline F1 | TDA-Only F1 | Combined F1 |
|------------|-------------|-------------|-------------|------------|------------|------------|
| RandomForest | 0.9467 | 0.8600 | 0.9333 | 0.9464 | 0.8607 | 0.9332 |
| SVM_RBF | 0.9600 | 0.8600 | 0.8933 | 0.9599 | 0.8580 | 0.8927 |
| kNN | 0.9733 | 0.8267 | 0.9000 | 0.9733 | 0.8237 | 0.8999 |

## Analysis

The TDA features did not meaningfully help classification on the Iris dataset. The best baseline classifier was kNN with accuracy 0.9733, while the best combined (original + TDA) classifier was RandomForest with accuracy 0.9333, representing an improvement of -0.0400.

TDA features were computed after reducing the 4-dimensional feature space to 4 dimensions via PCA (or using the original dimensions if already low). Persistent homology was computed in dimensions H0 and H1 with a Ripser threshold of 2.0. The 12-dimensional topological feature vector captured properties like persistence counts, mean/max lifespans, and persistence entropy for each homology dimension.

When used alone (TDA-only), the topological features achieved accuracies of 0.8600 (RF), 0.8600 (SVM), and 0.8267 (kNN), suggesting that the class-level topological summaries carry substantial discriminative signal.

## Thesis-Ready Summary

On the Iris dataset (150 samples, 4 features, 3 classes, real), persistent homology features were extracted in an 4-dimensional ambient space (H0 and H1, threshold 2.0). Combining these topological features with original features improved the best classifier accuracy from 0.9733 to 0.9333 (-0.0400). This indicates that standard features already capture the relevant structure in this dataset.
