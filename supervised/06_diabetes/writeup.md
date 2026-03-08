# Diabetes

## Dataset Description
- **Source**: sklearn / fetch_openml
- **Type**: Real-world
- **Samples**: 768
- **Features**: 8
- **Classes**: 2

## TDA Configuration
- **Ambient dimension for persistent homology**: 8 (original 8 dimensions used directly)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Classifier | Baseline Acc | TDA-Only Acc | Combined Acc | Baseline F1 | TDA-Only F1 | Combined F1 |
|------------|-------------|-------------|-------------|------------|------------|------------|
| RandomForest | 0.7669 | 0.7149 | 0.7721 | 0.7353 | 0.6682 | 0.7393 |
| SVM_RBF | 0.7617 | 0.7058 | 0.7486 | 0.7240 | 0.6394 | 0.7084 |
| kNN | 0.7278 | 0.7019 | 0.7214 | 0.6914 | 0.6520 | 0.6867 |

## Analysis

The TDA features did not meaningfully help classification on the Diabetes dataset. The best baseline classifier was RandomForest with accuracy 0.7669, while the best combined (original + TDA) classifier was RandomForest with accuracy 0.7721, representing an improvement of +0.0052.

TDA features were computed after reducing the 8-dimensional feature space to 8 dimensions via PCA (or using the original dimensions if already low). Persistent homology was computed in dimensions H0 and H1 with a Ripser threshold of 2.0. The 12-dimensional topological feature vector captured properties like persistence counts, mean/max lifespans, and persistence entropy for each homology dimension.

When used alone (TDA-only), the topological features achieved accuracies of 0.7149 (RF), 0.7058 (SVM), and 0.7019 (kNN), suggesting that the class-level topological summaries carry substantial discriminative signal.

## Thesis-Ready Summary

On the Diabetes dataset (768 samples, 8 features, 2 classes, real), persistent homology features were extracted in an 8-dimensional ambient space (H0 and H1, threshold 2.0). Combining these topological features with original features improved the best classifier accuracy from 0.7669 to 0.7721 (+0.0052). This indicates that standard features already capture the relevant structure in this dataset.
