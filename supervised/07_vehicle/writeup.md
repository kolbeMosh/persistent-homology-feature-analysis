# Vehicle

## Dataset Description
- **Source**: sklearn / fetch_openml
- **Type**: Real-world
- **Samples**: 846
- **Features**: 18
- **Classes**: 4

## TDA Configuration
- **Ambient dimension for persistent homology**: 8 (after PCA from 18 dimensions)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Classifier | Baseline Acc | TDA-Only Acc | Combined Acc | Baseline F1 | TDA-Only F1 | Combined F1 |
|------------|-------------|-------------|-------------|------------|------------|------------|
| RandomForest | 0.7352 | 0.4787 | 0.7458 | 0.7295 | 0.4811 | 0.7398 |
| SVM_RBF | 0.7447 | 0.4668 | 0.7329 | 0.7391 | 0.4722 | 0.7239 |
| kNN | 0.7175 | 0.4255 | 0.6620 | 0.7135 | 0.4248 | 0.6571 |

## Analysis

The TDA features did not meaningfully help classification on the Vehicle dataset. The best baseline classifier was SVM_RBF with accuracy 0.7447, while the best combined (original + TDA) classifier was RandomForest with accuracy 0.7458, representing an improvement of +0.0011.

TDA features were computed after reducing the 18-dimensional feature space to 8 dimensions via PCA (or using the original dimensions if already low). Persistent homology was computed in dimensions H0 and H1 with a Ripser threshold of 2.0. The 12-dimensional topological feature vector captured properties like persistence counts, mean/max lifespans, and persistence entropy for each homology dimension.

When used alone (TDA-only), the topological features achieved accuracies of 0.4787 (RF), 0.4668 (SVM), and 0.4255 (kNN), suggesting that the class-level topological summaries alone are insufficient for high accuracy but contribute complementary information.

## Thesis-Ready Summary

On the Vehicle dataset (846 samples, 18 features, 4 classes, real), persistent homology features were extracted in an 8-dimensional ambient space (H0 and H1, threshold 2.0). Combining these topological features with original features improved the best classifier accuracy from 0.7447 to 0.7458 (+0.0011). This indicates that standard features already capture the relevant structure in this dataset.
