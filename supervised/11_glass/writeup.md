# Glass

## Dataset Description
- **Source**: sklearn / fetch_openml
- **Type**: Real-world
- **Samples**: 214
- **Features**: 9
- **Classes**: 6

## TDA Configuration
- **Ambient dimension for persistent homology**: 8 (after PCA from 9 dimensions)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Classifier | Baseline Acc | TDA-Only Acc | Combined Acc | Baseline F1 | TDA-Only F1 | Combined F1 |
|------------|-------------|-------------|-------------|------------|------------|------------|
| RandomForest | 0.7619 | 0.6219 | 0.7571 | 0.7328 | 0.4716 | 0.7366 |
| SVM_RBF | 0.6827 | 0.5656 | 0.6547 | 0.5667 | 0.4245 | 0.5702 |
| kNN | 0.6405 | 0.5981 | 0.6310 | 0.5829 | 0.4807 | 0.5595 |

## Analysis

The TDA features did not meaningfully help classification on the Glass dataset. The best baseline classifier was RandomForest with accuracy 0.7619, while the best combined (original + TDA) classifier was RandomForest with accuracy 0.7571, representing an improvement of -0.0048.

TDA features were computed after reducing the 9-dimensional feature space to 8 dimensions via PCA (or using the original dimensions if already low). Persistent homology was computed in dimensions H0 and H1 with a Ripser threshold of 2.0. The 12-dimensional topological feature vector captured properties like persistence counts, mean/max lifespans, and persistence entropy for each homology dimension.

When used alone (TDA-only), the topological features achieved accuracies of 0.6219 (RF), 0.5656 (SVM), and 0.5981 (kNN), suggesting that the class-level topological summaries alone are insufficient for high accuracy but contribute complementary information.

## Thesis-Ready Summary

On the Glass dataset (214 samples, 9 features, 6 classes, real), persistent homology features were extracted in an 8-dimensional ambient space (H0 and H1, threshold 2.0). Combining these topological features with original features improved the best classifier accuracy from 0.7619 to 0.7571 (-0.0048). This indicates that standard features already capture the relevant structure in this dataset.
