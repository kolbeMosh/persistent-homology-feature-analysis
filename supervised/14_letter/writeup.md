# Letter Recognition

## Dataset Description
- **Source**: sklearn / fetch_openml
- **Type**: Real-world
- **Samples**: 5000
- **Features**: 16
- **Classes**: 26

## TDA Configuration
- **Ambient dimension for persistent homology**: 8 (after PCA from 16 dimensions)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Classifier | Baseline Acc | TDA-Only Acc | Combined Acc | Baseline F1 | TDA-Only F1 | Combined F1 |
|------------|-------------|-------------|-------------|------------|------------|------------|
| RandomForest | 0.9160 | 0.6922 | 0.8910 | 0.9157 | 0.6913 | 0.8905 |
| SVM_RBF | 0.8864 | 0.3454 | 0.8436 | 0.8866 | 0.3461 | 0.8431 |
| kNN | 0.8608 | 0.5436 | 0.7534 | 0.8609 | 0.5408 | 0.7526 |

## Analysis

The TDA features did not meaningfully help classification on the Letter Recognition dataset. The best baseline classifier was RandomForest with accuracy 0.9160, while the best combined (original + TDA) classifier was RandomForest with accuracy 0.8910, representing an improvement of -0.0250.

TDA features were computed after reducing the 16-dimensional feature space to 8 dimensions via PCA (or using the original dimensions if already low). Persistent homology was computed in dimensions H0 and H1 with a Ripser threshold of 2.0. The 12-dimensional topological feature vector captured properties like persistence counts, mean/max lifespans, and persistence entropy for each homology dimension.

When used alone (TDA-only), the topological features achieved accuracies of 0.6922 (RF), 0.3454 (SVM), and 0.5436 (kNN), suggesting that the class-level topological summaries alone are insufficient for high accuracy but contribute complementary information.

## Thesis-Ready Summary

On the Letter Recognition dataset (5000 samples, 16 features, 26 classes, real), persistent homology features were extracted in an 8-dimensional ambient space (H0 and H1, threshold 2.0). Combining these topological features with original features improved the best classifier accuracy from 0.9160 to 0.8910 (-0.0250). This indicates that standard features already capture the relevant structure in this dataset.
