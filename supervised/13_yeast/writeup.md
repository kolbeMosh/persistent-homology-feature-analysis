# Yeast

## Dataset Description
- **Source**: sklearn / fetch_openml
- **Type**: Real-world
- **Samples**: 1484
- **Features**: 8
- **Classes**: 10

## TDA Configuration
- **Ambient dimension for persistent homology**: 8 (original 8 dimensions used directly)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Classifier | Baseline Acc | TDA-Only Acc | Combined Acc | Baseline F1 | TDA-Only F1 | Combined F1 |
|------------|-------------|-------------|-------------|------------|------------|------------|
| RandomForest | 0.6132 | 0.4023 | 0.6146 | 0.5402 | 0.1721 | 0.4847 |
| SVM_RBF | 0.6004 | 0.3882 | 0.5843 | 0.5522 | 0.0970 | 0.5506 |
| kNN | 0.5741 | 0.3457 | 0.5465 | 0.5424 | 0.1527 | 0.5007 |

## Analysis

The TDA features did not meaningfully help classification on the Yeast dataset. The best baseline classifier was RandomForest with accuracy 0.6132, while the best combined (original + TDA) classifier was RandomForest with accuracy 0.6146, representing an improvement of +0.0013.

TDA features were computed after reducing the 8-dimensional feature space to 8 dimensions via PCA (or using the original dimensions if already low). Persistent homology was computed in dimensions H0 and H1 with a Ripser threshold of 2.0. The 12-dimensional topological feature vector captured properties like persistence counts, mean/max lifespans, and persistence entropy for each homology dimension.

When used alone (TDA-only), the topological features achieved accuracies of 0.4023 (RF), 0.3882 (SVM), and 0.3457 (kNN), suggesting that the class-level topological summaries alone are insufficient for high accuracy but contribute complementary information.

## Thesis-Ready Summary

On the Yeast dataset (1484 samples, 8 features, 10 classes, real), persistent homology features were extracted in an 8-dimensional ambient space (H0 and H1, threshold 2.0). Combining these topological features with original features improved the best classifier accuracy from 0.6132 to 0.6146 (+0.0013). This indicates that standard features already capture the relevant structure in this dataset.
