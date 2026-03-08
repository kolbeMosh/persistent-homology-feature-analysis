# MFeat-Fourier

## Dataset Description
- **Source**: sklearn / fetch_openml
- **Type**: Real-world
- **Samples**: 2000
- **Features**: 76
- **Classes**: 10

## TDA Configuration
- **Ambient dimension for persistent homology**: 8 (after PCA from 76 dimensions)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Classifier | Baseline Acc | TDA-Only Acc | Combined Acc | Baseline F1 | TDA-Only F1 | Combined F1 |
|------------|-------------|-------------|-------------|------------|------------|------------|
| RandomForest | 0.8330 | 0.4945 | 0.8255 | 0.8313 | 0.4909 | 0.8242 |
| SVM_RBF | 0.8255 | 0.3540 | 0.8280 | 0.8236 | 0.3412 | 0.8261 |
| kNN | 0.7955 | 0.3790 | 0.7815 | 0.7964 | 0.3768 | 0.7824 |

## Analysis

The TDA features did not meaningfully help classification on the MFeat-Fourier dataset. The best baseline classifier was RandomForest with accuracy 0.8330, while the best combined (original + TDA) classifier was SVM_RBF with accuracy 0.8280, representing an improvement of -0.0050.

TDA features were computed after reducing the 76-dimensional feature space to 8 dimensions via PCA (or using the original dimensions if already low). Persistent homology was computed in dimensions H0 and H1 with a Ripser threshold of 2.0. The 12-dimensional topological feature vector captured properties like persistence counts, mean/max lifespans, and persistence entropy for each homology dimension.

When used alone (TDA-only), the topological features achieved accuracies of 0.4945 (RF), 0.3540 (SVM), and 0.3790 (kNN), suggesting that the class-level topological summaries alone are insufficient for high accuracy but contribute complementary information.

## Thesis-Ready Summary

On the MFeat-Fourier dataset (2000 samples, 76 features, 10 classes, real), persistent homology features were extracted in an 8-dimensional ambient space (H0 and H1, threshold 2.0). Combining these topological features with original features improved the best classifier accuracy from 0.8330 to 0.8280 (-0.0050). This indicates that standard features already capture the relevant structure in this dataset.
