# Steel Plates Fault

## Dataset Description
- **Source**: sklearn / fetch_openml
- **Type**: Real-world
- **Samples**: 1941
- **Features**: 33
- **Classes**: 2

## TDA Configuration
- **Ambient dimension for persistent homology**: 8 (after PCA from 33 dimensions)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Classifier | Baseline Acc | TDA-Only Acc | Combined Acc | Baseline F1 | TDA-Only F1 | Combined F1 |
|------------|-------------|-------------|-------------|------------|------------|------------|
| RandomForest | 0.9933 | 0.7450 | 0.9887 | 0.9926 | 0.7014 | 0.9874 |
| SVM_RBF | 0.9974 | 0.6862 | 0.9974 | 0.9972 | 0.5451 | 0.9972 |
| kNN | 0.9856 | 0.6873 | 0.9629 | 0.9841 | 0.6448 | 0.9592 |

## Analysis

The TDA features did not meaningfully help classification on the Steel Plates Fault dataset. The best baseline classifier was SVM_RBF with accuracy 0.9974, while the best combined (original + TDA) classifier was SVM_RBF with accuracy 0.9974, representing an improvement of +0.0000.

TDA features were computed after reducing the 33-dimensional feature space to 8 dimensions via PCA (or using the original dimensions if already low). Persistent homology was computed in dimensions H0 and H1 with a Ripser threshold of 2.0. The 12-dimensional topological feature vector captured properties like persistence counts, mean/max lifespans, and persistence entropy for each homology dimension.

When used alone (TDA-only), the topological features achieved accuracies of 0.7450 (RF), 0.6862 (SVM), and 0.6873 (kNN), suggesting that the class-level topological summaries carry substantial discriminative signal.

## Thesis-Ready Summary

On the Steel Plates Fault dataset (1941 samples, 33 features, 2 classes, real), persistent homology features were extracted in an 8-dimensional ambient space (H0 and H1, threshold 2.0). Combining these topological features with original features improved the best classifier accuracy from 0.9974 to 0.9974 (+0.0000). This indicates that standard features already capture the relevant structure in this dataset.
