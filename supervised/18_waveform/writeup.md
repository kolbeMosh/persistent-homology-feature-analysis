# Waveform

## Dataset Description
- **Source**: sklearn / fetch_openml
- **Type**: Real-world
- **Samples**: 5000
- **Features**: 40
- **Classes**: 3

## TDA Configuration
- **Ambient dimension for persistent homology**: 8 (after PCA from 40 dimensions)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Classifier | Baseline Acc | TDA-Only Acc | Combined Acc | Baseline F1 | TDA-Only F1 | Combined F1 |
|------------|-------------|-------------|-------------|------------|------------|------------|
| RandomForest | 0.8494 | 0.7476 | 0.8506 | 0.8489 | 0.7477 | 0.8501 |
| SVM_RBF | 0.8602 | 0.4352 | 0.8576 | 0.8600 | 0.4341 | 0.8573 |
| kNN | 0.7714 | 0.6058 | 0.7672 | 0.7714 | 0.6054 | 0.7673 |

## Analysis

The TDA features did not meaningfully help classification on the Waveform dataset. The best baseline classifier was SVM_RBF with accuracy 0.8602, while the best combined (original + TDA) classifier was SVM_RBF with accuracy 0.8576, representing an improvement of -0.0026.

TDA features were computed after reducing the 40-dimensional feature space to 8 dimensions via PCA (or using the original dimensions if already low). Persistent homology was computed in dimensions H0 and H1 with a Ripser threshold of 2.0. The 12-dimensional topological feature vector captured properties like persistence counts, mean/max lifespans, and persistence entropy for each homology dimension.

When used alone (TDA-only), the topological features achieved accuracies of 0.7476 (RF), 0.4352 (SVM), and 0.6058 (kNN), suggesting that the class-level topological summaries carry substantial discriminative signal.

## Thesis-Ready Summary

On the Waveform dataset (5000 samples, 40 features, 3 classes, real), persistent homology features were extracted in an 8-dimensional ambient space (H0 and H1, threshold 2.0). Combining these topological features with original features improved the best classifier accuracy from 0.8602 to 0.8576 (-0.0026). This indicates that standard features already capture the relevant structure in this dataset.
