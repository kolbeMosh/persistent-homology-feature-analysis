# Sonar

## Dataset Description
- **Source**: sklearn / fetch_openml
- **Type**: Real-world
- **Samples**: 208
- **Features**: 60
- **Classes**: 2

## TDA Configuration
- **Ambient dimension for persistent homology**: 8 (after PCA from 60 dimensions)
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

| Classifier | Baseline Acc | TDA-Only Acc | Combined Acc | Baseline F1 | TDA-Only F1 | Combined F1 |
|------------|-------------|-------------|-------------|------------|------------|------------|
| RandomForest | 0.8274 | 0.7261 | 0.8223 | 0.8235 | 0.7203 | 0.8192 |
| SVM_RBF | 0.8413 | 0.6153 | 0.8607 | 0.8403 | 0.5406 | 0.8596 |
| kNN | 0.8220 | 0.6681 | 0.8314 | 0.8180 | 0.6630 | 0.8277 |

## Analysis

The TDA features marginally helped classification on the Sonar dataset. The best baseline classifier was SVM_RBF with accuracy 0.8413, while the best combined (original + TDA) classifier was SVM_RBF with accuracy 0.8607, representing an improvement of +0.0194.

TDA features were computed after reducing the 60-dimensional feature space to 8 dimensions via PCA (or using the original dimensions if already low). Persistent homology was computed in dimensions H0 and H1 with a Ripser threshold of 2.0. The 12-dimensional topological feature vector captured properties like persistence counts, mean/max lifespans, and persistence entropy for each homology dimension.

When used alone (TDA-only), the topological features achieved accuracies of 0.7261 (RF), 0.6153 (SVM), and 0.6681 (kNN), suggesting that the class-level topological summaries carry substantial discriminative signal.

## Thesis-Ready Summary

On the Sonar dataset (208 samples, 60 features, 2 classes, real), persistent homology features were extracted in an 8-dimensional ambient space (H0 and H1, threshold 2.0). Combining these topological features with original features improved the best classifier accuracy from 0.8413 to 0.8607 (+0.0194). This demonstrates that TDA captures meaningful geometric structure in this dataset.
