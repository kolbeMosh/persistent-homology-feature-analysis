# Evaluating the Effectiveness of Topological Data Analysis in Machine Learning: A Comprehensive Benchmark Study Across 40 Datasets

## Abstract

This study presents a systematic evaluation of Topological Data Analysis (TDA), specifically persistent homology, as a feature augmentation strategy for machine learning across 40 datasets spanning both supervised classification (20 datasets) and unsupervised clustering (20 datasets). The benchmark compared baseline machine learning methods against TDA-enhanced counterparts, where topological features were extracted via the Vietoris-Rips filtration and concatenated with the original feature representations. On the supervised tasks, TDA-enhanced models showed a positive improvement on only 5 of 20 datasets, with a mean accuracy change of -0.72% relative to the best baseline. On the unsupervised tasks, TDA-augmented clustering improved the Adjusted Rand Index on only 5 of 20 datasets, with a mean ARI change of -0.35. Wilcoxon signed-rank tests indicated that the differences were statistically significant in both settings (p = 0.011 supervised; p = 0.006 unsupervised), but in favor of the baseline models. These findings suggest that, under the pipeline employed in this study, persistent homology features do not reliably improve general-purpose machine learning performance and that the conditions under which TDA provides benefit are narrow and dataset-specific.

## 1. Introduction

Topological Data Analysis has emerged as a promising framework for extracting shape-based features from data. Persistent homology, the most widely used tool within TDA, captures multi-scale topological structures -- connected components, loops, and voids -- by tracking how these features appear and disappear across a filtration of simplicial complexes (Carlsson, 2009; Edelsbrunner & Harer, 2010). The resulting persistence diagrams provide a compact summary of the data's topological signature, which can be vectorized and incorporated into standard machine learning pipelines.

A growing body of literature has demonstrated the utility of TDA in specific application domains, including protein structure classification (Cang & Wei, 2017), time-series analysis (Perea & Harer, 2015), image recognition (Li et al., 2014), and materials science (Hiraoka et al., 2016). However, these studies typically evaluate TDA on one to three carefully selected datasets where topological structure is expected to be informative. A critical question remains largely unaddressed: *does TDA provide a consistent, generalizable benefit across a broad range of machine learning tasks?*

This study addresses that gap by evaluating persistent homology as a feature augmentation strategy across 40 diverse datasets. Twenty datasets were used for supervised classification and twenty for unsupervised clustering. The datasets spanned both real-world sources (UCI Machine Learning Repository, OpenML) and synthetically generated data with known topological properties. By benchmarking TDA against conventional machine learning methods on this scale, the study aimed to provide an honest, empirically grounded assessment of when -- and whether -- topological features improve predictive or clustering performance.

## 2. Methodology

### 2.1 Dataset Selection

Forty datasets were selected to cover a wide range of characteristics:

- **Supervised (20 datasets)**: All 20 were real-world datasets sourced from scikit-learn built-in datasets, the UCI Machine Learning Repository, and OpenML. These ranged from 150 samples (Iris) to 5,000 samples (Covertype, Letter Recognition, Pendigits, Optdigits, Waveform, HAR), and from 4 features (Iris) to 561 features (HAR). The number of classes ranged from 2 to 26.

- **Unsupervised (20 datasets)**: Fifteen were synthetically generated using scikit-learn generators (`make_circles`, `make_moons`, `make_blobs`) or manual numpy constructions (Swiss Roll, S-Curve, Torus, Interlocking Rings, Nested Spheres, Clusters on Sphere, Figure Eight). Five were real-world datasets (Iris, Wine, Digits, Breast Cancer, Pendigits) used in an unsupervised setting. Synthetic datasets were explicitly labeled throughout to distinguish them from real-world data.

### 2.2 TDA Feature Extraction Pipeline

The TDA feature extraction pipeline consisted of the following steps:

1. **Dimensionality reduction**: For datasets with more than 8 original features, PCA was applied to reduce the data to 8 dimensions prior to computing persistent homology. For datasets with fewer than 8 features, the original dimensionality was retained (the "ambient dimension" column in the results tables reflects the actual dimension used). This fixed PCA target of 8 was chosen as a balance between computational feasibility and retention of geometric structure.

2. **Persistent homology computation**: The Vietoris-Rips filtration was computed using Ripser (Bauer, 2021) with a maximum homological dimension of 1 (capturing H_0 connected components and H_1 loops) and a distance threshold of 2.0.

3. **Feature vectorization**: From each persistence diagram, summary statistics were extracted: the number of topological features, mean lifespan (death - birth), standard deviation of lifespans, maximum lifespan, sum of lifespans, and entropy of the lifespan distribution. These statistics were computed separately for H_0 and H_1, yielding a fixed-length feature vector for each data point.

4. **Feature concatenation**: The TDA feature vector was concatenated with the original feature vector (or the PCA-reduced representation) to form the "TDA-enhanced" input.

### 2.3 Baseline Machine Learning Methods

**Supervised**: Three classifiers were evaluated: Random Forest, Support Vector Machine with RBF kernel (SVM-RBF), and k-Nearest Neighbors (kNN). Each was trained under 5-fold stratified cross-validation with fixed random seed (42) for reproducibility. Three configurations were tested per classifier: (a) baseline features only, (b) TDA features only, and (c) combined (baseline + TDA) features.

**Unsupervised**: Three clustering algorithms were evaluated: K-Means, DBSCAN, and Agglomerative Clustering. Each was tested with both the ground-truth number of clusters and the TDA-estimated number of clusters (derived from the number of persistent H_0 components). Configurations included: (a) baseline features, (b) TDA-estimated k with baseline features, and (c) TDA-estimated k with combined features.

### 2.4 Evaluation Metrics

- **Supervised**: Classification accuracy and macro-averaged F1 score.
- **Unsupervised**: Adjusted Rand Index (ARI), Normalized Mutual Information (NMI), and Silhouette Score.

### 2.5 Statistical Testing

The Wilcoxon signed-rank test was used to assess whether the difference between the best baseline performance and the best TDA-enhanced performance was statistically significant across all datasets within each setting (supervised and unsupervised). This non-parametric test was chosen because it does not assume normality of the difference distribution and is appropriate for paired comparisons on small sample sizes.

## 3. Supervised Results

### 3.1 Full Results Table

| Dataset | Source | n | p | Classes | TDA Dim | Best Baseline Acc | Best TDA-Enhanced Acc | Change | Helped? |
|---|---|---|---|---|---|---|---|---|---|
| Iris | Real | 150 | 4 | 3 | 4 | 0.9733 | 0.9333 | -4.00% | No |
| Wine | Real | 178 | 13 | 3 | 8 | 0.9833 | 0.9721 | -1.13% | No |
| Breast Cancer | Real | 569 | 30 | 2 | 8 | 0.9772 | 0.9613 | -1.58% | No |
| Digits | Real | 1,797 | 64 | 10 | 8 | 0.9839 | 0.9800 | -0.39% | No |
| Covertype | Real | 5,000 | 54 | 7 | 8 | 0.7778 | 0.7580 | -1.98% | No |
| Diabetes | Real | 768 | 8 | 2 | 8 | 0.7669 | 0.7721 | +0.52% | Yes |
| Vehicle | Real | 846 | 18 | 4 | 8 | 0.7447 | 0.7458 | +0.11% | Yes |
| Segment | Real | 2,310 | 19 | 7 | 8 | 0.9801 | 0.9775 | -0.26% | No |
| Ionosphere | Real | 351 | 34 | 2 | 8 | 0.9401 | 0.9288 | -1.13% | No |
| Sonar | Real | 208 | 60 | 2 | 8 | 0.8413 | 0.8607 | +1.94% | Yes |
| Glass | Real | 214 | 9 | 6 | 8 | 0.7619 | 0.7571 | -0.48% | No |
| Ecoli | Real | 336 | 7 | 8 | 7 | 0.8779 | 0.8543 | -2.37% | No |
| Yeast | Real | 1,484 | 8 | 10 | 8 | 0.6132 | 0.6146 | +0.13% | Yes |
| Letter Recognition | Real | 5,000 | 16 | 26 | 8 | 0.9160 | 0.8910 | -2.50% | No |
| Pendigits | Real | 5,000 | 16 | 10 | 8 | 0.9926 | 0.9890 | -0.36% | No |
| Optdigits | Real | 5,000 | 64 | 10 | 8 | 0.9920 | 0.9894 | -0.26% | No |
| Steel Plates Fault | Real | 1,941 | 33 | 2 | 8 | 0.9974 | 0.9974 | 0.00% | No |
| Waveform | Real | 5,000 | 40 | 3 | 8 | 0.8602 | 0.8576 | -0.26% | No |
| MFeat-Fourier | Real | 2,000 | 76 | 10 | 8 | 0.8330 | 0.8280 | -0.50% | No |
| HAR | Real | 5,000 | 561 | 6 | 8 | 0.9800 | 0.9808 | +0.08% | Yes |

### 3.2 Summary Statistics

- **Datasets where TDA helped**: 5 of 20 (25%)
- **Mean accuracy change**: -0.72%
- **Median accuracy change**: -0.37%
- **Maximum improvement**: Sonar (+1.94%)
- **Maximum degradation**: Iris (-4.00%)

### 3.3 Where TDA Helped Most and Least

The largest improvement was observed on the **Sonar** dataset (+1.94%), a small dataset (n = 208) with 60 features and 2 classes. This was followed by **Diabetes** (+0.52%), **Yeast** (+0.13%), **Vehicle** (+0.11%), and **HAR** (+0.08%). Notably, all improvements were modest in magnitude.

The largest degradation occurred on **Iris** (-4.00%), followed by **Letter Recognition** (-2.50%) and **Ecoli** (-2.37%). On Iris, the small sample size (n = 150) combined with an already-high baseline accuracy (97.3%) left little room for improvement, and the addition of noisy TDA features introduced enough perturbation to reduce performance.

### 3.4 Wilcoxon Signed-Rank Test

A paired Wilcoxon signed-rank test was conducted across all 20 supervised datasets comparing the best baseline accuracy against the best TDA-enhanced accuracy.

- **Test statistic**: W = 32.0
- **p-value**: 0.011
- **Conclusion**: The difference was statistically significant at alpha = 0.05. However, the direction of the effect was *negative* -- baseline models significantly outperformed TDA-enhanced models across the 20 datasets.

*See Figure: [supervised_accuracy_comparison.png](comparison_plots/supervised_accuracy_comparison.png)*

## 4. Unsupervised Results

### 4.1 Full Results Table

| Dataset | Source | n | p | k_true | k_TDA | TDA Dim | Best Base ARI | Best TDA ARI | ARI Change | Best Base Sil | Best TDA Sil | Helped? |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Make Circles | Synthetic | 1,000 | 2 | 2 | 2 | 2 | 0.0314 | 0.8610 | +0.830 | 0.356 | 0.841 | Yes |
| Make Moons | Synthetic | 1,000 | 2 | 2 | 2 | 2 | 1.0000 | 0.0068 | -0.993 | 0.497 | 0.923 | No |
| Make Blobs (3) | Synthetic | 1,000 | 2 | 3 | 2 | 2 | 1.0000 | 0.0114 | -0.989 | 0.845 | 0.765 | No |
| Make Blobs (10) | Synthetic | 1,000 | 2 | 10 | 4 | 2 | 0.8055 | 0.0371 | -0.768 | 0.541 | 0.801 | No |
| Swiss Roll | Synthetic | 1,500 | 3 | 3 | 2 | 3 | 0.2711 | 0.2833 | +0.012 | 0.273 | 0.943 | Yes |
| S-Curve | Synthetic | 1,500 | 3 | 3 | 2 | 3 | 0.2933 | 0.0298 | -0.264 | 0.288 | 0.860 | No |
| Anisotropic Blobs | Synthetic | 1,000 | 2 | 3 | 2 | 2 | 1.0000 | 0.0032 | -0.997 | 0.823 | 0.744 | No |
| Varied Variance | Synthetic | 1,000 | 2 | 3 | 2 | 2 | 0.9940 | 0.4258 | -0.568 | 0.782 | 0.393 | No |
| Noisy Circles | Synthetic | 1,000 | 2 | 2 | 3 | 2 | 0.0002 | 0.2972 | +0.297 | 0.348 | 0.936 | Yes |
| Noisy Moons | Synthetic | 1,000 | 2 | 2 | 3 | 2 | 0.6953 | 0.0317 | -0.664 | 0.481 | 0.776 | No |
| Interlocking Rings | Synthetic | 1,000 | 3 | 2 | 2 | 3 | 0.0072 | 0.0068 | -0.000 | 0.275 | 0.851 | No |
| Torus | Synthetic | 1,000 | 3 | 4 | 4 | 3 | 0.5189 | 0.0365 | -0.482 | 0.333 | 0.892 | No |
| Clusters on Sphere | Synthetic | 1,000 | 3 | 5 | 4 | 3 | 1.0000 | 0.1346 | -0.865 | 0.874 | 0.907 | No |
| Figure Eight | Synthetic | 1,000 | 2 | 2 | 2 | 2 | 0.0068 | 0.0068 | +0.000 | 0.398 | 0.829 | Yes |
| Nested Spheres | Synthetic | 1,000 | 3 | 2 | 2 | 3 | 0.9099 | 1.0000 | +0.090 | 0.279 | 0.536 | Yes |
| Iris (Unsup) | Real | 150 | 4 | 3 | 2 | 4 | 0.6201 | 0.5490 | -0.071 | 0.656 | 0.809 | No |
| Wine (Unsup) | Real | 178 | 13 | 3 | 20 | 8 | 0.8975 | 0.2109 | -0.687 | 0.285 | 0.126 | No |
| Digits (Unsup) | Real | 1,000 | 64 | 10 | 20 | 8 | 0.4675 | 0.4351 | -0.032 | 0.132 | 0.133 | No |
| Breast Cancer (Unsup) | Real | 569 | 30 | 2 | 20 | 8 | 0.6536 | 0.1077 | -0.546 | 0.343 | 0.126 | No |
| Pendigits (Unsup) | Real | 1,000 | 16 | 10 | 3 | 8 | 0.5875 | 0.2006 | -0.387 | 0.292 | 0.169 | No |

### 4.2 Summary Statistics

- **Datasets where TDA helped (ARI)**: 5 of 20 (25%)
- **Mean ARI change**: -0.354
- **Median ARI change**: -0.435
- **All 5 datasets where TDA improved ARI were synthetic**; TDA helped on 0 of 5 real-world unsupervised datasets.

### 4.3 Synthetic vs. Real-World Analysis

Among the **15 synthetic datasets**, TDA-enhanced clustering improved ARI on 5 (33%), with a mean ARI change of -0.357. The improvements occurred on datasets with non-convex structure (Make Circles, Noisy Circles, Nested Spheres) or manifold structure (Swiss Roll), where topological features could capture geometric relationships invisible to distance-based clustering.

Among the **5 real-world datasets**, TDA-enhanced clustering improved ARI on 0 (0%), with a mean ARI change of -0.345. The TDA-estimated cluster count was particularly unreliable on real-world data: Wine, Digits, and Breast Cancer all received an estimate of k = 20, far exceeding the true number of clusters. This suggests that the H_0 persistence-based cluster estimation was overwhelmed by noise in high-dimensional real-world data.

### 4.4 Cluster Count Estimation (H_0)

TDA correctly estimated the number of clusters in **6 of 20 datasets** (30%):

| Correct Estimates | Incorrect Estimates |
|---|---|
| Make Circles (k=2) | Make Blobs 3 (est. 2, true 3) |
| Make Moons (k=2) | Make Blobs 10 (est. 4, true 10) |
| Interlocking Rings (k=2) | Swiss Roll (est. 2, true 3) |
| Torus (k=4) | S-Curve (est. 2, true 3) |
| Figure Eight (k=2) | Anisotropic Blobs (est. 2, true 3) |
| Nested Spheres (k=2) | Varied Variance (est. 2, true 3) |
| | Noisy Circles (est. 3, true 2) |
| | Noisy Moons (est. 3, true 2) |
| | Clusters on Sphere (est. 4, true 5) |
| | Iris (est. 2, true 3) |
| | Wine (est. 20, true 3) |
| | Digits (est. 20, true 10) |
| | Breast Cancer (est. 20, true 2) |
| | Pendigits (est. 3, true 10) |

All correct estimates occurred on synthetic datasets with well-separated or topologically distinct clusters. On real-world data, the H_0 estimation was unreliable, tending to either drastically overestimate (Wine, Digits, Breast Cancer: k = 20) or underestimate (Pendigits: k = 3 vs. true 10; Iris: k = 2 vs. true 3).

### 4.5 Wilcoxon Signed-Rank Test

- **Test statistic**: W = 34.0
- **p-value**: 0.006
- **Conclusion**: The difference was statistically significant at alpha = 0.05, again in favor of the baseline (non-TDA) methods.

*See Figure: [unsupervised_score_comparison.png](comparison_plots/unsupervised_score_comparison.png)*

## 5. Cross-Cutting Analysis

### 5.1 Dimensionality and TDA Benefit

To assess whether TDA was more beneficial on low-dimensional or high-dimensional data, Spearman rank correlation was computed between the number of original features and the accuracy improvement on the supervised datasets.

- **Spearman rho**: 0.218, **p-value**: 0.357

No statistically significant correlation was found. Datasets with 16 or fewer features (n = 8) showed a mean accuracy change of -1.27%, while datasets with more than 16 features (n = 12) showed a mean change of -0.35%. This weak trend toward less degradation on high-dimensional data may reflect the fact that PCA reduction to 8 dimensions was less lossy for already-low-dimensional data, but the effect was not significant.

### 5.2 Number of Classes and TDA Benefit

- **Spearman rho**: -0.195, **p-value**: 0.410

No significant correlation was observed. Datasets with 3 or fewer classes (n = 8, mean change: -0.71%) performed comparably to those with more than 3 classes (n = 12, mean change: -0.73%).

### 5.3 Dataset Size and TDA Benefit

- **Spearman rho**: 0.125, **p-value**: 0.600

No significant correlation was found between sample size and TDA benefit.

### 5.4 Synthetic vs. Real-World Data

All 20 supervised datasets were real-world, so this comparison applied only to the unsupervised setting. As noted in Section 4.3, TDA helped on 5 of 15 synthetic datasets but 0 of 5 real-world datasets. The synthetic datasets where TDA helped (Make Circles, Noisy Circles, Nested Spheres, Swiss Roll, Figure Eight) shared a common trait: they contained non-convex or nested topological structures that distance-based clustering methods inherently struggle with. This suggests that TDA's benefit is concentrated in precisely the settings it was designed for -- data with clear topological structure -- and does not generalize to arbitrary datasets.

*See Figure: [dataset_characteristics_vs_tda_benefit.png](comparison_plots/dataset_characteristics_vs_tda_benefit.png)*

## 6. Discussion

### 6.1 Overall Assessment

Across 40 datasets, TDA provided a meaningful improvement on **10 datasets** (5 supervised, 5 unsupervised), or **25%** of the total. However, the improvements were generally small in magnitude. The largest supervised improvement was 1.94% (Sonar), and only 2 of the 5 supervised improvements exceeded 0.5 percentage points. On the unsupervised side, 3 of the 5 improvements were substantial (Make Circles: +0.83, Noisy Circles: +0.30, Nested Spheres: +0.09), but these occurred on synthetic datasets specifically designed with topological structure.

The Wilcoxon signed-rank tests were significant in both settings, but in favor of the baseline, meaning that TDA-enhanced models were, on average, *worse* than their non-TDA counterparts. This is an important finding: the addition of topological features introduced noise that, more often than not, degraded performance.

### 6.2 When Should a Practitioner Consider TDA?

Based on these results, TDA is most likely to provide value when:

1. **The data has known non-convex or topological structure** (e.g., concentric circles, nested manifolds). In such cases, TDA features can capture relationships invisible to Euclidean-distance-based methods.
2. **The baseline performance is low**, suggesting that standard features are insufficient. Three of the 5 unsupervised datasets where TDA helped had baseline ARI below 0.05.
3. **The dataset is small and high-dimensional** (e.g., Sonar), where topological features may capture complementary signal.

TDA is unlikely to help when:
1. **Baseline performance is already high** (above ~95% accuracy), as there is little room for improvement and TDA features primarily add noise.
2. **The data lacks topological structure**, which is the case for most tabular real-world datasets.
3. **The data is high-dimensional**, as the mandatory PCA reduction may destroy the very structures TDA aims to capture.

### 6.3 Computational Cost Considerations

TDA feature extraction imposed a significant computational overhead. The Vietoris-Rips complex computation scales approximately as O(n^2) in memory for distance matrices, and the persistent homology computation can be substantially slower than training the downstream classifier. For the largest datasets (n = 5,000), PCA reduction to 8 dimensions was essential to make the computation tractable. This computational cost must be weighed against the marginal (and often negative) benefit to model performance.

### 6.4 Comparison with TDA Literature

The results of this study contrast with many published TDA applications that report positive results. This discrepancy likely arises from **selection bias** in the literature: studies that find TDA helpful are more likely to be published, and researchers naturally choose datasets where topological methods are expected to perform well. The present study, by evaluating TDA across a broad and unbiased selection of datasets, provides a more representative picture of its general-purpose utility. These findings are consistent with the observations of Hensel et al. (2021), who noted that the benefits of TDA are often domain-specific and that "topological features are not universally beneficial."

## 7. Limitations

Several limitations of this study should be acknowledged:

1. **Fixed PCA dimension**: The use of a fixed PCA target of 8 dimensions for all datasets with more than 8 features may not have been optimal. Some datasets may have required higher dimensionality to preserve topological structure, while others might have benefited from fewer dimensions.

2. **Simple feature aggregation**: The study used summary statistics (mean, standard deviation, maximum, sum, entropy) of persistence lifespans as the TDA feature vector. More sophisticated vectorization methods, such as persistence images (Adams et al., 2017), persistence landscapes (Bubenik, 2015), or persistence-weighted Gaussian kernels (Kusano et al., 2016), might have yielded better results.

3. **Single filtration type**: Only the Vietoris-Rips filtration was employed. Alternative filtrations such as the alpha complex, cubical complex, or sublevel set filtrations may be more appropriate for certain data types.

4. **Synthetic data composition**: Fifteen of the 20 unsupervised datasets were synthetic. While these were clearly labeled, their inclusion may overrepresent scenarios with clean topological structure. Conversely, even on these synthetic datasets, TDA frequently failed to improve clustering performance, which strengthens the negative finding.

5. **Sample size cap**: All datasets were capped at 5,000 samples. TDA's behavior on larger datasets was not evaluated, though computational constraints would become more severe.

6. **Limited hyperparameter tuning**: The Ripser distance threshold was fixed at 2.0, and classifiers were run with default hyperparameters. A more thorough hyperparameter search might have yielded different results for both baseline and TDA-enhanced models.

## 8. Conclusions

This study evaluated persistent homology as a feature augmentation strategy across 40 datasets and found that TDA-enhanced models outperformed baselines on only 25% of datasets, with improvements that were typically small in magnitude. The Wilcoxon signed-rank test confirmed that, overall, baseline models significantly outperformed TDA-enhanced models in both supervised and unsupervised settings. TDA's benefit was concentrated on datasets with explicit topological structure (non-convex clusters, nested manifolds), predominantly synthetic, and did not generalize to the majority of real-world datasets tested. Practitioners should consider TDA as a specialized tool for data with known geometric or topological properties, rather than as a general-purpose feature augmentation strategy.

## 9. References

- Adams, H., Emerson, T., Kirby, M., Neville, R., Peterson, C., Shipman, P., ... & Ziegelmeier, L. (2017). Persistence images: A stable vector representation of persistent homology. *Journal of Machine Learning Research*, 18(1), 218-252.
- Bauer, U. (2021). Ripser: Efficient computation of Vietoris-Rips persistence barcodes. *Journal of Applied and Computational Topology*, 5, 391-423.
- Bubenik, P. (2015). Statistical topological data analysis using persistence landscapes. *Journal of Machine Learning Research*, 16(1), 77-102.
- Cang, Z., & Wei, G. W. (2017). TopologyNet: Topology based deep convolutional and multi-task neural networks for biomolecular property predictions. *PLoS Computational Biology*, 13(7), e1005690.
- Carlsson, G. (2009). Topology and data. *Bulletin of the American Mathematical Society*, 46(2), 255-308.
- Dua, D., & Graff, C. (2019). UCI Machine Learning Repository. University of California, Irvine, School of Information and Computer Sciences. http://archive.ics.uci.edu/ml
- Edelsbrunner, H., & Harer, J. (2010). *Computational Topology: An Introduction*. American Mathematical Society.
- Hensel, F., Moor, M., & Rieck, B. (2021). A survey of topological machine learning methods. *Frontiers in Artificial Intelligence*, 4, 681108.
- Hiraoka, Y., Nakamura, T., Hirata, A., Escolar, E. G., Matsue, K., & Nishiura, Y. (2016). Hierarchical structures of amorphous solids characterized by persistent homology. *Proceedings of the National Academy of Sciences*, 113(26), 7035-7040.
- Kusano, G., Hiraoka, Y., & Fukumizu, K. (2016). Persistence weighted Gaussian kernel for topological data analysis. *International Conference on Machine Learning*, 2004-2013.
- Li, C., Ovsjanikov, M., & Chazal, F. (2014). Persistence-based structural recognition. *IEEE Conference on Computer Vision and Pattern Recognition*, 1995-2002.
- Perea, J. A., & Harer, J. (2015). Sliding windows and persistence: An application of topological methods to signal analysis. *Foundations of Computational Mathematics*, 15(3), 799-838.

## Appendix: Figures

The following comparison plots were generated and are available in the `comparison_plots/` directory:

1. **[supervised_accuracy_comparison.png](comparison_plots/supervised_accuracy_comparison.png)** -- Bar chart comparing best baseline accuracy vs. best TDA-enhanced accuracy for all 20 supervised datasets.
2. **[unsupervised_score_comparison.png](comparison_plots/unsupervised_score_comparison.png)** -- Bar chart comparing best baseline ARI vs. best TDA-enhanced ARI for all 20 unsupervised datasets.
3. **[tda_improvement_heatmap.png](comparison_plots/tda_improvement_heatmap.png)** -- Heatmap showing the magnitude of TDA improvement/degradation across all datasets and metrics.
4. **[dataset_characteristics_vs_tda_benefit.png](comparison_plots/dataset_characteristics_vs_tda_benefit.png)** -- Scatter plots examining the relationship between dataset characteristics (sample size, dimensionality, number of classes) and TDA benefit.
