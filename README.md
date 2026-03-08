# TDA Benchmark Study

A comprehensive benchmark evaluating whether Persistent Homology / Topological Data Analysis (TDA) improves machine learning performance across 40 datasets (20 supervised, 20 unsupervised).

## Key Findings

Across 40 datasets, TDA-enhanced models outperformed baselines on only 10 (25%), with improvements that were typically small in magnitude. Wilcoxon signed-rank tests confirmed that baseline models significantly outperformed TDA-enhanced models in both supervised (p = 0.011, mean accuracy change: -0.72%) and unsupervised (p = 0.006, mean ARI change: -0.35) settings. TDA's benefit was concentrated on datasets with explicit topological structure -- primarily synthetic datasets with non-convex clusters or nested manifolds -- and did not generalize to the majority of real-world datasets tested. The full analysis is available in [results/overall_writeup.md](results/overall_writeup.md).

## How to Reproduce

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run all 20 supervised experiments
python supervised/run_all.py

# 3. Run all 20 unsupervised experiments
python unsupervised/run_all.py
```

Results will be written to each dataset's directory and aggregated into `results/supervised_summary.csv`, `results/unsupervised_summary.csv`, and `results/comparison_plots/`.

## Datasets

### Supervised (20 datasets -- all real-world)

| #   | Dataset            | Source     | Samples | Features | Classes |
| --- | ------------------ | ---------- | ------- | -------- | ------- |
| 1   | Iris               | sklearn    | 150     | 4        | 3       |
| 2   | Wine               | sklearn    | 178     | 13       | 3       |
| 3   | Breast Cancer      | sklearn    | 569     | 30       | 2       |
| 4   | Digits             | sklearn    | 1,797   | 64       | 10      |
| 5   | Covertype          | OpenML     | 5,000   | 54       | 7       |
| 6   | Diabetes           | OpenML     | 768     | 8        | 2       |
| 7   | Vehicle            | OpenML     | 846     | 18       | 4       |
| 8   | Segment            | OpenML     | 2,310   | 19       | 7       |
| 9   | Ionosphere         | OpenML     | 351     | 34       | 2       |
| 10  | Sonar              | OpenML     | 208     | 60       | 2       |
| 11  | Glass              | OpenML     | 214     | 9        | 6       |
| 12  | Ecoli              | OpenML     | 336     | 7        | 8       |
| 13  | Yeast              | OpenML     | 1,484   | 8        | 10      |
| 14  | Letter Recognition | OpenML     | 5,000   | 16       | 26      |
| 15  | Pendigits          | OpenML     | 5,000   | 16       | 10      |
| 16  | Optdigits          | OpenML     | 5,000   | 64       | 10      |
| 17  | Steel Plates Fault | OpenML     | 1,941   | 33       | 2       |
| 18  | Waveform           | OpenML     | 5,000   | 40       | 3       |
| 19  | MFeat-Fourier      | OpenML     | 2,000   | 76       | 10      |
| 20  | HAR                | UCI/OpenML | 5,000   | 561      | 6       |

### Unsupervised (20 datasets -- 15 synthetic, 5 real-world)

| #   | Dataset                 | Source Type | Samples | Features | Clusters |
| --- | ----------------------- | ----------- | ------- | -------- | -------- |
| 1   | Make Circles            | Synthetic   | 1,000   | 2        | 2        |
| 2   | Make Moons              | Synthetic   | 1,000   | 2        | 2        |
| 3   | Make Blobs (3 centers)  | Synthetic   | 1,000   | 2        | 3        |
| 4   | Make Blobs (10 centers) | Synthetic   | 1,000   | 2        | 10       |
| 5   | Swiss Roll              | Synthetic   | 1,500   | 3        | 3        |
| 6   | S-Curve                 | Synthetic   | 1,500   | 3        | 3        |
| 7   | Anisotropic Blobs       | Synthetic   | 1,000   | 2        | 3        |
| 8   | Varied Variance Blobs   | Synthetic   | 1,000   | 2        | 3        |
| 9   | Noisy Circles           | Synthetic   | 1,000   | 2        | 2        |
| 10  | Noisy Moons             | Synthetic   | 1,000   | 2        | 2        |
| 11  | Interlocking Rings      | Synthetic   | 1,000   | 3        | 2        |
| 12  | Torus                   | Synthetic   | 1,000   | 3        | 4        |
| 13  | Clusters on Sphere      | Synthetic   | 1,000   | 3        | 5        |
| 14  | Figure Eight            | Synthetic   | 1,000   | 2        | 2        |
| 15  | Nested Spheres          | Synthetic   | 1,000   | 3        | 2        |
| 16  | Iris                    | Real        | 150     | 4        | 3        |
| 17  | Wine                    | Real        | 178     | 13       | 3        |
| 18  | Digits                  | Real        | 1,000   | 64       | 10       |
| 19  | Breast Cancer           | Real        | 569     | 30       | 2        |
| 20  | Pendigits               | Real        | 1,000   | 16       | 10       |

## Directory Structure

```
TDA_Benchmark_Study/
├── config.py                 # Shared constants and paths
├── utils/                    # Shared utility modules
│   ├── tda_features.py       # TDA feature extraction (ripser, persistence)
│   ├── baseline.py           # ML pipeline runners (supervised & unsupervised)
│   ├── evaluation.py         # Result comparison and reporting
│   └── plotting.py           # Visualization functions
├── supervised/               # 20 supervised dataset experiments
│   ├── run_all.py
│   └── 01_iris/ ... 20_har/
├── unsupervised/             # 20 unsupervised dataset experiments
│   ├── run_all.py
│   └── 01_make_circles/ ... 20_pendigits_unsupervised/
└── results/                  # Aggregated results
    ├── supervised_summary.csv
    ├── unsupervised_summary.csv
    ├── overall_writeup.md
    └── comparison_plots/
```

Each experiment directory contains:

- `experiment.py` -- runs the full pipeline and saves results
- `writeup.md` -- analysis and discussion
- `figures/` -- generated plots

## Dataset Sourcing

Datasets come from two categories, which are clearly distinguished throughout:

- **Real-world datasets**: Loaded via sklearn `load_*`, `fetch_openml`, or the [UCI Machine Learning Repository](https://archive.ics.uci.edu/) (e.g., Iris, Wine, HAR).
- **Synthetic datasets**: Generated via sklearn `make_*` or manual numpy construction (e.g., make_circles, torus). These are clearly labeled as **synthetically generated** in all results and writeups.
