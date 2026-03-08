"""Shared configuration constants for the TDA Benchmark Study."""

from pathlib import Path

RANDOM_SEED = 42
MAX_SAMPLES = 5000
PCA_COMPONENTS_FOR_TDA = 8
CV_FOLDS = 5
RIPSER_MAXDIM = 1
RIPSER_THRESH = 2.0
FIGURE_DPI = 300

BASE_DIR = Path(__file__).resolve().parent
SUPERVISED_DIR = BASE_DIR / "supervised"
UNSUPERVISED_DIR = BASE_DIR / "unsupervised"
RESULTS_DIR = BASE_DIR / "results"
