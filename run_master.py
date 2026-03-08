"""Master script: run all experiments, collect results, generate CSVs, plots, and writeups."""

import importlib
import importlib.util
import sys
import json
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
from config import FIGURE_DPI, RESULTS_DIR

SUPERVISED_DIR = PROJECT_ROOT / "supervised"
UNSUPERVISED_DIR = PROJECT_ROOT / "unsupervised"
PLOTS_DIR = RESULTS_DIR / "comparison_plots"


def discover_experiments(base_dir):
    return sorted([d for d in base_dir.iterdir() if d.is_dir() and d.name[0].isdigit()])


def run_single(experiment_dir):
    module_path = experiment_dir / "experiment.py"
    spec = importlib.util.spec_from_file_location(f"exp_{experiment_dir.name}", str(module_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if hasattr(module, "run_experiment"):
        return module.run_experiment()
    elif hasattr(module, "run"):
        return module.run()
    return None


# ── SUPERVISED ──────────────────────────────────────────────────────

def run_all_supervised():
    experiments = discover_experiments(SUPERVISED_DIR)
    all_results = []
    for exp_dir in experiments:
        print(f"\n{'='*70}\n  SUPERVISED: {exp_dir.name}\n{'='*70}")
        try:
            res = run_single(exp_dir)
            if res:
                res["_dir"] = str(exp_dir)
                all_results.append(res)
        except Exception as e:
            print(f"  [ERROR] {exp_dir.name}: {e}")
            traceback.print_exc()
    return all_results


def build_supervised_csv(all_results):
    rows = []
    for r in all_results:
        meta = r["metadata"]
        baseline = r["baseline"]
        tda = r["tda_results"]
        row = {
            "dataset": r["dataset"],
            "source_type": r["source_type"],
            "n_samples": meta["n_samples"],
            "n_features": meta["n_features"],
            "n_classes": meta["n_classes"],
            "tda_ambient_dim": r.get("tda_ambient_dim", ""),
        }
        for clf in ["RandomForest", "SVM_RBF", "kNN"]:
            row[f"{clf}_baseline_acc"] = baseline[clf]["accuracy"]
            row[f"{clf}_baseline_f1"] = baseline[clf]["f1_macro"]
            row[f"{clf}_tda_only_acc"] = tda["tda_only"][clf]["accuracy"]
            row[f"{clf}_tda_only_f1"] = tda["tda_only"][clf]["f1_macro"]
            row[f"{clf}_combined_acc"] = tda["combined"][clf]["accuracy"]
            row[f"{clf}_combined_f1"] = tda["combined"][clf]["f1_macro"]
        # Best combined accuracy improvement
        best_baseline = max(baseline[c]["accuracy"] for c in baseline)
        best_combined = max(tda["combined"][c]["accuracy"] for c in tda["combined"])
        row["best_baseline_acc"] = best_baseline
        row["best_combined_acc"] = best_combined
        row["best_acc_improvement"] = best_combined - best_baseline
        rows.append(row)
    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "supervised_summary.csv", index=False)
    print(f"\nSaved supervised_summary.csv ({len(df)} rows)")
    return df


# ── UNSUPERVISED ────────────────────────────────────────────────────

def run_all_unsupervised():
    experiments = discover_experiments(UNSUPERVISED_DIR)
    all_results = []
    for exp_dir in experiments:
        print(f"\n{'='*70}\n  UNSUPERVISED: {exp_dir.name}\n{'='*70}")
        try:
            res = run_single(exp_dir)
            if res:
                res["_dir"] = str(exp_dir)
                all_results.append(res)
        except Exception as e:
            print(f"  [ERROR] {exp_dir.name}: {e}")
            traceback.print_exc()
    return all_results


def build_unsupervised_csv(all_results):
    rows = []
    for r in all_results:
        meta = r["metadata"]
        baseline = r["baseline"]
        tda = r["tda_results"]
        row = {
            "dataset": r["dataset"],
            "source_type": r["source_type"],
            "n_samples": meta["n_samples"],
            "n_features": meta["n_features"],
            "n_clusters_true": meta.get("n_classes", r.get("true_k", "")),
            "tda_estimated_k": r.get("tda_estimated_k", ""),
            "tda_ambient_dim": r.get("tda_ambient_dim", ""),
        }
        for method in ["KMeans", "DBSCAN", "Agglomerative"]:
            if method in baseline:
                row[f"{method}_baseline_ari"] = baseline[method].get("ari")
                row[f"{method}_baseline_nmi"] = baseline[method].get("nmi")
                row[f"{method}_baseline_sil"] = baseline[method].get("silhouette")
            if "tda_k_baseline" in tda and method in tda["tda_k_baseline"]:
                row[f"{method}_tdak_ari"] = tda["tda_k_baseline"][method].get("ari")
                row[f"{method}_tdak_nmi"] = tda["tda_k_baseline"][method].get("nmi")
                row[f"{method}_tdak_sil"] = tda["tda_k_baseline"][method].get("silhouette")
            if "tda_k_combined" in tda and method in tda["tda_k_combined"]:
                row[f"{method}_tdak_comb_ari"] = tda["tda_k_combined"][method].get("ari")
                row[f"{method}_tdak_comb_nmi"] = tda["tda_k_combined"][method].get("nmi")
                row[f"{method}_tdak_comb_sil"] = tda["tda_k_combined"][method].get("silhouette")

        # Best ARI improvement (KMeans baseline vs tda_k_combined KMeans)
        best_baseline_ari = max(
            (baseline[m].get("ari") or -1) for m in baseline
        )
        best_tda_ari = -1
        if "tda_k_combined" in tda:
            best_tda_ari = max(
                (tda["tda_k_combined"][m].get("ari") or -1) for m in tda["tda_k_combined"]
            )
        row["best_baseline_ari"] = best_baseline_ari if best_baseline_ari != -1 else None
        row["best_tda_combined_ari"] = best_tda_ari if best_tda_ari != -1 else None
        if best_baseline_ari != -1 and best_tda_ari != -1:
            row["best_ari_improvement"] = best_tda_ari - best_baseline_ari
        else:
            row["best_ari_improvement"] = None

        # Best silhouette
        best_baseline_sil = max(
            (baseline[m].get("silhouette") or -1) for m in baseline
        )
        best_tda_sil = -1
        if "tda_k_combined" in tda:
            best_tda_sil = max(
                (tda["tda_k_combined"][m].get("silhouette") or -1) for m in tda["tda_k_combined"]
            )
        row["best_baseline_sil"] = best_baseline_sil if best_baseline_sil != -1 else None
        row["best_tda_combined_sil"] = best_tda_sil if best_tda_sil != -1 else None

        rows.append(row)
    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "unsupervised_summary.csv", index=False)
    print(f"\nSaved unsupervised_summary.csv ({len(df)} rows)")
    return df


# ── PLOTS ───────────────────────────────────────────────────────────

def plot_supervised_accuracy(df):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    datasets = df["dataset"].values
    n = len(datasets)
    x = np.arange(n)
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(14, n * 0.8), 7))
    ax.bar(x - width / 2, df["best_baseline_acc"], width, label="Baseline (best clf)", color="#4C72B0")
    ax.bar(x + width / 2, df["best_combined_acc"], width, label="Combined (best clf)", color="#55A868")
    ax.set_ylabel("Accuracy")
    ax.set_title("Supervised: Baseline vs TDA-Combined Accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=45, ha="right", fontsize=8)
    ax.legend()
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "supervised_accuracy_comparison.png", dpi=FIGURE_DPI)
    plt.close(fig)
    print("Saved supervised_accuracy_comparison.png")


def plot_unsupervised_scores(df):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    datasets = df["dataset"].values
    n = len(datasets)
    x = np.arange(n)
    width = 0.35

    baseline_ari = df["best_baseline_ari"].fillna(0).values
    tda_ari = df["best_tda_combined_ari"].fillna(0).values

    fig, ax = plt.subplots(figsize=(max(14, n * 0.8), 7))
    ax.bar(x - width / 2, baseline_ari, width, label="Baseline ARI", color="#4C72B0")
    ax.bar(x + width / 2, tda_ari, width, label="TDA-Combined ARI", color="#55A868")
    ax.set_ylabel("Adjusted Rand Index")
    ax.set_title("Unsupervised: Baseline vs TDA-Combined ARI")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=45, ha="right", fontsize=8)
    ax.legend()
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "unsupervised_score_comparison.png", dpi=FIGURE_DPI)
    plt.close(fig)
    print("Saved unsupervised_score_comparison.png")


def plot_heatmap(sup_df, unsup_df):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Build heatmap data: rows = datasets, columns = metrics, values = improvement
    rows = []
    for _, r in sup_df.iterrows():
        rows.append({
            "Dataset": r["dataset"],
            "Accuracy Improvement": r["best_acc_improvement"],
            "RF Acc Improvement": r["RandomForest_combined_acc"] - r["RandomForest_baseline_acc"],
            "SVM Acc Improvement": r["SVM_RBF_combined_acc"] - r["SVM_RBF_baseline_acc"],
            "kNN Acc Improvement": r["kNN_combined_acc"] - r["kNN_baseline_acc"],
        })
    for _, r in unsup_df.iterrows():
        ari_imp = r.get("best_ari_improvement", 0) or 0
        rows.append({
            "Dataset": r["dataset"],
            "Accuracy Improvement": ari_imp,
            "RF Acc Improvement": 0,
            "SVM Acc Improvement": 0,
            "kNN Acc Improvement": ari_imp,
        })

    hm_df = pd.DataFrame(rows).set_index("Dataset")
    fig, ax = plt.subplots(figsize=(10, max(12, len(hm_df) * 0.35)))
    sns.heatmap(hm_df, annot=True, fmt=".3f", cmap="RdYlGn", center=0, ax=ax,
                linewidths=0.5, cbar_kws={"label": "Improvement"})
    ax.set_title("TDA Improvement Heatmap")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "tda_improvement_heatmap.png", dpi=FIGURE_DPI)
    plt.close(fig)
    print("Saved tda_improvement_heatmap.png")


def plot_characteristics_vs_benefit(sup_df, unsup_df):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    features = []
    improvements = []
    types = []
    names = []

    for _, r in sup_df.iterrows():
        features.append(r["n_features"])
        improvements.append(r["best_acc_improvement"])
        types.append(r["source_type"])
        names.append(r["dataset"])
    for _, r in unsup_df.iterrows():
        features.append(r["n_features"])
        imp = r.get("best_ari_improvement", 0) or 0
        improvements.append(imp)
        types.append(r["source_type"])
        names.append(r["dataset"])

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = {"real": "#4C72B0", "synthetic": "#DD8452"}
    for st in ["real", "synthetic"]:
        mask = [t == st for t in types]
        xs = [f for f, m in zip(features, mask) if m]
        ys = [i for i, m in zip(improvements, mask) if m]
        ns = [n for n, m in zip(names, mask) if m]
        ax.scatter(xs, ys, c=colors[st], label=st.capitalize(), s=60, alpha=0.7, edgecolors="k", linewidths=0.5)
        for x, y, n in zip(xs, ys, ns):
            ax.annotate(n, (x, y), fontsize=5, alpha=0.7, xytext=(3, 3), textcoords="offset points")

    ax.set_xlabel("Number of Features")
    ax.set_ylabel("TDA Improvement (Accuracy / ARI)")
    ax.set_title("Dataset Characteristics vs TDA Benefit")
    ax.legend()
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.5)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "dataset_characteristics_vs_tda_benefit.png", dpi=FIGURE_DPI)
    plt.close(fig)
    print("Saved dataset_characteristics_vs_tda_benefit.png")


# ── WRITEUPS ────────────────────────────────────────────────────────

def generate_supervised_writeup(r):
    meta = r["metadata"]
    baseline = r["baseline"]
    tda = r["tda_results"]
    n_comp = r.get("tda_ambient_dim", "N/A")
    orig_dim = meta["n_features"]

    # Build results table
    lines = []
    lines.append("| Classifier | Baseline Acc | TDA-Only Acc | Combined Acc | Baseline F1 | TDA-Only F1 | Combined F1 |")
    lines.append("|------------|-------------|-------------|-------------|------------|------------|------------|")
    for clf in ["RandomForest", "SVM_RBF", "kNN"]:
        ba = baseline[clf]["accuracy"]
        ta = tda["tda_only"][clf]["accuracy"]
        ca = tda["combined"][clf]["accuracy"]
        bf = baseline[clf]["f1_macro"]
        tf = tda["tda_only"][clf]["f1_macro"]
        cf = tda["combined"][clf]["f1_macro"]
        lines.append(f"| {clf} | {ba:.4f} | {ta:.4f} | {ca:.4f} | {bf:.4f} | {tf:.4f} | {cf:.4f} |")
    results_table = "\n".join(lines)

    # Compute improvements
    best_baseline_acc = max(baseline[c]["accuracy"] for c in baseline)
    best_combined_acc = max(tda["combined"][c]["accuracy"] for c in tda["combined"])
    improvement = best_combined_acc - best_baseline_acc
    best_clf_baseline = max(baseline, key=lambda c: baseline[c]["accuracy"])
    best_clf_combined = max(tda["combined"], key=lambda c: tda["combined"][c]["accuracy"])

    helped = "significantly helped" if improvement > 0.05 else ("marginally helped" if improvement > 0.01 else "did not meaningfully help")

    analysis = (
        f"The TDA features {helped} classification on the {r['dataset']} dataset. "
        f"The best baseline classifier was {best_clf_baseline} with accuracy {best_baseline_acc:.4f}, "
        f"while the best combined (original + TDA) classifier was {best_clf_combined} with accuracy {best_combined_acc:.4f}, "
        f"representing an improvement of {improvement:+.4f}.\n\n"
        f"TDA features were computed after reducing the {orig_dim}-dimensional feature space to "
        f"{n_comp} dimensions via PCA (or using the original dimensions if already low). "
        f"Persistent homology was computed in dimensions H0 and H1 with a Ripser threshold of 2.0. "
        f"The 12-dimensional topological feature vector captured properties like persistence counts, "
        f"mean/max lifespans, and persistence entropy for each homology dimension.\n\n"
        f"When used alone (TDA-only), the topological features achieved accuracies of "
        f"{tda['tda_only']['RandomForest']['accuracy']:.4f} (RF), "
        f"{tda['tda_only']['SVM_RBF']['accuracy']:.4f} (SVM), and "
        f"{tda['tda_only']['kNN']['accuracy']:.4f} (kNN), "
        f"suggesting that the class-level topological summaries {'carry substantial discriminative signal' if tda['tda_only']['RandomForest']['accuracy'] > 0.7 else 'alone are insufficient for high accuracy but contribute complementary information'}."
    )

    thesis_summary = (
        f"On the {r['dataset']} dataset ({meta['n_samples']} samples, {orig_dim} features, "
        f"{meta['n_classes']} classes, {r['source_type']}), persistent homology features were extracted "
        f"in an {n_comp}-dimensional ambient space (H0 and H1, threshold 2.0). "
        f"Combining these topological features with original features improved the best classifier accuracy "
        f"from {best_baseline_acc:.4f} to {best_combined_acc:.4f} ({improvement:+.4f}). "
        f"This {'demonstrates that TDA captures meaningful geometric structure' if improvement > 0.01 else 'indicates that standard features already capture the relevant structure'} "
        f"in this dataset."
    )

    pca_note = f"after PCA from {orig_dim} dimensions" if n_comp != orig_dim else f"original {orig_dim} dimensions used directly"

    writeup = f"""# {r['dataset']}

## Dataset Description
- **Source**: {r.get('source_function', 'sklearn / fetch_openml')}
- **Type**: {'Real-world' if r['source_type'] == 'real' else 'Synthetic'}
- **Samples**: {meta['n_samples']}
- **Features**: {orig_dim}
- **Classes**: {meta['n_classes']}

## TDA Configuration
- **Ambient dimension for persistent homology**: {n_comp} ({pca_note})
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

{results_table}

## Analysis

{analysis}

## Thesis-Ready Summary

{thesis_summary}
"""
    exp_dir = Path(r["_dir"])
    writeup_path = exp_dir / "writeup.md"
    writeup_path.write_text(writeup, encoding="utf-8")
    print(f"  Wrote {writeup_path.name} for {r['dataset']}")


def generate_unsupervised_writeup(r):
    meta = r["metadata"]
    baseline = r["baseline"]
    tda = r["tda_results"]
    n_comp = r.get("tda_ambient_dim", "N/A")
    orig_dim = meta["n_features"]
    true_k = r.get("true_k", meta.get("n_classes", "?"))
    est_k = r.get("tda_estimated_k", "?")

    # Build results table
    lines = []
    lines.append("| Method | Config | ARI | NMI | Silhouette |")
    lines.append("|--------|--------|-----|-----|-----------|")
    for method in ["KMeans", "DBSCAN", "Agglomerative"]:
        if method in baseline:
            b = baseline[method]
            ari_s = f"{b['ari']:.4f}" if b['ari'] is not None else "N/A"
            nmi_s = f"{b['nmi']:.4f}" if b['nmi'] is not None else "N/A"
            sil_s = f"{b['silhouette']:.4f}" if b['silhouette'] is not None else "N/A"
            lines.append(f"| {method} | Baseline (k={true_k}) | {ari_s} | {nmi_s} | {sil_s} |")
    if "tda_k_baseline" in tda:
        for method in ["KMeans", "DBSCAN", "Agglomerative"]:
            if method in tda["tda_k_baseline"]:
                t = tda["tda_k_baseline"][method]
                ari_s = f"{t['ari']:.4f}" if t['ari'] is not None else "N/A"
                nmi_s = f"{t['nmi']:.4f}" if t['nmi'] is not None else "N/A"
                sil_s = f"{t['silhouette']:.4f}" if t['silhouette'] is not None else "N/A"
                lines.append(f"| {method} | TDA-k={est_k} (orig features) | {ari_s} | {nmi_s} | {sil_s} |")
    if "tda_k_combined" in tda:
        for method in ["KMeans", "DBSCAN", "Agglomerative"]:
            if method in tda["tda_k_combined"]:
                t = tda["tda_k_combined"][method]
                ari_s = f"{t['ari']:.4f}" if t['ari'] is not None else "N/A"
                nmi_s = f"{t['nmi']:.4f}" if t['nmi'] is not None else "N/A"
                sil_s = f"{t['silhouette']:.4f}" if t['silhouette'] is not None else "N/A"
                lines.append(f"| {method} | TDA-k={est_k} (combined features) | {ari_s} | {nmi_s} | {sil_s} |")
    results_table = "\n".join(lines)

    # Compute best improvements
    best_baseline_ari = max((baseline[m].get("ari") or -999) for m in baseline)
    best_tda_ari = -999
    if "tda_k_combined" in tda:
        best_tda_ari = max((tda["tda_k_combined"][m].get("ari") or -999) for m in tda["tda_k_combined"])
    ari_improvement = best_tda_ari - best_baseline_ari if best_baseline_ari != -999 and best_tda_ari != -999 else 0

    k_accuracy = "accurately estimated" if abs(est_k - true_k) <= 1 else f"overestimated (estimated {est_k} vs true {true_k})" if est_k > true_k else f"underestimated (estimated {est_k} vs true {true_k})"

    helped = "improved" if ari_improvement > 0.05 else ("marginally affected" if abs(ari_improvement) < 0.05 else "decreased")

    bari_str = f"{best_baseline_ari:.4f}" if best_baseline_ari != -999 else "N/A"
    tari_str = f"{best_tda_ari:.4f}" if best_tda_ari != -999 else "N/A"
    imp_str = f"{ari_improvement:+.4f}" if best_tda_ari != -999 else "N/A"
    k_note = "Note that the TDA approach used an estimated k rather than the true k, so differences partly reflect k estimation quality." if abs(est_k - true_k) > 1 else ""

    analysis = (
        f"The TDA-guided approach {helped} clustering performance on the {r['dataset']} dataset. "
        f"The TDA-estimated number of clusters was {est_k}, which {k_accuracy} the true count of {true_k}.\n\n"
        f"Persistent homology was computed on the full point cloud in {n_comp} dimensions. "
        f"The H0 persistence diagram was used to estimate the number of clusters, while the full "
        f"topological feature vector was concatenated with original features for the combined approach.\n\n"
        f"The baseline clustering with the true k achieved a best ARI of "
        f"{bari_str}, while the TDA-combined approach "
        f"achieved {tari_str} "
        f"(change: {imp_str}). {k_note}"
    )

    pca_note = f"after PCA from {orig_dim} dimensions" if n_comp != orig_dim else f"original {orig_dim} dimensions used directly"
    ari_verb = "improved" if ari_improvement > 0 else "changed"
    tda_conclusion = "demonstrating that topological information can guide unsupervised discovery" if ari_improvement > 0 else "suggesting that the topological signal did not improve standard clustering for this geometry"

    thesis_summary = (
        f"On the {r['dataset']} dataset ({meta['n_samples']} samples, {orig_dim} features, "
        f"{true_k} true clusters, {r['source_type']}), persistent homology was computed in "
        f"{n_comp} ambient dimensions (H0 and H1, threshold 2.0). TDA estimated {est_k} clusters "
        f"(true: {true_k}). Using TDA-estimated k with combined features, the best ARI "
        f"{ari_verb} from {bari_str} to {tari_str} ({imp_str}), "
        f"{tda_conclusion}."
    )

    writeup = f"""# {r['dataset']}

## Dataset Description
- **Source**: {r.get('source_function', 'sklearn / numpy construction')}
- **Type**: {'Real-world' if r['source_type'] == 'real' else 'Synthetic'}
- **Samples**: {meta['n_samples']}
- **Features**: {orig_dim}
- **Clusters**: {true_k}

## TDA Configuration
- **Ambient dimension for persistent homology**: {n_comp} ({pca_note})
- **Homology dimensions computed**: H0, H1
- **Ripser threshold**: 2.0

## Results

{results_table}

## Analysis

{analysis}

## Thesis-Ready Summary

{thesis_summary}
"""
    exp_dir = Path(r["_dir"])
    writeup_path = exp_dir / "writeup.md"
    writeup_path.write_text(writeup, encoding="utf-8")
    print(f"  Wrote {writeup_path.name} for {r['dataset']}")


# ── MAIN ────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("  RUNNING ALL SUPERVISED EXPERIMENTS")
    print("=" * 70)
    sup_results = run_all_supervised()
    sup_df = build_supervised_csv(sup_results)

    print("\n" + "=" * 70)
    print("  RUNNING ALL UNSUPERVISED EXPERIMENTS")
    print("=" * 70)
    unsup_results = run_all_unsupervised()
    unsup_df = build_unsupervised_csv(unsup_results)

    print("\n" + "=" * 70)
    print("  GENERATING COMPARISON PLOTS")
    print("=" * 70)
    plot_supervised_accuracy(sup_df)
    plot_unsupervised_scores(unsup_df)
    plot_heatmap(sup_df, unsup_df)
    plot_characteristics_vs_benefit(sup_df, unsup_df)

    print("\n" + "=" * 70)
    print("  GENERATING WRITEUPS")
    print("=" * 70)
    for r in sup_results:
        generate_supervised_writeup(r)
    for r in unsup_results:
        generate_unsupervised_writeup(r)

    print("\n" + "=" * 70)
    print("  ALL DONE!")
    print("=" * 70)


if __name__ == "__main__":
    main()
