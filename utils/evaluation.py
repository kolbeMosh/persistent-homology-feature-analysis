import numpy as np
import pandas as pd


def compare_results(baseline_results, tda_results):
    comparison = {}
    for clf_name in baseline_results:
        base = baseline_results[clf_name]
        tda = tda_results.get(clf_name, {})
        base_acc = base.get("accuracy", 0.0)
        tda_acc = tda.get("accuracy", 0.0)
        base_f1 = base.get("f1_macro", 0.0)
        tda_f1 = tda.get("f1_macro", 0.0)

        comparison[clf_name] = {
            "baseline_acc": base_acc,
            "tda_acc": tda_acc,
            "acc_diff": tda_acc - base_acc,
            "baseline_f1": base_f1,
            "tda_f1": tda_f1,
            "f1_diff": tda_f1 - base_f1,
        }
    return comparison


def generate_results_table(results_dict):
    df = pd.DataFrame.from_dict(results_dict, orient="index")
    # Round numeric columns for readability
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].round(4)
    return df


def dataset_metadata(name, X, y=None, source_type="real"):
    meta = {
        "name": name,
        "n_samples": X.shape[0],
        "n_features": X.shape[1],
        "source_type": source_type,
    }
    if y is not None:
        meta["n_classes"] = len(np.unique(y))
    else:
        meta["n_classes"] = None
    return meta
