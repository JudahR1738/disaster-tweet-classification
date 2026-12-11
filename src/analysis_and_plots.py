import os
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from src.data_utils import error_category


def save_results_and_oof(
    summaries: List[Dict],
    oof_dfs: List[pd.DataFrame],
    results_csv: str = "outputs/experiment_results.csv",
    oof_parquet: str = "outputs/oof_predictions.parquet",
) -> pd.DataFrame:
    os.makedirs(os.path.dirname(results_csv) or ".", exist_ok=True)
    res_df = pd.DataFrame(summaries).sort_values(by="oof_f1", ascending=False)
    res_df.to_csv(results_csv, index=False)

    combined_oof = pd.concat(oof_dfs, ignore_index=True)
    combined_oof.to_parquet(oof_parquet, index=False)
    return res_df


def build_error_analysis_table(
    df: pd.DataFrame,
    combined_oof: pd.DataFrame,
    n_examples_per_bucket: int = 5,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    merged = combined_oof.merge(df[["id", "keyword", "location", "text"]], on="id", how="left")

    def classify_outcome(row) -> str:
        if row["y_true"] == 1 and row["y_pred"] == 1:
            return "TP"
        if row["y_true"] == 0 and row["y_pred"] == 0:
            return "TN"
        if row["y_true"] == 0 and row["y_pred"] == 1:
            return "FP"
        return "FN"

    merged["outcome"] = merged.apply(classify_outcome, axis=1)
    merged["error_bucket"] = merged["text"].apply(error_category)
    errors_only = merged[merged["outcome"].isin(["FP", "FN"])].copy()

    sample_errors = (
        errors_only.groupby(["model_family", "error_bucket"], group_keys=False)
        .head(n_examples_per_bucket)
        .reset_index(drop=True)
    )
    return merged, errors_only, sample_errors


def plot_f1_vs_latency(
    res_df: pd.DataFrame,
    out_path: str = "outputs/f1_vs_latency.png",
) -> None:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=res_df,
        x="ms_per_tweet",
        y="oof_f1",
        hue="model_family",
        style="metadata_mode",
        s=110,
    )
    for _, row in res_df.iterrows():
        plt.annotate(
            row["run_name"].split("|")[0],
            (row["ms_per_tweet"], row["oof_f1"]),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=8,
        )
    plt.xscale("log")
    plt.xlabel("Inference Latency per Tweet (ms, log scale)")
    plt.ylabel("Out-of-Fold F1 Score")
    plt.title("RQ3: F1 Score vs. Inference Latency Across Model Families")
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_error_buckets_and_cm(
    errors_only: pd.DataFrame,
    best_oof: pd.DataFrame,
    best_run_name: str,
    out_path: str = "outputs/error_analysis_summary.png",
) -> None:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    if len(errors_only) > 0:
        bucket_counts = errors_only.groupby(["error_bucket", "outcome"]).size().unstack(fill_value=0)
        bucket_counts.plot(kind="barh", stacked=True, ax=axes[0])
        axes[0].set_title("Error Buckets Across Models (FP vs. FN)")
        axes[0].set_xlabel("Error Count")
        axes[0].set_ylabel("Error Bucket")
    else:
        axes[0].set_title("No Errors Found")

    cm = confusion_matrix(best_oof["y_true"], best_oof["y_pred"])
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred 0", "Pred 1"],
        yticklabels=["True 0", "True 1"],
        ax=axes[1],
    )
    axes[1].set_title(f"OOF Confusion Matrix: {best_run_name}")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def write_kaggle_submission(
    test_ids: np.ndarray,
    test_preds: np.ndarray,
    out_path: str = "outputs/kaggle_submission.csv",
) -> pd.DataFrame:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    sub = pd.DataFrame({"id": test_ids, "target": test_preds.astype(int)})
    sub.to_csv(out_path, index=False)
    return sub