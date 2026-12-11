import time
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline

from src.data_utils import clean_tweet_text, format_model_inputs, get_fold_arrays


def run_tfidf_logreg_cv(
    df: pd.DataFrame,
    prep_mode: str = "minimal",
    include_keyword: bool = True,
    include_location: bool = False,
    ngram_range: Tuple[int, int] = (1, 2),
    c_value: float = 1.5,
    max_features: int = 25000,
    threshold: float = 0.5,
) -> Tuple[Dict, pd.DataFrame, List[Pipeline]]:
    inputs = format_model_inputs(
        df,
        text_col=f"text_{prep_mode}",
        include_keyword=include_keyword,
        include_location=include_location,
    )

    oof_probs = np.zeros(len(df), dtype=np.float64)
    oof_preds = np.zeros(len(df), dtype=np.int64)
    fold_f1s: List[float] = []
    pipelines: List[Pipeline] = []

    train_start = time.perf_counter()
    infer_time_total = 0.0

    for fold in sorted(df["fold"].unique()):
        x_tr, y_tr, x_va, y_va, val_idx = get_fold_arrays(df, inputs, fold)

        pipe = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=ngram_range,
                        max_features=max_features,
                        sublinear_tf=True,
                        min_df=2,
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=c_value,
                        max_iter=1000,
                        random_state=42,
                    ),
                ),
            ]
        )
        pipe.fit(x_tr, y_tr)

        t0 = time.perf_counter()
        probs = pipe.predict_proba(x_va)[:, 1]
        infer_time_total += time.perf_counter() - t0

        preds = (probs >= threshold).astype(np.int64)
        oof_probs[val_idx] = probs
        oof_preds[val_idx] = preds
        fold_f1s.append(float(f1_score(y_va, preds)))
        pipelines.append(pipe)

    total_train_sec = time.perf_counter() - train_start
    y_true = df["target"].values
    meta_tag = (
        "kw+loc"
        if (include_keyword and include_location)
        else ("kw_only" if include_keyword else "text_only")
    )
    run_name = f"tfidf_logreg|{prep_mode}|{meta_tag}|ng{ngram_range[0]}-{ngram_range[1]}"

    summary = {
        "model_family": "tfidf_logreg",
        "run_name": run_name,
        "prep_mode": prep_mode,
        "metadata_mode": meta_tag,
        "oof_f1": float(f1_score(y_true, oof_preds)),
        "mean_fold_f1": float(np.mean(fold_f1s)),
        "std_fold_f1": float(np.std(fold_f1s)),
        "oof_precision": float(precision_score(y_true, oof_preds, zero_division=0)),
        "oof_recall": float(recall_score(y_true, oof_preds, zero_division=0)),
        "train_time_sec": round(total_train_sec, 3),
        "val_infer_time_sec": round(infer_time_total, 4),
        "ms_per_tweet": round((infer_time_total / len(df)) * 1000.0, 4),
        "mode_used": "exact_sklearn",
    }

    oof_df = pd.DataFrame(
        {
            "id": df["id"].values,
            "fold": df["fold"].values,
            "y_true": y_true,
            "y_pred": oof_preds,
            "prob_1": oof_probs,
            "run_name": run_name,
            "model_family": "tfidf_logreg",
        }
    )
    return summary, oof_df, pipelines


def predict_test_tfidf_logreg(
    pipelines: List[Pipeline],
    test_df: pd.DataFrame,
    prep_mode: str = "minimal",
    include_keyword: bool = True,
    include_location: bool = False,
    threshold: float = 0.5,
) -> np.ndarray:
    test_prep = test_df.copy()
    test_prep[f"text_{prep_mode}"] = test_prep["text"].apply(
        lambda t: clean_tweet_text(t, prep_mode)
    )
    x_test = format_model_inputs(
        test_prep,
        text_col=f"text_{prep_mode}",
        include_keyword=include_keyword,
        include_location=include_location,
    ).values

    probs = np.mean([p.predict_proba(x_test)[:, 1] for p in pipelines], axis=0)
    return (probs >= threshold).astype(np.int64)