import os
import re
import time
from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from src.data_utils import format_model_inputs

FEW_SHOT_EXAMPLES = [
    ("keyword: wildfire | location: California | tweet: Wildfire near Highway 101 forces evacuation of 400 homes.", 1),
    ("keyword: ablaze | location: none | tweet: On plus side LOOK AT THE SKY LAST NIGHT IT WAS ABLAZE", 0),
    ("keyword: flood | location: Texas | tweet: Heavy flash flooding reported downtown after 4 inches of rain in two hours.", 1),
    ("keyword: wreck | location: none | tweet: My sleep schedule is completely wrecked after finals week lol.", 0),
]

DISASTER_TERMS = {
    "wildfire", "earthquake", "flood", "flooding", "evacuation", "evacuate",
    "derail", "derailment", "tornado", "hurricane", "tsunami", "landslide",
    "casualties", "fatalities", "aftershock", "blaze", "arson", "collapsed",
}
FIGURATIVE_CUES = {
    "song", "album", "movie", "game", "lol", "haha", "sleep schedule",
    "crush on", "heart", "playlist", "fashion",
}


def _heuristic_predict_one(prompt_text: str) -> Tuple[int, float]:
    low = prompt_text.lower()
    if any(cue in low for cue in FIGURATIVE_CUES):
        return 0, 0.25
    hits = sum(1 for term in DISASTER_TERMS if term in low)
    if hits >= 1:
        return 1, min(0.85, 0.60 + 0.1 * hits)
    return 0, 0.35


def _call_llm_binary(prompt_text: str, shot_mode: str, model_name: str, client) -> Tuple[int, float]:
    system_msg = (
        "You classify social media posts for real-time disaster monitoring. "
        "Respond with ONLY '1' if the post describes a real, ongoing or reported physical disaster/emergency, "
        "or '0' if it is metaphorical, figurative, joking, lyrics, or non-disaster commentary. "
        "Treat keyword and location fields as helpful hints, not automatic triggers."
    )
    messages = [{"role": "system", "content": system_msg}]
    if shot_mode == "few_shot":
        for ex_in, ex_out in FEW_SHOT_EXAMPLES:
            messages.append({"role": "user", "content": ex_in})
            messages.append({"role": "assistant", "content": str(ex_out)})
    messages.append({"role": "user", "content": prompt_text})

    resp = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=0.0,
        max_tokens=3,
    )
    raw_out = (resp.choices[0].message.content or "").strip()
    m = re.search(r"\b([01])\b", raw_out)
    pred = int(m.group(1)) if m else 0
    return pred, (0.9 if pred == 1 else 0.1)


def run_llm_prompting_cv(
    df: pd.DataFrame,
    shot_mode: str = "few_shot",
    prep_mode: str = "minimal",
    include_keyword: bool = True,
    include_location: bool = False,
    model_name: Optional[str] = None,
    sample_n: Optional[int] = None,
) -> Tuple[Dict, pd.DataFrame]:
    inputs = format_model_inputs(
        df,
        text_col=f"text_{prep_mode}",
        include_keyword=include_keyword,
        include_location=include_location,
    )

    if sample_n is not None and sample_n < len(df):
        sampled_parts = []
        per_fold = max(1, sample_n // df["fold"].nunique())
        for _, grp in df.groupby("fold", group_keys=False):
            sampled_parts.append(grp.sample(n=min(len(grp), per_fold), random_state=42))
        eval_df = pd.concat(sampled_parts).sort_index()
    else:
        eval_df = df

    eval_indices = eval_df.index.to_numpy()
    eval_inputs = inputs.loc[eval_indices].tolist()
    y_true = eval_df["target"].to_numpy()

    resolved_model = model_name or os.getenv("LLM_MODEL", "gpt-4o-mini")
    api_key = os.getenv("OPENAI_API_KEY")

    client = None
    mode_used = "heuristic_fallback"
    if api_key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=api_key)
            mode_used = f"llm_{shot_mode}_{resolved_model}"
        except Exception:
            client = None
            mode_used = "heuristic_fallback"

    preds = np.zeros(len(eval_df), dtype=np.int64)
    probs = np.zeros(len(eval_df), dtype=np.float64)

    t0 = time.perf_counter()
    for i, prompt_str in enumerate(eval_inputs):
        if client is not None:
            p, pr = _call_llm_binary(prompt_str, shot_mode=shot_mode, model_name=resolved_model, client=client)
        else:
            p, pr = _heuristic_predict_one(prompt_str)
        preds[i] = p
        probs[i] = pr
    infer_sec = time.perf_counter() - t0

    fold_f1s = []
    for f in sorted(eval_df["fold"].unique()):
        m = eval_df["fold"].to_numpy() == f
        if np.any(m):
            fold_f1s.append(float(f1_score(y_true[m], preds[m], zero_division=0)))

    meta_tag = (
        "kw+loc"
        if (include_keyword and include_location)
        else ("kw_only" if include_keyword else "text_only")
    )
    run_name = f"llm_{shot_mode}|{prep_mode}|{meta_tag}"

    summary = {
        "model_family": "llm_prompting",
        "run_name": run_name,
        "prep_mode": prep_mode,
        "metadata_mode": meta_tag,
        "oof_f1": float(f1_score(y_true, preds, zero_division=0)),
        "mean_fold_f1": float(np.mean(fold_f1s)) if fold_f1s else 0.0,
        "std_fold_f1": float(np.std(fold_f1s)) if fold_f1s else 0.0,
        "oof_precision": float(precision_score(y_true, preds, zero_division=0)),
        "oof_recall": float(recall_score(y_true, preds, zero_division=0)),
        "train_time_sec": 0.0,
        "val_infer_time_sec": round(infer_sec, 4),
        "ms_per_tweet": round((infer_sec / max(1, len(eval_df))) * 1000.0, 4),
        "mode_used": mode_used,
    }

    oof_df = pd.DataFrame(
        {
            "id": eval_df["id"].to_numpy(),
            "fold": eval_df["fold"].to_numpy(),
            "y_true": y_true,
            "y_pred": preds,
            "prob_1": probs,
            "run_name": run_name,
            "model_family": "llm_prompting",
        }
    )
    return summary, oof_df