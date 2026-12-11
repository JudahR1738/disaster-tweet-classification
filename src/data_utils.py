import os
import re
from typing import Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@[A-Za-z0-9_]+")
HASHTAG_RE = re.compile(r"#([A-Za-z0-9_]+)")
NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
WS_RE = re.compile(r"\s+")

try:
    import emoji as _emoji_pkg
except ImportError:
    _emoji_pkg = None


def load_or_create_folds(
    train_path: str = "data/train.csv",
    folds_path: str = "data/train_folds.csv",
    n_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    if os.path.exists(folds_path):
        df = pd.read_csv(folds_path)
        if "fold" in df.columns and len(df) > 0:
            return df

    df = pd.read_csv(train_path)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    df["fold"] = -1
    for fold, (_, val_idx) in enumerate(skf.split(df, df["target"])):
        df.loc[val_idx, "fold"] = fold

    os.makedirs(os.path.dirname(folds_path) or ".", exist_ok=True)
    df.to_csv(folds_path, index=False)
    return df


def clean_tweet_text(text: str, prep_mode: str = "minimal") -> str:
    s = "" if pd.isna(text) else str(text)
    if prep_mode == "raw":
        return WS_RE.sub(" ", s).strip()
    if prep_mode == "minimal":
        s = URL_RE.sub(" <URL> ", s)
        s = MENTION_RE.sub(" <USER> ", s)
        s = HASHTAG_RE.sub(r" \1 ", s)
        return WS_RE.sub(" ", s).strip()
    if prep_mode == "aggressive":
        s = s.lower()
        s = URL_RE.sub(" ", s)
        s = MENTION_RE.sub(" ", s)
        s = HASHTAG_RE.sub(r" \1 ", s)
        s = NON_ALNUM_RE.sub(" ", s)
        return WS_RE.sub(" ", s).strip()
    raise ValueError(f"Unsupported prep_mode: {prep_mode}")


def bertweet_normalize_text(text: str, prep_mode: str = "minimal") -> str:
    s = "" if pd.isna(text) else str(text)
    if prep_mode == "raw":
        return WS_RE.sub(" ", s).strip()
    if prep_mode == "aggressive":
        return clean_tweet_text(s, prep_mode="aggressive")
    if _emoji_pkg is not None:
        s = _emoji_pkg.demojize(s, delimiters=(" _", "_ "))
    s = URL_RE.sub(" HTTPURL ", s)
    s = MENTION_RE.sub(" @USER ", s)
    s = HASHTAG_RE.sub(r" \1 ", s)
    return WS_RE.sub(" ", s).strip()


def format_model_inputs(
    df: pd.DataFrame,
    text_col: str = "text_minimal",
    include_keyword: bool = False,
    include_location: bool = False,
) -> pd.Series:
    clauses = []
    if include_keyword:
        kw = (
            df["keyword"]
            .fillna("none")
            .astype(str)
            .str.replace("%20", " ", regex=False)
            .str.strip()
            .replace("", "none")
        )
        clauses.append("keyword: " + kw)
    if include_location:
        loc = (
            df["location"]
            .fillna("none")
            .astype(str)
            .str.strip()
            .replace("", "none")
        )
        clauses.append("location: " + loc)
    clauses.append("tweet: " + df[text_col].astype(str))
    out = clauses[0]
    for c in clauses[1:]:
        out = out + " | " + c
    return out


def prepare_ablated_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for mode in ("raw", "minimal", "aggressive"):
        out[f"text_{mode}"] = out["text"].apply(lambda t: clean_tweet_text(t, mode))
        out[f"bertweet_{mode}"] = out["text"].apply(lambda t: bertweet_normalize_text(t, mode))
    return out


def error_category(text: str) -> str:
    t = "" if pd.isna(text) else str(text).lower()
    if any(w in t for w in ("ablaze", "on fire", "burning up", "bomb", "explode", "wrecked", "crush", "screaming")):
        if any(w in t for w in ("song", "album", "movie", "game", "book", "lol", "haha", "night", "sky", "party")):
            return "figurative_or_media_metaphor"
    if "http" in t or "www." in t:
        return "contains_url_headline_or_link"
    if len(t.split()) <= 6:
        return "very_short_ambiguous_tweet"
    return "general_context_or_label_ambiguity"


def get_fold_arrays(
    df: pd.DataFrame,
    inputs: pd.Series,
    fold: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    val_mask = df["fold"].values == fold
    train_mask = ~val_mask
    x_train = inputs.values[train_mask]
    y_train = df["target"].values[train_mask]
    x_val = inputs.values[val_mask]
    y_val = df["target"].values[val_mask]
    val_indices = np.where(val_mask)[0]
    return x_train, y_train, x_val, y_val, val_indices