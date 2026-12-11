import time
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.data_utils import format_model_inputs, get_fold_arrays


class BERTweetDataset(Dataset):
    def __init__(self, encodings: Dict[str, torch.Tensor], labels: np.ndarray = None):
        self.encodings = encodings
        self.labels = torch.tensor(labels, dtype=torch.long) if labels is not None else None

    def __len__(self) -> int:
        return len(self.encodings["input_ids"])

    def __getitem__(self, idx: int):
        item = {k: v[idx] for k, v in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = self.labels[idx]
        return item


def run_bertweet_cv(
    df: pd.DataFrame,
    model_name: str = "vinai/bertweet-base",
    prep_mode: str = "minimal",
    include_keyword: bool = True,
    include_location: bool = False,
    max_len: int = 96,
    batch_size: int = 32,
    epochs: int = 3,
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    threshold: float = 0.5,
) -> Tuple[Dict, pd.DataFrame, List[AutoModelForSequenceClassification], AutoTokenizer]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    np.random.seed(42)

    inputs = format_model_inputs(
        df,
        text_col=f"bertweet_{prep_mode}",
        include_keyword=include_keyword,
        include_location=include_location,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name, normalization=False)
    encodings = tokenizer(
        inputs.tolist(),
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )

    oof_probs = np.zeros(len(df), dtype=np.float64)
    oof_preds = np.zeros(len(df), dtype=np.int64)
    fold_f1s: List[float] = []
    models: List[AutoModelForSequenceClassification] = []

    train_start = time.perf_counter()
    infer_time_total = 0.0

    for fold in sorted(df["fold"].unique()):
        _, y_tr, _, y_va, val_idx = get_fold_arrays(df, inputs, fold)
        train_mask = df["fold"].values != fold

        tr_enc = {k: v[train_mask] for k, v in encodings.items()}
        va_enc = {k: v[val_idx] for k, v in encodings.items()}

        tr_loader = DataLoader(BERTweetDataset(tr_enc, y_tr), batch_size=batch_size, shuffle=True)
        va_loader = DataLoader(BERTweetDataset(va_enc), batch_size=batch_size, shuffle=False)

        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        total_steps = len(tr_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(0.1 * total_steps),
            num_training_steps=total_steps,
        )

        model.train()
        for _ in range(epochs):
            for batch in tr_loader:
                optimizer.zero_grad()
                outputs = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    labels=batch["labels"].to(device),
                )
                outputs.loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

        model.eval()
        fold_probs_list = []
        t0 = time.perf_counter()
        with torch.no_grad():
            for batch in va_loader:
                logits = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                ).logits
                fold_probs_list.append(torch.softmax(logits, dim=-1)[:, 1].cpu().numpy())
        infer_time_total += time.perf_counter() - t0

        probs_arr = np.concatenate(fold_probs_list)
        preds_arr = (probs_arr >= threshold).astype(np.int64)
        oof_probs[val_idx] = probs_arr
        oof_preds[val_idx] = preds_arr
        fold_f1s.append(float(f1_score(y_va, preds_arr)))
        models.append(model)

    total_train_sec = time.perf_counter() - train_start
    y_true = df["target"].values
    meta_tag = (
        "kw+loc"
        if (include_keyword and include_location)
        else ("kw_only" if include_keyword else "text_only")
    )
    run_name = f"bertweet|{prep_mode}|{meta_tag}"

    summary = {
        "model_family": "bertweet",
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
        "mode_used": f"finetuned_{model_name}",
    }

    oof_df = pd.DataFrame(
        {
            "id": df["id"].values,
            "fold": df["fold"].values,
            "y_true": y_true,
            "y_pred": oof_preds,
            "prob_1": oof_probs,
            "run_name": run_name,
            "model_family": "bertweet",
        }
    )
    return summary, oof_df, models, tokenizer