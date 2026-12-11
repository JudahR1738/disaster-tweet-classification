from collections import Counter
import os
import re
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.data_utils import format_model_inputs, get_fold_arrays

TOKEN_RE = re.compile(r"<[^>]+>|[a-z0-9']+")


def simple_tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(str(text).lower())


class TweetSequenceDataset(Dataset):
    def __init__(self, seqs: np.ndarray, labels: Optional[np.ndarray] = None):
        self.seqs = torch.tensor(seqs, dtype=torch.long)
        self.labels = (
            torch.tensor(labels, dtype=torch.float32) if labels is not None else None
        )

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int):
        if self.labels is not None:
            return self.seqs[idx], self.labels[idx]
        return self.seqs[idx]


class GloVeTextCNN(nn.Module):
    def __init__(
        self,
        embedding_matrix: np.ndarray,
        num_filters: int = 128,
        kernel_sizes: Tuple[int, ...] = (2, 3, 4),
        dropout: float = 0.5,
        freeze_embeddings: bool = False,
    ):
        super().__init__()
        vocab_size, embed_dim = embedding_matrix.shape
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embedding.weight.data.copy_(torch.from_numpy(embedding_matrix))
        self.embedding.weight.requires_grad = not freeze_embeddings

        self.convs = nn.ModuleList(
            [nn.Conv1d(in_channels=embed_dim, out_channels=num_filters, kernel_size=k) for k in kernel_sizes]
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x).permute(0, 2, 1)
        pooled = [torch.max(torch.relu(conv(emb)), dim=2).values for conv in self.convs]
        feat = self.dropout(torch.cat(pooled, dim=1))
        return self.fc(feat).squeeze(-1)


def build_vocab_and_embeddings(
    texts: List[str],
    glove_path: Optional[str] = "data/glove.txt",
    embed_dim: int = 100,
    min_freq: int = 2,
    max_vocab: int = 25000,
) -> Tuple[Dict[str, int], np.ndarray, bool]:
    counter = Counter()
    for t in texts:
        counter.update(simple_tokenize(t))

    vocab = {"<PAD>": 0, "<UNK>": 1}
    for tok, freq in counter.most_common(max_vocab):
        if freq >= min_freq and tok not in vocab:
            vocab[tok] = len(vocab)

    rng = np.random.default_rng(42)
    emb_matrix = rng.normal(scale=0.05, size=(len(vocab), embed_dim)).astype(np.float32)
    emb_matrix[0] = 0.0

    used_pretrained = False
    if glove_path and os.path.exists(glove_path):
        glove_lookup: Dict[str, np.ndarray] = {}
        with open(glove_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.rstrip().split(" ")
                if len(parts) == embed_dim + 1:
                    glove_lookup[parts[0]] = np.asarray(parts[1:], dtype=np.float32)
        for tok, idx in vocab.items():
            if idx != 0 and tok in glove_lookup:
                emb_matrix[idx] = glove_lookup[tok]
        used_pretrained = True

    return vocab, emb_matrix, used_pretrained


def texts_to_sequences(texts: List[str], vocab: Dict[str, int], max_len: int = 64) -> np.ndarray:
    seqs = np.zeros((len(texts), max_len), dtype=np.int64)
    unk_idx = vocab["<UNK>"]
    for i, t in enumerate(texts):
        toks = simple_tokenize(t)[:max_len]
        for j, tok in enumerate(toks):
            seqs[i, j] = vocab.get(tok, unk_idx)
    return seqs


def run_glove_cnn_cv(
    df: pd.DataFrame,
    prep_mode: str = "minimal",
    include_keyword: bool = True,
    include_location: bool = False,
    glove_path: Optional[str] = "data/glove.txt",
    embed_dim: int = 100,
    max_len: int = 64,
    batch_size: int = 64,
    epochs: int = 6,
    lr: float = 1e-3,
    threshold: float = 0.5,
) -> Tuple[Dict, pd.DataFrame, List[GloVeTextCNN], Dict[str, int]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    np.random.seed(42)

    inputs = format_model_inputs(
        df,
        text_col=f"text_{prep_mode}",
        include_keyword=include_keyword,
        include_location=include_location,
    )
    vocab, emb_matrix, used_pretrained = build_vocab_and_embeddings(
        inputs.tolist(), glove_path=glove_path, embed_dim=embed_dim
    )
    seqs_all = texts_to_sequences(inputs.tolist(), vocab=vocab, max_len=max_len)

    oof_probs = np.zeros(len(df), dtype=np.float64)
    oof_preds = np.zeros(len(df), dtype=np.int64)
    fold_f1s: List[float] = []
    models: List[GloVeTextCNN] = []

    criterion = nn.BCEWithLogitsLoss()
    train_start = time.perf_counter()
    infer_time_total = 0.0

    for fold in sorted(df["fold"].unique()):
        _, y_tr, _, y_va, val_idx = get_fold_arrays(df, inputs, fold)
        train_mask = df["fold"].values != fold

        tr_loader = DataLoader(
            TweetSequenceDataset(seqs_all[train_mask], y_tr), batch_size=batch_size, shuffle=True
        )
        va_loader = DataLoader(
            TweetSequenceDataset(seqs_all[val_idx]), batch_size=batch_size, shuffle=False
        )

        model = GloVeTextCNN(embedding_matrix=emb_matrix).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

        model.train()
        for _ in range(epochs):
            for xb, yb in tr_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()

        model.eval()
        fold_probs_list = []
        t0 = time.perf_counter()
        with torch.no_grad():
            for xb in va_loader:
                xb = xb.to(device)
                fold_probs_list.append(torch.sigmoid(model(xb)).cpu().numpy())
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
    run_name = f"glove_cnn|{prep_mode}|{meta_tag}"

    summary = {
        "model_family": "glove_cnn",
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
        "mode_used": "pretrained_glove_cnn" if used_pretrained else "random_init_cnn_fallback",
    }

    oof_df = pd.DataFrame(
        {
            "id": df["id"].values,
            "fold": df["fold"].values,
            "y_true": y_true,
            "y_pred": oof_preds,
            "prob_1": oof_probs,
            "run_name": run_name,
            "model_family": "glove_cnn",
        }
    )
    return summary, oof_df, models, vocab