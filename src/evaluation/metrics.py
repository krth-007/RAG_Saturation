from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    precision_recall_fscore_support,
)


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else float("nan"),
    }


def stopping_classification_metrics(y_true, y_pred, threshold: float) -> dict[str, float]:
    a = np.asarray(y_true) <= threshold
    b = np.asarray(y_pred) <= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        a, b, average="binary", zero_division=0
    )
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1)}


def summarize_method_results(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    numeric = [
        c
        for c in [
            "answer_f1",
            "answer_exact_match",
            "selected_k",
            "context_tokens",
            "latency_ms",
            "retrieval_calls",
            "k_star_error",
            "k_star_within_1",
            "quality_per_call",
        ]
        if c in df.columns
    ]
    return df.groupby("method", as_index=False)[numeric].mean()
