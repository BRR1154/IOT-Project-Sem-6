"""Shared evaluation metrics and single-window CPU latency benchmarking."""

from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from common.schema import (
    CLASS_ID_TO_NAME,
    LABEL_CONFIRMED_JAMMING,
    LABEL_DEVICE_MOBILITY,
    LABEL_HUMAN_SHADOWING,
)


def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: tuple[int, ...] = (0, 1, 2, 3),
) -> dict[str, Any]:
    """Compute Accuracy, Macro-F1, Jamming Recall, Mobility/Shadowing FPR, and CM."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)

    acc = float(accuracy_score(yt, yp))
    macro_f1 = float(f1_score(yt, yp, labels=list(labels), average="macro", zero_division=0))

    jam_mask = yt == LABEL_CONFIRMED_JAMMING
    jam_recall = (
        float((yp[jam_mask] == LABEL_CONFIRMED_JAMMING).mean()) if jam_mask.any() else 0.0
    )

    mob_mask = yt == LABEL_DEVICE_MOBILITY
    mob_fpr = (
        float((yp[mob_mask] == LABEL_CONFIRMED_JAMMING).mean()) if mob_mask.any() else 0.0
    )

    shad_mask = yt == LABEL_HUMAN_SHADOWING
    shad_fpr = (
        float((yp[shad_mask] == LABEL_CONFIRMED_JAMMING).mean()) if shad_mask.any() else 0.0
    )

    norm_mask = yt == 0
    norm_fpr = (
        float((yp[norm_mask] == LABEL_CONFIRMED_JAMMING).mean()) if norm_mask.any() else 0.0
    )

    cm = confusion_matrix(yt, yp, labels=list(labels))

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "jamming_recall": jam_recall,
        "fpr_normal": norm_fpr,
        "fpr_mobility": mob_fpr,
        "fpr_human_shadowing": shad_fpr,
        "fpr_mobility_and_shadowing": (
            float(
                (yp[mob_mask | shad_mask] == LABEL_CONFIRMED_JAMMING).mean()
            )
            if (mob_mask | shad_mask).any()
            else 0.0
        ),
        "confusion_matrix": cm.tolist(),
        "class_names": [CLASS_ID_TO_NAME[c] for c in labels],
    }


def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute binary RF anomaly detection metrics."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    neg_mask = yt == 0
    return {
        "accuracy": float(accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "recall": float(recall_score(yt, yp, zero_division=0)),
        "fpr": float((yp[neg_mask] == 1).mean()) if neg_mask.any() else 0.0,
    }


def benchmark_single_window_latency_ms(
    predict_fn: Callable[[np.ndarray], Any],
    sample: np.ndarray,
    warmup: int = 20,
    iters: int = 200,
) -> dict[str, float]:
    """Measure single-window CPU inference latency (mean, p95, max) in milliseconds."""
    for _ in range(warmup):
        predict_fn(sample)

    times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        predict_fn(sample)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "mean_ms": float(arr.mean()),
        "p95_ms": float(np.percentile(arr, 95)),
        "max_ms": float(arr.max()),
    }
