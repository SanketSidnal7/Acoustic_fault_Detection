"""Standard metrics for binary fault detection and industrial anomaly detection."""

from __future__ import annotations

from typing import Dict, Iterable, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_binary_metrics(
    y_true: Iterable[int],
    y_score: Iterable[float],
    threshold: Optional[float] = 0.5,
    pauc_max_fpr: float = 0.1,
) -> Dict[str, object]:
    """Compute ROC-AUC, standardized pAUC, and optional thresholded metrics.

    Args:
        y_true: Ground-truth binary labels (0 = normal, 1 = abnormal).
        y_score: Continuous anomaly / abnormal probability scores (higher = more abnormal).
        threshold: Decision threshold for classification metrics. If None, only
            ranking metrics (AUC, pAUC) are meaningful and threshold metrics are omitted.
        pauc_max_fpr: Maximum false-positive rate for standardized partial AUC
            (MIMII / DCASE standard is 0.1).
    """
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_score_arr = np.asarray(y_score, dtype=np.float64)

    if len(y_true_arr) != len(y_score_arr):
        raise ValueError("y_true and y_score must have the same length.")
    if not np.isfinite(y_score_arr).all():
        raise ValueError("y_score contains NaN or infinite values.")

    unique = np.unique(y_true_arr)
    if len(unique) < 2:
        auc = float("nan")
        pauc = float("nan")
    else:
        auc = float(roc_auc_score(y_true_arr, y_score_arr))
        pauc = float(roc_auc_score(y_true_arr, y_score_arr, max_fpr=pauc_max_fpr))

    metrics: Dict[str, object] = {
        "n_samples": int(len(y_true_arr)),
        "n_normal": int((y_true_arr == 0).sum()),
        "n_abnormal": int((y_true_arr == 1).sum()),
        "roc_auc": auc,
        f"pauc_{int(pauc_max_fpr * 100):02d}": pauc,
        "mean_score_normal": float(y_score_arr[y_true_arr == 0].mean()) if (y_true_arr == 0).any() else float("nan"),
        "mean_score_abnormal": float(y_score_arr[y_true_arr == 1].mean()) if (y_true_arr == 1).any() else float("nan"),
    }

    if threshold is not None:
        y_pred = (y_score_arr >= threshold).astype(np.int64)
        cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])
        metrics.update(
            {
                "threshold": float(threshold),
                "accuracy": float(accuracy_score(y_true_arr, y_pred)),
                "normal_precision": float(precision_score(y_true_arr, y_pred, pos_label=0, zero_division=0)),
                "normal_recall": float(recall_score(y_true_arr, y_pred, pos_label=0, zero_division=0)),
                "normal_f1": float(f1_score(y_true_arr, y_pred, pos_label=0, zero_division=0)),
                "abnormal_precision": float(precision_score(y_true_arr, y_pred, pos_label=1, zero_division=0)),
                "abnormal_recall": float(recall_score(y_true_arr, y_pred, pos_label=1, zero_division=0)),
                "abnormal_f1": float(f1_score(y_true_arr, y_pred, pos_label=1, zero_division=0)),
                "macro_f1": float(f1_score(y_true_arr, y_pred, average="macro", zero_division=0)),
                "tn": int(cm[0, 0]),
                "fp": int(cm[0, 1]),
                "fn": int(cm[1, 0]),
                "tp": int(cm[1, 1]),
            }
        )

    return metrics


def format_metrics(metrics: Dict[str, object], title: str = "") -> str:
    """Format a metrics dict as a readable summary string."""
    lines = []
    if title:
        lines.append(title)
    lines.append(
        f"  Samples: {metrics['n_samples']} "
        f"(normal={metrics['n_normal']}, abnormal={metrics['n_abnormal']})"
    )
    lines.append(
        f"  ROC-AUC: {metrics['roc_auc']:.4f} | "
        f"pAUC@0.1: {metrics['pauc_10']:.4f} | "
        f"mean_score(N/A): {metrics['mean_score_normal']:.4f} / {metrics['mean_score_abnormal']:.4f}"
    )
    if "accuracy" in metrics:
        lines.append(
            f"  Threshold={metrics['threshold']:.4f} | "
            f"Acc: {metrics['accuracy'] * 100:.2f}% | "
            f"Macro F1: {metrics['macro_f1']:.4f} | "
            f"Norm R/F1: {metrics['normal_recall']:.3f}/{metrics['normal_f1']:.3f} | "
            f"Abn R/F1: {metrics['abnormal_recall']:.3f}/{metrics['abnormal_f1']:.3f}"
        )
        lines.append(
            f"  CM: [[{metrics['tn']}, {metrics['fp']}], [{metrics['fn']}, {metrics['tp']}]]"
        )
    return "\n".join(lines)
