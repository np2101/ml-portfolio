"""
utils/metrics.py — Reusable evaluation metric helpers
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    mean_squared_error, mean_absolute_error, r2_score,
)


def print_metrics(y_true, y_pred, task: str = "classification"):
    """Print a clean summary of evaluation metrics."""
    print("\n── Evaluation Metrics ──────────────────────────")
    if task == "classification":
        print(f"  Accuracy  : {accuracy_score(y_true, y_pred):.4f}")
        print(f"  Precision : {precision_score(y_true, y_pred, average='macro', zero_division=0):.4f}")
        print(f"  Recall    : {recall_score(y_true, y_pred, average='macro', zero_division=0):.4f}")
        print(f"  F1 (macro): {f1_score(y_true, y_pred, average='macro', zero_division=0):.4f}")
    elif task == "regression":
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        print(f"  RMSE      : {rmse:.4f}")
        print(f"  MAE       : {mean_absolute_error(y_true, y_pred):.4f}")
        print(f"  R²        : {r2_score(y_true, y_pred):.4f}")
    print("────────────────────────────────────────────────")


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))
