"""
utils/visualizer.py — Shared plotting utilities across all projects
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from typing import Optional


def plot_training_curves(history: dict, title: str = "Training", save_path: Optional[str] = None):
    """Plot loss and accuracy curves from a training history dict."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # Loss
    axes[0].plot(history["train_loss"], label="Train Loss")
    axes[0].plot(history["val_loss"],   label="Val Loss")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss Curve"); axes[0].legend()

    # Accuracy
    axes[1].plot([a * 100 for a in history["train_acc"]], label="Train Acc")
    axes[1].plot([a * 100 for a in history["val_acc"]],   label="Val Acc")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("Accuracy Curve"); axes[1].legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    plt.show()
    plt.close()


def plot_confusion_matrix(y_true, y_pred, class_names: list,
                           title: str = "Confusion Matrix",
                           save_path: Optional[str] = None):
    """Plot a normalized confusion matrix heatmap."""
    cm      = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    plt.show()
    plt.close()


def plot_feature_importance(importances: np.ndarray, feature_names: list,
                             title: str = "Feature Importance",
                             top_n: int = 15,
                             save_path: Optional[str] = None):
    """Bar chart of top-N feature importances."""
    indices = np.argsort(importances)[::-1][:top_n]
    names   = [feature_names[i] for i in indices]
    vals    = importances[indices]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(names[::-1], vals[::-1], color="steelblue")
    ax.set_xlabel("Importance"); ax.set_title(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    plt.show()
    plt.close()
