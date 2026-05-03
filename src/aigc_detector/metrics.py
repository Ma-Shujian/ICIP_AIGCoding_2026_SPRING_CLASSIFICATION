from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, roc_auc_score


def classification_metrics(labels: Iterable[int], predictions: Iterable[int], probabilities: Iterable[float]) -> dict[str, float]:
    y_true = np.asarray(list(labels))
    y_pred = np.asarray(list(predictions))
    y_prob = np.asarray(list(probabilities))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    return metrics


def search_best_threshold(labels: Iterable[int], probabilities: Iterable[float]) -> tuple[float, dict[str, float]]:
    y_true = np.asarray(list(labels))
    y_prob = np.asarray(list(probabilities))
    best_threshold = 0.5
    best_metrics = classification_metrics(y_true, (y_prob >= 0.5).astype(int), y_prob)
    best_score = best_metrics["f1"]
    for threshold in np.arange(0.05, 0.96, 0.01):
        predictions = (y_prob >= threshold).astype(int)
        metrics = classification_metrics(y_true, predictions, y_prob)
        score = metrics["f1"]
        if score > best_score:
            best_score = score
            best_threshold = float(round(threshold, 2))
            best_metrics = metrics
    best_metrics["threshold"] = best_threshold
    return best_threshold, best_metrics

