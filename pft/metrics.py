"""Classification metrics (paper Appendix B.3)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def auc_score(y_true, probs) -> float:
    """Binary: AUC of the positive class (column 1). Multi-class: macro one-vs-rest."""
    y_true, probs = np.asarray(y_true), np.asarray(probs)
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return float("nan")
    try:
        if probs.shape[1] == 2:
            return float(roc_auc_score(y_true, probs[:, 1]))
        return float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro",
                                   labels=list(range(probs.shape[1]))))
    except ValueError:  # a class absent from y_true
        return float("nan")


def classification_metrics(y_true, probs) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(probs).argmax(axis=1)
    labels = list(range(np.asarray(probs).shape[1]))
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "auc": auc_score(y_true, probs),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
    }
