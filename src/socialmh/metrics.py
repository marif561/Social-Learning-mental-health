"""Accuracy, F1 and per-class scores.

The paper reports "F1-score" without saying which average. Both weighted and macro F1 are
computed here; weighted F1 is used as the headline number.
"""

from __future__ import annotations

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from .data import LABELS


def scores(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def per_class(y_true, y_pred) -> dict:
    return classification_report(y_true, y_pred, labels=list(range(len(LABELS))), target_names=LABELS,
                                 output_dict=True, zero_division=0)


def confusion(y_true, y_pred):
    return confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS))))
