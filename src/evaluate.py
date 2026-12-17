import numpy as np
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score,
                             recall_score, f1_score, confusion_matrix,
brier_score_loss)


def prevalence(y):
    return float(np.mean(y))


def choose_threshold(y, probability):
    thresholds = np.linspace(0.05, 0.95, 181)
    best = (0.0, 0.5)
    for t in thresholds:
        pred = (probability >= t).astype(int)
        f1 = f1_score(y, pred, zero_division=0)
        if f1 > best[0]:
            best = (f1, t)
    return best[1]


def metrics(y, probability, threshold=None):
    if threshold is None:
        threshold = choose_threshold(y, probability)
    pred = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "AUPRC": average_precision_score(y, probability),
        "positive_prevalence": prevalence(y),
        "AUROC": roc_auc_score(y, probability) if len(np.unique(y)) > 1 else float("nan"),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "threshold": threshold,
        "confusion": [int(tn), int(fp), int(fn), int(tp)],
        "Brier": brier_score_loss(y, probability),
    }
