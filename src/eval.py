"""Evaluation: predictions + metrics. One implementation shared by all methods."""
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support)

from .data import CLASSES


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            out = model(x)
        logits.append(out.float().cpu())
        labels.append(y)
    return torch.cat(logits).numpy(), torch.cat(labels).numpy()


def compute_metrics(logits, labels):
    preds = logits.argmax(1)
    idx = list(range(len(CLASSES)))
    p, r, f, s = precision_recall_fscore_support(labels, preds, labels=idx, zero_division=0)
    return {
        "macro_f1": float(f1_score(labels, preds, average="macro", labels=idx, zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(labels, preds)),
        "accuracy": float(accuracy_score(labels, preds)),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]),
                          "f1": float(f[i]), "support": int(s[i])}
                      for i, c in enumerate(CLASSES)},
        "confusion_matrix": confusion_matrix(labels, preds, labels=idx).tolist(),
    }
