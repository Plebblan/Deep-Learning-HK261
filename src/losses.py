"""Losses: CE, class-weighted CE, Hinton KD, and class-aware KD (the contribution)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def class_weights_from_counts(counts, power=1.0):
    """Inverse-frequency weights, normalised to mean 1. power<1 softens (e.g. 0.5 = sqrt)."""
    w = (1.0 / np.maximum(counts, 1)) ** power
    w = w / w.sum() * len(counts)
    return torch.tensor(w, dtype=torch.float32)


class KDLoss(nn.Module):
    """(1-alpha)*CE + alpha*T^2*KL(teacher_T || student_T).

    class_weights=None  -> plain KD (Hinton et al., 2015).
    class_weights given -> class-aware KD: the KD term of sample i is weighted by w[y_i]
                           (weighted mean, same convention as nn.CrossEntropyLoss(weight=...)).
                           weight_ce=True additionally weights the CE term; weight_kd=False leaves the KD term unweighted (ablations).
    """

    def __init__(self, alpha=0.5, T=4.0, class_weights=None, weight_ce=False, weight_kd=True):
        super().__init__()
        self.alpha, self.T, self.weight_ce, self.weight_kd = alpha, T, weight_ce, weight_kd
        self.register_buffer("w", class_weights)  # None is allowed

    def forward(self, s_logits, t_logits, y):
        s_logits, t_logits = s_logits.float(), t_logits.float()
        T = self.T
        kl = F.kl_div(F.log_softmax(s_logits / T, 1), F.softmax(t_logits / T, 1),
                      reduction="none").sum(1)                      # per-sample KL
        ce = F.cross_entropy(s_logits, y, reduction="none")          # per-sample CE
        if self.w is None:
            kd_term, ce_term = kl.mean(), ce.mean()
        else:
            wi = self.w[y]
            kd_term = (wi * kl).sum() / wi.sum() if self.weight_kd else kl.mean()
            ce_term = (wi * ce).sum() / wi.sum() if self.weight_ce else ce.mean()
        return (1 - self.alpha) * ce_term + self.alpha * (T ** 2) * kd_term


class BKDLoss(nn.Module):
    """Balanced KD baseline (re-implementation of Zhang et al., 2023, from its loss definition).

    L = CE(z_S, y) + T^2 * KL(q || p_S),  q ∝ omega ⊙ softmax(z_T / T),
    omega_c = (1 - beta) / (1 - beta^{n_c})  (effective-number class weights, Cui et al. 2019).
    Weights act on the CLASS AXIS of the teacher distribution; both loss terms have weight 1.
    NOTE: written from the paper's description, not from the authors' code.
    """

    def __init__(self, counts, T=4.0, beta=0.9999):
        super().__init__()
        self.T = T
        n = np.maximum(np.asarray(counts, dtype=np.float64), 1.0)
        omega = (1.0 - beta) / (1.0 - np.power(beta, n))
        self.register_buffer("omega", torch.tensor(omega, dtype=torch.float32))

    def forward(self, s_logits, t_logits, y):
        s_logits, t_logits = s_logits.float(), t_logits.float()
        T = self.T
        p_t = F.softmax(t_logits / T, 1)
        q = p_t * self.omega
        q = q / q.sum(1, keepdim=True)
        kl = F.kl_div(F.log_softmax(s_logits / T, 1), q, reduction="none").sum(1).mean()
        return F.cross_entropy(s_logits, y) + (T ** 2) * kl


def build_loss(cfg, counts, device):
    l = cfg["loss"]
    kind = l["name"]
    if kind == "ce":
        return nn.CrossEntropyLoss()
    if kind == "wce":
        w = class_weights_from_counts(counts, l.get("weight_power", 1.0)).to(device)
        return nn.CrossEntropyLoss(weight=w)
    if kind == "kd":
        return KDLoss(l.get("alpha", 0.5), l.get("temperature", 4.0)).to(device)
    if kind == "ckd":
        w = class_weights_from_counts(counts, l.get("weight_power", 0.5)).to(device)
        return KDLoss(l.get("alpha", 0.5), l.get("temperature", 4.0),
                      class_weights=w, weight_ce=l.get("weight_ce", False),
                      weight_kd=l.get("weight_kd", True)).to(device)
    if kind == "bkd":
        return BKDLoss(counts, l.get("temperature", 4.0), l.get("beta", 0.9999)).to(device)
    raise ValueError(f"Unknown loss: {kind}")
