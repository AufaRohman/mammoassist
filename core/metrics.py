"""Metrik evaluasi yang dipakai kedua mesin model.

Probabilitas selalu berbentuk 3 kolom (normal, jinak, ganas). Jika dataset tidak
punya kelas normal (mis. CBIS-DDSM), metrik hanya dihitung pada kelas yang aktif.
"""
from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)

from .config import CLASSES, TARGET_SENSITIVITY

MAL = CLASSES.index("malignant")


def active_indices(y_true=None, classes=None) -> list[int]:
    if classes:
        return [CLASSES.index(c) for c in classes]
    present = set(np.unique(y_true).tolist())
    return [i for i in range(len(CLASSES)) if i in present]


def restrict(proba: np.ndarray, active: list[int]) -> np.ndarray:
    """Nolkan kelas yang tidak aktif lalu normalisasi ulang."""
    proba = np.asarray(proba, dtype=np.float64).copy()
    mask = np.zeros(proba.shape[-1], bool)
    mask[active] = True
    proba[..., ~mask] = 0.0
    s = proba.sum(axis=-1, keepdims=True)
    return np.divide(proba, s, out=np.full_like(proba, 1.0 / len(active)), where=s > 0)


def sensitivity_threshold(y_true: np.ndarray, p_mal: np.ndarray, target: float = TARGET_SENSITIVITY) -> float:
    """Ambang tertinggi yang masih menangkap minimal `target` kasus ganas."""
    pos = np.sort(p_mal[y_true == MAL])[::-1]
    if len(pos) == 0:
        return 0.5
    k = max(1, math.ceil(target * len(pos)))
    return float(np.clip(pos[k - 1], 0.02, 0.5))  # tidak pernah di atas 0,5: p >= 0,5 selalu ditandai


def binary_at_threshold(y_true: np.ndarray, p_mal: np.ndarray, t: float) -> dict:
    is_pos = y_true == MAL
    pred = p_mal >= t
    tp = int((pred & is_pos).sum()); fn = int((~pred & is_pos).sum())
    fp = int((pred & ~is_pos).sum()); tn = int((~pred & ~is_pos).sum())
    div = lambda a, b: round(a / b, 4) if b else None
    return {"threshold": round(t, 4), "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "sensitivity": div(tp, tp + fn), "specificity": div(tn, tn + fp),
            "ppv": div(tp, tp + fp), "npv": div(tn, tn + fn)}


def compute_metrics(y_true, proba, classes=None) -> dict:
    y_true = np.asarray(y_true)
    active = active_indices(y_true, classes)
    proba = restrict(proba, active)
    y_pred = np.asarray(active)[proba[:, active].argmax(axis=1)]
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=active, zero_division=0)
    per_class = {CLASSES[i]: {"precision": round(float(p[k]), 4), "recall": round(float(r[k]), 4),
                              "f1": round(float(f[k]), 4), "support": int(s[k])} for k, i in enumerate(active)}
    try:
        auc_mal = float(roc_auc_score(y_true == MAL, proba[:, MAL]))
    except ValueError:
        auc_mal = None
    if len(active) == 2:
        auc_macro = auc_mal
    else:
        try:
            auc_macro = float(roc_auc_score(y_true, proba[:, active], multi_class="ovr", labels=active))
        except ValueError:
            auc_macro = None
    t = sensitivity_threshold(y_true, proba[:, MAL])
    return {
        "n": int(len(y_true)),
        "classes": [CLASSES[i] for i in active],
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=active, average="macro", zero_division=0)), 4),
        "auc_malignant": round(auc_mal, 4) if auc_mal is not None else None,
        "auc_macro": round(auc_macro, 4) if auc_macro is not None else None,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=active).tolist(),
        "malignant_at_threshold": binary_at_threshold(y_true, proba[:, MAL], t),
    }


def bootstrap_auc_ci(y_true, p_mal, groups=None, n_boot: int = 1000, seed: int = 0) -> tuple:
    """Interval kepercayaan 95% AUC kelas ganas dengan bootstrap per pasien (atau per citra)."""
    y_true = np.asarray(y_true) == MAL
    p_mal = np.asarray(p_mal, dtype=np.float64)
    groups = np.arange(len(y_true)) if groups is None else np.asarray(groups)
    uniq = np.unique(groups)
    members = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])
        yt = y_true[idx]
        if yt.all() or not yt.any():
            continue
        aucs.append(roc_auc_score(yt, p_mal[idx]))
    if len(aucs) < 50:
        return None, None
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def evaluate_split(y_true, proba, classes, threshold: float, groups=None) -> dict:
    """Metrik pada data uji memakai ambang yang ditetapkan sebelumnya (dari validasi, bukan dari data uji)."""
    met = compute_metrics(y_true, proba, classes)
    p_mal = restrict(proba, active_indices(y_true, classes))[:, MAL]
    met["malignant_at_threshold"] = binary_at_threshold(np.asarray(y_true), p_mal, threshold)
    met["auc_ci95"] = list(bootstrap_auc_ci(y_true, p_mal, groups))
    return met
