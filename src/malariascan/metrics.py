# Evaluation metrics (pure NumPy / scikit-learn, no TensorFlow needed)
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
                             cohen_kappa_score, confusion_matrix, f1_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score, roc_curve)


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    npv = tn / (tn + fn) if (tn + fn) else 0.0
    out = {
        "threshold": round(float(threshold), 4),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall_sensitivity": recall_score(y_true, y_pred, zero_division=0),
        "specificity": spec,
        "npv": npv,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "cohen_kappa": cohen_kappa_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan"),
        "pr_auc": average_precision_score(y_true, y_prob),
        "brier": brier_score_loss(y_true, y_prob),
        "ece": expected_calibration_error(y_true, y_prob),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "n": int(len(y_true)),
    }
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in out.items()}


def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    """Average |confidence - accuracy| over probability bins (0 = perfectly calibrated)."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y_prob[m].mean() - y_true[m].mean())
    return float(ece)


def choose_threshold(y_true, y_prob, min_recall: float = 0.98) -> dict:
    """Pick decision thresholds on the *validation* set."""
    y_true = np.asarray(y_true).astype(int)
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    thr = np.clip(thr, 0, 1)
    youden = float(thr[np.argmax(tpr - fpr)])
    ok = np.where(tpr >= min_recall)[0]
    screening = float(thr[ok[np.argmin(fpr[ok])]]) if len(ok) else 0.5
    return {"default": 0.5, "youden": round(youden, 4), "screening": round(screening, 4),
            "screening_min_recall": min_recall}


def bootstrap_ci(y_true, y_prob, threshold: float = 0.5, n_boot: int = 1000, seed: int = 0,
                 keys=("accuracy", "recall_sensitivity", "specificity", "f1", "roc_auc")) -> dict:
    """95 % bootstrap confidence intervals (resampling test images with replacement)."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    samples = {k: [] for k in keys}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if len(np.unique(y_true[i])) < 2:
            continue
        m = compute_metrics(y_true[i], y_prob[i], threshold)
        for k in keys:
            samples[k].append(m[k])
    return {k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
            for k, v in samples.items() if v}


def per_patient_metrics(df, threshold: float = 0.5):
    """Patient-level view: estimated vs true parasitaemia (% infected cells) per patient."""
    d = df.copy()
    d["pred"] = (d["prob"] >= threshold).astype(int)
    d["correct"] = (d["pred"] == d["label"]).astype(int)
    g = d.groupby("patient").agg(cells=("label", "size"), true_pos_rate=("label", "mean"),
                                 pred_pos_rate=("pred", "mean"), accuracy=("correct", "mean"))
    g["abs_error_pct_points"] = (g["true_pos_rate"] - g["pred_pos_rate"]).abs() * 100
    return g.reset_index().sort_values("cells", ascending=False)
