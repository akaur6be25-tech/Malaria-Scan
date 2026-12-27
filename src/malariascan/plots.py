# All figures used in the report and presentation (matplotlib only)
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

UNINF = "#2a9d8f"     # teal  - Uninfected
PARA = "#b5179e"      # magenta - Parasitized (Giemsa-stain colour)
INK = "#1f2933"
GRID = "#e4e7eb"
MODEL_COLORS = ["#3a0ca3", "#f77f00", "#2a9d8f", "#b5179e", "#577590", "#90be6d"]

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 160, "savefig.bbox": "tight",
    "font.size": 10.5, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.edgecolor": "#9aa5b1", "axes.labelcolor": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False,
})


def _save(fig, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_training_curves(hist: pd.DataFrame, name: str, path) -> Path:
    panels = [("loss", "Loss (binary cross-entropy)"), ("accuracy", "Accuracy"),
              ("auc", "ROC-AUC"), ("recall", "Recall / sensitivity")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    ep = hist["epoch"] if "epoch" in hist else np.arange(1, len(hist) + 1)
    best = ep.iloc[int(hist["val_auc"].values.argmax())] if "val_auc" in hist else None
    for ax, (key, title) in zip(axes.ravel(), panels):
        if key not in hist:
            ax.set_visible(False)
            continue
        ax.plot(ep, hist[key], "-o", ms=3, color="#577590", label="train")
        ax.plot(ep, hist[f"val_{key}"], "-o", ms=3, color=PARA, label="validation")
        if "stage" in hist and hist["stage"].nunique() > 1:
            b = ep[hist["stage"] == 2].iloc[0] - 0.5
            ax.axvline(b, color="#9aa5b1", ls="--", lw=1)
            ax.text(b, ax.get_ylim()[1], " fine-tuning", va="top", fontsize=8.5, color="#52606d")
        if best is not None:
            ax.axvline(best, color=UNINF, lw=1, alpha=.7)
        ax.set_title(title)
        ax.set_xlabel("epoch")
    axes[0, 0].legend()
    fig.suptitle(f"{name} - training history (green line = best epoch by val AUC)", fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


def plot_tuning(res: pd.DataFrame, path) -> Path:
    r = res.copy()
    r["setting"] = r.apply(lambda x: f"lr={x.learning_rate:g}\ndrop={x.dropout:g}\nfilters={int(x.base_filters)}", axis=1)
    r = r.sort_values("val_auc")
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(r) + 1.5))
    colors = [PARA if i == len(r) - 1 else "#9aa5b1" for i in range(len(r))]
    ax.barh(r["setting"], r["val_auc"], color=colors)
    lo = max(0.0, r["val_auc"].min() - 0.02)
    ax.set_xlim(lo, min(1.0, r["val_auc"].max() + 0.01))
    for y, v in enumerate(r["val_auc"]):
        ax.text(v, y, f" {v:.4f}", va="center", fontsize=9)
    ax.set_xlabel("best validation ROC-AUC")
    ax.set_title("Hyper-parameter search - custom CNN (best highlighted)")
    ax.tick_params(axis="y", labelsize=8)
    return _save(fig, path)


def plot_confusion(m: dict, path, title: str) -> Path:
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    pct = cm / cm.sum(axis=1, keepdims=True) * 100
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.imshow(pct, cmap="Purples", vmin=0, vmax=100)
    ax.grid(False)
    labels = ["Uninfected", "Parasitized"]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    names = [["True negative", "False positive"], ["False negative", "True positive"]]
    for i in range(2):
        for j in range(2):
            c = "white" if pct[i, j] > 55 else INK
            ax.text(j, i, f"{cm[i, j]:,}\n{pct[i, j]:.1f}%\n{names[i][j]}", ha="center", va="center",
                    color=c, fontsize=10, fontweight="bold" if i == j else "normal")
    ax.set_title(f"{title}\n(threshold {m['threshold']:.2f})")
    return _save(fig, path)


def plot_roc_pr(y, p, path, title: str, thresholds: dict | None = None) -> Path:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
    fpr, tpr, thr = roc_curve(y, p)
    from sklearn.metrics import auc as _auc, average_precision_score
    a1.plot(fpr, tpr, color=PARA, lw=2, label=f"AUC = {_auc(fpr, tpr):.4f}")
    a1.plot([0, 1], [0, 1], ls="--", color="#9aa5b1", lw=1, label="chance")
    if thresholds:
        for (name, t), mk in zip([(k, v) for k, v in thresholds.items() if k in ("default", "youden", "screening")],
                                 ["o", "s", "D"]):
            yp = (np.asarray(p) >= t).astype(int)
            yt = np.asarray(y).astype(int)
            tp_ = ((yp == 1) & (yt == 1)).sum() / max(1, (yt == 1).sum())
            fp_ = ((yp == 1) & (yt == 0)).sum() / max(1, (yt == 0).sum())
            a1.plot(fp_, tp_, mk, ms=8, mfc="white", mec=INK, label=f"{name} (t={t:.2f})")
    a1.set_xlabel("False positive rate (1 - specificity)")
    a1.set_ylabel("True positive rate (sensitivity)")
    a1.set_title("ROC curve")
    a1.legend(loc="lower right", fontsize=9)
    inset = a1.inset_axes([0.40, 0.45, 0.33, 0.33])
    inset.plot(fpr, tpr, color=PARA, lw=1.5)
    inset.set_xlim(0, 0.1)
    inset.set_ylim(0.85, 1.0)
    inset.tick_params(labelsize=7)
    inset.set_title("zoom", fontsize=8)

    prec, rec, _ = precision_recall_curve(y, p)
    a2.plot(rec, prec, color="#3a0ca3", lw=2, label=f"AP = {average_precision_score(y, p):.4f}")
    a2.axhline(np.mean(y), ls="--", color="#9aa5b1", lw=1, label="prevalence")
    a2.set_xlabel("Recall (sensitivity)")
    a2.set_ylabel("Precision")
    a2.set_title("Precision-recall curve")
    a2.legend(loc="lower left")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


def plot_threshold_tradeoff(y, p, path, title: str, thresholds: dict | None = None) -> Path:
    y = np.asarray(y).astype(int)
    p = np.asarray(p)
    ts = np.linspace(0.01, 0.99, 99)
    sens = [((p >= t) & (y == 1)).sum() / max(1, (y == 1).sum()) for t in ts]
    spec = [((p < t) & (y == 0)).sum() / max(1, (y == 0).sum()) for t in ts]
    acc = [((p >= t).astype(int) == y).mean() for t in ts]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(ts, sens, color=PARA, lw=2, label="sensitivity")
    ax.plot(ts, spec, color=UNINF, lw=2, label="specificity")
    ax.plot(ts, acc, color="#577590", lw=1.5, ls="--", label="accuracy")
    if thresholds:
        for k in ("default", "youden", "screening"):
            if k in thresholds:
                ax.axvline(thresholds[k], color="#9aa5b1", lw=1, ls=":")
                ax.text(thresholds[k], 0.02 + 0.06 * ["default", "youden", "screening"].index(k),
                        f" {k}", fontsize=8.5, color="#52606d")
    ax.set_ylim(min(0.8, min(spec + sens)) - 0.02, 1.005)
    ax.set_xlabel("decision threshold on P(parasitized)")
    ax.set_title(title)
    ax.legend(loc="lower center", ncol=3)
    return _save(fig, path)


def plot_calibration(y, p, path, title: str) -> Path:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.3))
    frac, mean = calibration_curve(y, p, n_bins=10, strategy="quantile")
    a1.plot([0, 1], [0, 1], ls="--", color="#9aa5b1", label="perfect calibration")
    a1.plot(mean, frac, "-o", color=PARA, label="model")
    a1.set_xlabel("predicted probability")
    a1.set_ylabel("observed fraction parasitized")
    a1.set_title("Reliability diagram")
    a1.legend()
    y = np.asarray(y)
    a2.hist(np.asarray(p)[y == 0], bins=40, color=UNINF, alpha=.75, label="actually uninfected")
    a2.hist(np.asarray(p)[y == 1], bins=40, color=PARA, alpha=.75, label="actually parasitized")
    a2.set_yscale("log")
    a2.set_xlabel("predicted P(parasitized)")
    a2.set_ylabel("cells (log scale)")
    a2.set_title("Score distribution by true class")
    a2.legend()
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


def plot_image_grid(paths, titles, path, suptitle: str, ncols: int = 8, title_colors=None) -> Path:
    from PIL import Image

    n = len(paths)
    if n == 0:
        fig, ax = plt.subplots(figsize=(6, 1.5))
        ax.axis("off")
        ax.text(0.5, 0.5, "no images in this category", ha="center", va="center")
        return _save(fig, path)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.6 * ncols, 1.85 * nrows))
    for i, ax in enumerate(np.atleast_1d(axes).ravel()):
        ax.axis("off")
        if i < n:
            with Image.open(paths[i]) as im:
                ax.imshow(im.convert("RGB"))
            ax.set_title(titles[i], fontsize=7.5, color=(title_colors[i] if title_colors else INK))
    fig.suptitle(suptitle, fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


def plot_misclassified(pred_df: pd.DataFrame, threshold: float, path, n: int = 8) -> Path:
    d = pred_df.copy()
    fn = d[(d.label == 1) & (d.prob < threshold)].sort_values("prob").head(n)
    fp = d[(d.label == 0) & (d.prob >= threshold)].sort_values("prob", ascending=False).head(n)
    sel = pd.concat([fn, fp])
    titles = [f"{'FN' if r.label == 1 else 'FP'}  p={r.prob:.2f}" for r in sel.itertuples()]
    colors = [PARA if r.label == 1 else UNINF for r in sel.itertuples()]
    return plot_image_grid(list(sel.path), titles, path,
                           "Hardest errors - FN: infected cell missed | FP: healthy cell flagged",
                           ncols=8, title_colors=colors)


def plot_patient_parasitemia(pp: pd.DataFrame, path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(5.6, 5))
    ax.scatter(pp["true_pos_rate"] * 100, pp["pred_pos_rate"] * 100, s=np.clip(pp["cells"], 10, 300) / 2,
               color=PARA, alpha=.6, edgecolor="white")
    ax.plot([0, 100], [0, 100], ls="--", color="#9aa5b1")
    ax.set_xlabel("true % parasitized cells (per patient)")
    ax.set_ylabel("predicted % parasitized cells")
    mae = pp["abs_error_pct_points"].mean()
    ax.set_title(f"{title}\nmean abs. error {mae:.1f} percentage points")
    return _save(fig, path)


def plot_model_comparison(table: pd.DataFrame, path) -> Path:
    keys = [("accuracy", "Accuracy"), ("recall_sensitivity", "Sensitivity"), ("specificity", "Specificity"),
            ("f1", "F1"), ("roc_auc", "ROC-AUC")]
    keys = [k for k in keys if k[0] in table]
    x = np.arange(len(keys))
    w = 0.8 / len(table)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for i, (_, row) in enumerate(table.iterrows()):
        vals = [row[k] for k, _ in keys]
        bars = ax.bar(x + i * w - 0.4 + w / 2, vals, w, label=row["model"], color=MODEL_COLORS[i % len(MODEL_COLORS)])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    lo = float(np.nanmin(table[[k for k, _ in keys]].values))
    ax.set_ylim(max(0, lo - 0.05), 1.02)
    ax.set_xticks(x, [n for _, n in keys])
    ax.set_title("Test-set comparison (patient-level held-out split)")
    ax.legend(ncol=min(4, len(table)), loc="lower center", bbox_to_anchor=(0.5, -0.28))
    return _save(fig, path)


def plot_quantization(q: pd.DataFrame, path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    colors = [MODEL_COLORS[i % len(MODEL_COLORS)] for i in range(len(q))]
    for ax, (key, title, fmt) in zip(axes, [("size_mb", "Model size (MB)", "{:.2f}"),
                                            ("latency_ms", "CPU latency per image (ms)", "{:.2f}"),
                                            ("accuracy", "Test accuracy", "{:.4f}")]):
        bars = ax.bar(q["variant"], q[key], color=colors)
        for b, v in zip(bars, q[key]):
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=8.5)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=25, labelsize=8.5)
        if key == "accuracy":
            ax.set_ylim(max(0, q[key].min() - 0.03), 1.0)
    fig.suptitle("Model optimisation: post-training quantization (TensorFlow Lite)", fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)
