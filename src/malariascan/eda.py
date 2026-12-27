# Exploratory data analysis (runs without TensorFlow)
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from PIL import Image

from . import config as C
from .plots import INK, PARA, UNINF, _save, plt

COLORS = {0: UNINF, 1: PARA}


def _load_rgb(path, size=None):
    with Image.open(path) as im:
        im = im.convert("RGB")
        if size:
            im = im.resize((size, size))
        return np.asarray(im, dtype=np.float32)


def class_balance(df: pd.DataFrame, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    counts = df["label"].value_counts().sort_index()
    bars = a1.bar([C.CLASS_NAMES[i] for i in counts.index], counts.values, color=[COLORS[i] for i in counts.index])
    for b, v in zip(bars, counts.values):
        a1.text(b.get_x() + b.get_width() / 2, v, f"{v:,}\n({v / counts.sum():.1%})", ha="center", va="bottom")
    a1.set_ylim(0, counts.max() * 1.18)
    a1.set_title("Images per class - perfectly balanced")
    pts = df.groupby("label")["patient"].nunique()
    bars = a2.bar([C.CLASS_NAMES[i] for i in pts.index], pts.values, color=[COLORS[i] for i in pts.index])
    for b, v in zip(bars, pts.values):
        a2.text(b.get_x() + b.get_width() / 2, v, f"{v}", ha="center", va="bottom")
    a2.set_ylim(0, pts.max() * 1.18)
    a2.set_title("Distinct patients / slides contributing")
    fig.tight_layout()
    return _save(fig, path)


def sample_grid(df: pd.DataFrame, path, per_class: int = 8, seed: int = C.SEED):
    fig, axes = plt.subplots(2, per_class, figsize=(1.7 * per_class, 4.2))
    for r, label in enumerate((1, 0)):
        rows = df[df.label == label].sample(per_class, random_state=seed)
        for j, p in enumerate(rows["path"]):
            ax = axes[r, j]
            ax.imshow(_load_rgb(p).astype(np.uint8))
            ax.axis("off")
            if j == 0:
                ax.set_title(C.CLASS_NAMES[label], loc="left", color=COLORS[label], fontweight="bold")
    fig.suptitle("Random cells - parasitized cells show purple-stained ring/trophozoite forms", fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


def size_distribution(df: pd.DataFrame, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for label in (0, 1):
        d = df[df.label == label]
        a1.scatter(d.width, d.height, s=3, alpha=.25, color=COLORS[label], label=C.CLASS_NAMES[label])
        a2.hist((d.width * d.height) ** 0.5, bins=50, alpha=.6, color=COLORS[label], label=C.CLASS_NAMES[label])
    a1.set_xlabel("width (px)")
    a1.set_ylabel("height (px)")
    a1.set_title("Image dimensions vary")
    a1.legend(markerscale=4)
    med = float(np.median((df.width * df.height) ** 0.5))
    a2.axvline(med, color=INK, ls="--", lw=1)
    a2.text(med, a2.get_ylim()[1] * .92, f"  median ≈ {med:.0f} px", fontsize=9)
    a2.axvline(128, color="#f77f00", lw=1.5)
    a2.text(128, a2.get_ylim()[1] * .8, "  model input 128 px", color="#f77f00", fontsize=9)
    a2.set_xlabel("sqrt(width x height) (px)")
    a2.set_title("Effective size -> resize everything to 128 x 128")
    a2.legend()
    fig.tight_layout()
    return _save(fig, path)


def color_stats(df: pd.DataFrame, path, n: int = 1500, seed: int = C.SEED):
    """Per-class colour statistics on cell pixels (black background excluded)."""
    stats, means = [], {}
    for label in (0, 1):
        d = df[df.label == label]
        d = d.sample(min(n, len(d)), random_state=seed)
        acc = np.zeros((96, 96, 3))
        for p in d["path"]:
            img = _load_rgb(p, 96)
            acc += img
            mask = img.sum(2) > 40
            px = img[mask] if mask.any() else img.reshape(-1, 3)
            hsv = np.asarray(Image.fromarray(img.astype(np.uint8)).convert("HSV"), dtype=np.float32)[mask]
            stats.append({"label": label, "R": px[:, 0].mean(), "G": px[:, 1].mean(), "B": px[:, 2].mean(),
                          "dark_pixel_frac": float((hsv[:, 2] < 120).mean()) if len(hsv) else 0.0,
                          "min_brightness": float(np.percentile(hsv[:, 2], 2)) if len(hsv) else 0.0})
        means[label] = acc / len(d)
    s = pd.DataFrame(stats)

    fig = plt.figure(figsize=(13, 4.3))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.5, 1.2, 0.8, 0.8])
    a = fig.add_subplot(gs[0])
    pos = np.arange(3)
    for k, label in enumerate((0, 1)):
        d = s[s.label == label]
        bp = a.boxplot([d.R, d.G, d.B], positions=pos + (k - .5) * .35, widths=.3, patch_artist=True,
                       showfliers=False)
        for box in bp["boxes"]:
            box.set_facecolor(COLORS[label])
            box.set_alpha(.7)
    a.set_xticks(pos, ["Red", "Green", "Blue"])
    a.set_title("Mean channel intensity of cell pixels")
    a.plot([], [], color=UNINF, lw=8, label="Uninfected")
    a.plot([], [], color=PARA, lw=8, label="Parasitized")
    a.legend()
    b = fig.add_subplot(gs[1])
    for label in (0, 1):
        b.hist(s[s.label == label].min_brightness, bins=40, alpha=.6, color=COLORS[label], label=C.CLASS_NAMES[label])
    b.set_title("Darkest 2 % of cell pixels\n(stained parasite = darker)")
    b.set_xlabel("HSV value")
    b.legend()
    for k, label in enumerate((0, 1)):
        ax = fig.add_subplot(gs[2 + k])
        ax.imshow(np.clip(means[label], 0, 255).astype(np.uint8))
        ax.set_title(f"Mean {C.CLASS_NAMES[label]} cell", color=COLORS[label])
        ax.axis("off")
        ax.grid(False)
    fig.tight_layout()
    _save(fig, path)
    return s.groupby("label")[["R", "G", "B", "dark_pixel_frac", "min_brightness"]].mean().round(2)


def cells_per_patient(df: pd.DataFrame, path):
    cpp = df.groupby(["patient", "label"]).size().reset_index(name="cells")
    fig, ax = plt.subplots(figsize=(8, 4))
    for label in (0, 1):
        ax.hist(cpp[cpp.label == label].cells, bins=40, alpha=.65, color=COLORS[label], label=C.CLASS_NAMES[label])
    ax.set_xlabel("cells contributed by one patient / slide")
    ax.set_ylabel("patients")
    ax.set_title("Many cells come from the same patient -> split by patient, not by image")
    ax.legend()
    return _save(fig, path)


def split_composition(path):
    s = pd.read_csv(C.SPLIT_DIR / "split_summary.csv")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(s["split"], s["uninfected"], color=UNINF, label="Uninfected")
    ax.barh(s["split"], s["parasitized"], left=s["uninfected"], color=PARA, label="Parasitized")
    for i, r in s.iterrows():
        ax.text(r.images, i, f"  {r.images:,} images | {r.patients} patients | {r.parasitized_pct}% parasitized",
                va="center", fontsize=9)
    ax.set_xlim(0, s.images.max() * 1.75)
    ax.invert_yaxis()
    ax.set_title("Patient-level stratified split (no patient in two splits)")
    ax.legend(loc="lower right")
    return _save(fig, path)


def plot_augmentation(path, image_path: str, img_size: int = 128, n: int = 7):
    """Show one cell and *n* random augmentations (needs TensorFlow)."""
    from .data import _augmenter, load_image_array

    aug = _augmenter(img_size)
    img = load_image_array(image_path, img_size)
    fig, axes = plt.subplots(1, n + 1, figsize=(1.8 * (n + 1), 2.2))
    axes[0].imshow(img.astype(np.uint8))
    axes[0].set_title("original", fontsize=9, fontweight="bold")
    for ax in axes[1:]:
        out = np.clip(np.asarray(aug(img[None], training=True))[0], 0, 255).astype(np.uint8)
        ax.imshow(out)
        ax.set_title("augmented", fontsize=9)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    return _save(fig, path)


def run() -> dict:
    C.ensure_dirs()
    df = pd.read_csv(C.SPLIT_DIR / "index_clean.csv")
    F = C.FIGURES_DIR
    class_balance(df, F / "eda_1_class_balance.png")
    sample_grid(df, F / "eda_2_samples.png")
    size_distribution(df, F / "eda_3_image_sizes.png")
    colour = color_stats(df, F / "eda_4_colour.png")
    cells_per_patient(df, F / "eda_5_cells_per_patient.png")
    if (C.SPLIT_DIR / "split_summary.csv").exists():
        split_composition(F / "eda_6_splits.png")

    eff = (df.width * df.height) ** 0.5
    cpp = df.groupby("patient").size()
    summary = {
        "images": int(len(df)),
        "patients": int(df.patient.nunique()),
        "class_counts": {C.CLASS_NAMES[k]: int(v) for k, v in df.label.value_counts().sort_index().items()},
        "width": {"min": int(df.width.min()), "median": float(df.width.median()), "max": int(df.width.max())},
        "height": {"min": int(df.height.min()), "median": float(df.height.median()), "max": int(df.height.max())},
        "effective_size_median": round(float(eff.median()), 1),
        "cells_per_patient": {"min": int(cpp.min()), "median": float(cpp.median()), "max": int(cpp.max())},
        "colour_by_class": {C.CLASS_NAMES[int(k)]: v for k, v in colour.to_dict(orient="index").items()},
    }
    with open(C.REPORTS_DIR / "eda_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run()
