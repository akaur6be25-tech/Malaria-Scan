# Explainable AI: Grad-CAM heat-maps
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import config as C


def gradcam(model, image: np.ndarray) -> tuple[np.ndarray, float]:
    """Return (heatmap HxW in [0,1], P(parasitized)) for one RGB image in [0,255]."""
    import tensorflow as tf

    features = model.get_layer("features")
    head = model.get_layer("head")
    x = tf.convert_to_tensor(image[None, ...], dtype=tf.float32)
    with tf.GradientTape() as tape:
        fmap = features(x, training=False)
        tape.watch(fmap)
        prob = head(fmap, training=False)[:, 0]
    grads = tape.gradient(prob, fmap)[0]                 # h x w x c
    weights = tf.reduce_mean(grads, axis=(0, 1))          # c
    cam = tf.nn.relu(tf.reduce_sum(fmap[0] * weights, axis=-1)).numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    cam = tf.image.resize(cam[..., None], image.shape[:2], method="bicubic").numpy()[..., 0]
    return np.clip(cam, 0, 1), float(prob.numpy()[0])


def overlay(image: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a jet-coloured heat-map onto the image; returns uint8 RGB."""
    import matplotlib

    cmap = matplotlib.colormaps["jet"]
    colored = cmap(heat)[..., :3] * 255
    out = (1 - alpha) * image + alpha * colored
    return np.clip(out, 0, 255).astype(np.uint8)


def gallery(name: str, per_group: int = 4) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from tensorflow import keras

    from .data import load_image_array
    from .evaluate import _img_size

    model = keras.models.load_model(C.MODELS_DIR / f"{name}.keras")
    size = _img_size(name)
    preds = pd.read_csv(C.REPORTS_DIR / name / "test_predictions.csv")
    groups = {
        "True positive\n(infected, caught)": preds[(preds.label == 1) & (preds.prob >= .5)].nlargest(per_group, "prob"),
        "True negative\n(healthy, cleared)": preds[(preds.label == 0) & (preds.prob < .5)].nsmallest(per_group, "prob"),
        "False negative\n(infected, missed)": preds[(preds.label == 1) & (preds.prob < .5)].nsmallest(per_group, "prob"),
        "False positive\n(healthy, flagged)": preds[(preds.label == 0) & (preds.prob >= .5)].nlargest(per_group, "prob"),
    }
    fig, axes = plt.subplots(len(groups) * 2, per_group, figsize=(2.1 * per_group, 2.2 * 2 * len(groups)))
    for g, (title, rows) in enumerate(groups.items()):
        for j in range(per_group):
            a_img, a_cam = axes[2 * g, j], axes[2 * g + 1, j]
            a_img.axis("off")
            a_cam.axis("off")
            if j >= len(rows):
                continue
            path = rows.iloc[j]["path"]
            img = load_image_array(path, size)
            heat, p = gradcam(model, img)
            a_img.imshow(img.astype(np.uint8))
            a_cam.imshow(overlay(img, heat))
            a_img.set_title(f"p={p:.2f}", fontsize=8)
            if j == 0:
                a_img.text(-0.15, 0.5, title, transform=a_img.transAxes, ha="right", va="center", fontsize=9,
                           fontweight="bold")
    fig.suptitle(f"Grad-CAM - where {name} looks (top: cell, bottom: heat-map)", fontweight="bold")
    fig.tight_layout()
    out = C.FIGURES_DIR / f"{name}_gradcam.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")
    return str(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Grad-CAM gallery")
    ap.add_argument("--model", default="custom_cnn", choices=["custom_cnn"])
    ap.add_argument("--per-group", type=int, default=4)
    args = ap.parse_args(argv)
    gallery(args.model, args.per_group)


if __name__ == "__main__":
    main()
