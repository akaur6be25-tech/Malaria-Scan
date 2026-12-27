# Classical machine-learning baseline (no deep learning)
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier

from . import config as C

FEATURE_SIZE = 64


def cell_features(path: str) -> np.ndarray:
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB").resize((FEATURE_SIZE, FEATURE_SIZE)), dtype=np.float32) / 255.0
        hsv = np.asarray(im.convert("RGB").resize((FEATURE_SIZE, FEATURE_SIZE)).convert("HSV"),
                         dtype=np.float32) / 255.0
    mask = rgb.sum(axis=2) > 0.15                      # ignore black background around the cell
    if mask.sum() < 20:
        mask = np.ones(mask.shape, bool)
    feats = []
    for ch in range(3):
        h, _ = np.histogram(hsv[..., ch][mask], bins=16, range=(0, 1), density=True)
        feats.append(h / 16)
    px = rgb[mask]
    feats.append(px.mean(0))
    feats.append(px.std(0))
    hue, sat, val = hsv[..., 0][mask], hsv[..., 1][mask], hsv[..., 2][mask]
    purple = ((hue > 0.70) | (hue < 0.05)) & (sat > 0.25) & (val < 0.75)
    feats.append(np.array([purple.mean(), (val < 0.45).mean(), val.min(), np.percentile(val, 5)]))
    return np.concatenate(feats).astype(np.float32)


def featurize(frame: pd.DataFrame) -> np.ndarray:
    return np.stack([cell_features(p) for p in frame["path"]])


def run(n_estimators: int = 300) -> dict:
    from .data import load_split
    from .evaluate import report_from_predictions

    train_df, val_df, test_df = load_split("train"), load_split("val"), load_split("test")
    t0 = time.time()
    print("Extracting colour features...")
    Xtr, Xva, Xte = featurize(train_df), featurize(val_df), featurize(test_df)
    clf = RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=2, n_jobs=-1, random_state=C.SEED)
    clf.fit(Xtr, train_df["label"].values)
    val_df["prob"] = clf.predict_proba(Xva)[:, 1]
    test_df["prob"] = clf.predict_proba(Xte)[:, 1]
    secs = time.time() - t0
    out = C.REPORTS_DIR / "baseline_rf"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "train_info.json", "w") as f:
        json.dump({"config": {"model": "baseline_rf", "n_estimators": n_estimators, "features": int(Xtr.shape[1])},
                   "params": {"total": "n/a (random forest)"}, "train_seconds": round(secs, 1)}, f, indent=2)
    return report_from_predictions("baseline_rf", val_df, test_df)


if __name__ == "__main__":
    run()
