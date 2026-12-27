# Whole-smear analysis: from a microscope photo to a parasitaemia estimate
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def segment_cells(image: np.ndarray, min_rel_area: float = 0.3, max_rel_area: float = 3.0,
                  pad: int = 4) -> list[dict]:
    """Return a list of {"crop": RGB uint8, "box": (x, y, w, h), "area": int} for each cell."""
    rgb = image.astype(np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    # cells are darker than the bright background
    _, fg = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k, iterations=1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k, iterations=2)
    # fill holes (pale cell centres)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(fg)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)

    # watershed to separate touching cells
    dist = cv2.distanceTransform(filled, cv2.DIST_L2, 5)
    if dist.max() == 0:
        return []
    _, peaks = cv2.threshold(dist, 0.5 * dist.max(), 255, cv2.THRESH_BINARY)
    peaks = peaks.astype(np.uint8)
    n, markers = cv2.connectedComponents(peaks)
    markers = markers + 1
    unknown = cv2.subtract(cv2.dilate(filled, k, iterations=3), peaks)
    markers[unknown == 255] = 0
    markers = cv2.watershed(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), markers)

    regions = []
    for lab in range(2, n + 1):
        mask = ((markers == lab) & (filled > 0)).astype(np.uint8)
        area = int(mask.sum())
        if area < 30:
            continue
        x, y, w, h = cv2.boundingRect(mask)
        regions.append((mask, area, (x, y, w, h)))
    if not regions:
        return []
    med = float(np.median([a for _, a, _ in regions]))

    cells = []
    H, W = gray.shape
    for mask, area, (x, y, w, h) in regions:
        if not (min_rel_area * med <= area <= max_rel_area * med):
            continue
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
        crop = rgb[y0:y1, x0:x1].copy()
        m = cv2.dilate(mask, k, iterations=1)[y0:y1, x0:x1]
        crop[m == 0] = 0                       # black background like the NIH crops
        cells.append({"crop": crop, "box": (int(x0), int(y0), int(x1 - x0), int(y1 - y0)), "area": area})
    return cells


def annotate(image: np.ndarray, cells: list[dict], probs, threshold: float) -> np.ndarray:
    out = image.astype(np.uint8).copy()
    for c, p in zip(cells, probs):
        x, y, w, h = c["box"]
        color = (181, 23, 158) if p >= threshold else (42, 157, 143)
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        cv2.putText(out, f"{p:.2f}", (x, max(10, y - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    return out


def severity(parasitemia_pct: float) -> str:
    if parasitemia_pct == 0:
        return "No parasitized cells detected"
    if parasitemia_pct < 2:
        return "Low parasitaemia (<2 %)"
    if parasitemia_pct < 5:
        return "Moderate parasitaemia (2-5 %) - clinical review"
    return "High parasitaemia (>=5 %) - urgent clinical review"


def analyse_smear(image: Image.Image | np.ndarray, predictor, mode: str = "screening") -> dict:
    arr = np.asarray(image.convert("RGB") if isinstance(image, Image.Image) else image)
    cells = segment_cells(arr)
    preds = predictor.predict([c["crop"] for c in cells], mode=mode) if cells else []
    probs = [p.prob_parasitized for p in preds]
    thr = preds[0].threshold if preds else float(predictor.thresholds.get(mode, 0.5))
    n_pos = sum(p >= thr for p in probs)
    pct = 100 * n_pos / len(cells) if cells else 0.0
    return {
        "annotated": annotate(arr, cells, probs, thr),
        "cells": cells,
        "probs": probs,
        "summary": {"cells_detected": len(cells), "parasitized_cells": int(n_pos),
                    "parasitemia_pct": round(pct, 2), "threshold": thr, "assessment": severity(pct)},
    }


def synthetic_smear(n_cells: int = 30, infected_frac: float = 0.2, size: int = 512, seed: int = 0):
    """Generate a toy smear image (used for tests and the dashboard demo)."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), (236, 228, 232), np.uint8)
    centers, labels = [], []
    tries = 0
    while len(centers) < n_cells and tries < 5000:
        tries += 1
        c = rng.integers(30, size - 30, 2)
        if all(np.hypot(*(c - d)) > 50 for d in centers):
            centers.append(c)
    for c in centers:
        r = int(rng.integers(19, 23))
        cv2.circle(img, tuple(int(v) for v in c), r, (205, 140, 150), -1)
        cv2.circle(img, tuple(int(v) for v in c), max(4, r // 3), (215, 160, 168), -1)
        inf = rng.random() < infected_frac
        labels.append(int(inf))
        if inf:
            off = rng.integers(-r // 2, r // 2, 2)
            cv2.circle(img, tuple(int(v) for v in c + off), 4, (90, 30, 120), -1)
    noise = rng.normal(0, 3, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8), labels
