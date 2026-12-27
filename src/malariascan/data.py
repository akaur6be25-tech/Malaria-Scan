# Data acquisition, cleaning, patient-level splitting and tf.data pipelines
from __future__ import annotations

import argparse
import hashlib
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from . import config as C

IMG_EXTS = {".png", ".jpg", ".jpeg"}
_GROUP_RE = re.compile(r"^(.*?)_?thinf", re.IGNORECASE)


# 1. Download
def _progress(block_num: int, block_size: int, total: int) -> None:
    done = block_num * block_size
    if total > 0:
        pct = min(100, done * 100 / total)
        sys.stdout.write(f"\r  downloading... {pct:5.1f}% ({done / 1e6:,.0f} MB)")
        sys.stdout.flush()


def download(dest: Path | None = None, url: str = C.NIH_URL, force: bool = False) -> Path:
    """Download and extract the NIH malaria cell-image archive."""
    dest = Path(dest or C.RAW_DIR)
    dest.mkdir(parents=True, exist_ok=True)
    existing = find_image_root(dest)
    if existing is not None and not force:
        print(f"Dataset already present at {existing}")
        return existing

    zip_path = dest / "cell_images.zip"
    if not zip_path.exists() or force:
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, zip_path, _progress)
        print()
    print("Extracting...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)
    zip_path.unlink(missing_ok=True)
    root = find_image_root(dest)
    if root is None:
        raise RuntimeError("Could not find Parasitized/ and Uninfected/ folders after extraction")
    print(f"Images ready in {root}")
    return root


def find_image_root(base: Path) -> Path | None:
    """Return the first directory under *base* holding both class folders."""
    base = Path(base)
    if not base.exists():
        return None
    candidates = [base] + sorted(p for p in base.rglob("*") if p.is_dir())
    for d in candidates:
        if all((d / name).is_dir() for name in C.CLASS_FOLDERS):
            n = sum(1 for name in C.CLASS_FOLDERS for f in (d / name).iterdir() if f.suffix.lower() in IMG_EXTS)
            if n > 0:
                return d
    return None


# 2. Index + clean
def patient_id(filename: str) -> str:
    """Extract the slide/patient group code from an NIH filename."""
    stem = Path(filename).name
    m = _GROUP_RE.match(stem)
    if m and m.group(1):
        return m.group(1)
    # Fallback: everything before "_IMG" or the first underscore
    return stem.split("_IMG")[0].split("_")[0]


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def build_index(image_root: Path) -> tuple[pd.DataFrame, dict]:
    """Scan class folders and return a clean dataframe + a cleaning report."""
    rows, report = [], {"non_image_files": 0, "corrupt": 0}
    for cls_name, label in C.CLASS_FOLDERS.items():
        for f in sorted((image_root / cls_name).iterdir()):
            if f.suffix.lower() not in IMG_EXTS:
                report["non_image_files"] += 1
                continue
            try:
                with Image.open(f) as im:
                    w, h = im.size
                    im.verify()
            except Exception:
                report["corrupt"] += 1
                continue
            rows.append({
                "path": str(f.resolve()),
                "filename": f.name,
                "label": label,
                "class_name": cls_name,
                "patient": patient_id(f.name),
                "width": w,
                "height": h,
                "md5": _md5(f),
            })
    df = pd.DataFrame(rows)
    report["scanned"] = int(len(df))

    # label conflicts: same bytes, different labels
    conflict = df.groupby("md5")["label"].nunique()
    conflict_hashes = set(conflict[conflict > 1].index)
    report["label_conflicts_removed"] = int(df["md5"].isin(conflict_hashes).sum())
    df = df[~df["md5"].isin(conflict_hashes)]

    before = len(df)
    df = df.drop_duplicates("md5", keep="first")
    report["exact_duplicates_removed"] = int(before - len(df))
    report["final_images"] = int(len(df))
    report["patients"] = int(df["patient"].nunique())
    report["class_counts"] = {C.CLASS_NAMES[k]: int(v) for k, v in df["label"].value_counts().sort_index().items()}
    return df.reset_index(drop=True), report


# 3. Patient-level stratified split
def patient_split(df: pd.DataFrame, test_frac: float = 0.15, val_frac: float = 0.15,
                  seed: int = C.SEED) -> dict[str, pd.DataFrame]:
    """Split so that no patient appears in more than one subset."""
    def _one_split(frame: pd.DataFrame, frac: float, s: int):
        n_splits = max(2, int(round(1 / frac)))
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=s)
        rest_idx, hold_idx = next(sgkf.split(frame, frame["label"], frame["patient"]))
        return frame.iloc[rest_idx], frame.iloc[hold_idx]

    trainval, test = _one_split(df, test_frac, seed)
    train, val = _one_split(trainval, val_frac / (1 - test_frac), seed + 1)
    splits = {"train": train, "val": val, "test": test}

    # hard guarantee - fail loudly if a patient leaked
    groups = {k: set(v["patient"]) for k, v in splits.items()}
    assert not (groups["train"] & groups["val"]), "patient leak train/val"
    assert not (groups["train"] & groups["test"]), "patient leak train/test"
    assert not (groups["val"] & groups["test"]), "patient leak val/test"
    return {k: v.reset_index(drop=True) for k, v in splits.items()}


def split_summary(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, d in splits.items():
        rows.append({
            "split": name,
            "images": len(d),
            "patients": d["patient"].nunique(),
            "uninfected": int((d["label"] == 0).sum()),
            "parasitized": int((d["label"] == 1).sum()),
            "parasitized_pct": round(100 * d["label"].mean(), 1),
        })
    return pd.DataFrame(rows)


def save_splits(splits: dict[str, pd.DataFrame], out_dir: Path | None = None) -> None:
    out_dir = Path(out_dir or C.SPLIT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, d in splits.items():
        d.to_csv(out_dir / f"{name}.csv", index=False)
    split_summary(splits).to_csv(out_dir / "split_summary.csv", index=False)


def load_split(name: str, split_dir: Path | None = None) -> pd.DataFrame:
    path = Path(split_dir or C.SPLIT_DIR) / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run `python -m malariascan.data prepare` first")
    return pd.read_csv(path)


def prepare(image_root: Path | None = None, seed: int = C.SEED) -> dict:
    import json

    C.ensure_dirs()
    image_root = image_root or find_image_root(C.RAW_DIR)
    if image_root is None:
        raise FileNotFoundError("No dataset found in data/raw - run `python -m malariascan.data download`")
    df, report = build_index(image_root)
    df.to_csv(C.SPLIT_DIR / "index_clean.csv", index=False)
    splits = patient_split(df, seed=seed)
    save_splits(splits)
    report["splits"] = split_summary(splits).to_dict(orient="records")
    with open(C.REPORTS_DIR / "data_cleaning_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "splits"}, indent=2))
    print(split_summary(splits).to_string(index=False))
    return report


# 4. tf.data pipelines (TensorFlow imported lazily)
def _augmenter(img_size: int):
    from tensorflow import keras

    # Cells have no canonical orientation -> flips + any rotation are label-safe.
    return keras.Sequential([
        keras.layers.RandomFlip("horizontal_and_vertical"),
        keras.layers.RandomRotation(0.5, fill_mode="constant"),
        keras.layers.RandomZoom((-0.1, 0.1), fill_mode="constant"),
        keras.layers.RandomBrightness(0.15, value_range=(0, 255)),
        keras.layers.RandomContrast(0.15),
    ], name="augmentation")


def make_dataset(frame: pd.DataFrame, img_size: int, batch_size: int, training: bool,
                 augment: bool = True, seed: int = C.SEED, cache: bool = True):
    """Build a tf.data pipeline yielding (float32 image in [0,255], float32 label)."""
    import tensorflow as tf

    paths = frame["path"].astype(str).values
    labels = frame["label"].astype("float32").values
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    def _load(path, label):
        raw = tf.io.read_file(path)
        img = tf.io.decode_image(raw, channels=3, expand_animations=False)
        img = tf.image.resize(img, (img_size, img_size), antialias=True)
        img = tf.cast(tf.clip_by_value(tf.round(img), 0, 255), tf.uint8)
        return img, label

    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    if cache:
        ds = ds.cache()                       # uint8 cache: ~1.3 GB for all images at 128px
    if training:
        ds = ds.shuffle(min(len(frame), 10_000), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls=tf.data.AUTOTUNE)
    if training and augment:
        aug = _augmenter(img_size)
        ds = ds.map(lambda x, y: (tf.clip_by_value(aug(x, training=True), 0.0, 255.0), y),
                    num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def load_image_array(path: str | Path, img_size: int) -> np.ndarray:
    """Load one image as float32 HxWx3 in [0,255] (used by app, API, Grad-CAM)."""
    with Image.open(path) as im:
        im = im.convert("RGB").resize((img_size, img_size), Image.BILINEAR)
        return np.asarray(im, dtype=np.float32)


def pil_to_array(img: Image.Image, img_size: int) -> np.ndarray:
    img = img.convert("RGB").resize((img_size, img_size), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32)


# CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description="MalariaScan data utilities")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download", help="download + extract the NIH dataset")
    d.add_argument("--force", action="store_true")
    p = sub.add_parser("prepare", help="index, clean, de-duplicate and split")
    p.add_argument("--image-root", type=Path, default=None)
    p.add_argument("--seed", type=int, default=C.SEED)
    args = ap.parse_args(argv)

    if args.cmd == "download":
        try:
            download(force=args.force)
        except Exception as e:  # pragma: no cover - network dependent
            print(f"\nDownload failed: {e}\n"
                  f"Alternative: kaggle datasets download -d {C.KAGGLE_SLUG} -p data/raw --unzip")
            sys.exit(1)
    elif args.cmd == "prepare":
        prepare(args.image_root, args.seed)


if __name__ == "__main__":
    main()
