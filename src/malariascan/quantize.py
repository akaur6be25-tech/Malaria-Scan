# Model optimisation: post-training quantization to TensorFlow Lite
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .metrics import compute_metrics


def get_interpreter(path: str | Path):
    try:  # TF >= 2.20 recommends the standalone LiteRT runtime
        from ai_edge_litert.interpreter import Interpreter
    except Exception:  # pragma: no cover
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter
    interp = Interpreter(model_path=str(path))
    interp.allocate_tensors()
    return interp


def tflite_predict(interp, images: np.ndarray) -> np.ndarray:
    """Run a TFLite model image-by-image (float32 input in [0,255])."""
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    probs = np.empty(len(images), dtype=np.float32)
    for i, img in enumerate(images):
        x = img[None, ...].astype(np.float32)
        if inp["dtype"] != np.float32:              # quantized input tensor
            scale, zero = inp["quantization"]
            x = np.round(x / scale + zero).astype(inp["dtype"])
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        y = interp.get_tensor(out["index"]).astype(np.float32)
        if out["dtype"] != np.float32:
            scale, zero = out["quantization"]
            y = (y - zero) * scale
        probs[i] = float(y.ravel()[0])
    return probs


def _latency_ms(fn, images: np.ndarray, n: int = 200) -> float:
    for img in images[:10]:
        fn(img)
    t0 = time.perf_counter()
    for img in images[:n]:
        fn(img)
    return (time.perf_counter() - t0) / min(n, len(images)) * 1000


def convert_all(name: str, calib_images: np.ndarray) -> dict[str, Path]:
    import tensorflow as tf
    from tensorflow import keras

    out_dir = C.MODELS_DIR / "tflite"
    out_dir.mkdir(parents=True, exist_ok=True)
    model = keras.models.load_model(C.MODELS_DIR / f"{name}.keras")
    saved = C.MODELS_DIR / f"{name}_savedmodel"
    model.export(str(saved))                       # Keras 3 -> TF SavedModel

    def rep_data():
        for img in calib_images:
            yield [img[None, ...].astype(np.float32)]

    variants = {}
    for variant in ("fp32", "fp16", "dynamic", "int8"):
        conv = tf.lite.TFLiteConverter.from_saved_model(str(saved))
        if variant == "fp16":
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
            conv.target_spec.supported_types = [tf.float16]
        elif variant == "dynamic":
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
        elif variant == "int8":
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
            conv.representative_dataset = rep_data
            conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            # keep float32 input/output so the app/API code stays the same
        path = out_dir / f"{name}_{variant}.tflite"
        path.write_bytes(conv.convert())
        variants[variant] = path
        print(f"  {variant:8s} -> {path.name}  {path.stat().st_size / 1e6:.2f} MB")
    return variants


def run(name: str, n_calib: int = 300, max_test: int | None = None) -> pd.DataFrame:
    from tensorflow import keras

    from .data import load_image_array, load_split
    from .evaluate import _img_size

    size = _img_size(name)
    train_df, test_df = load_split("train"), load_split("test")
    if max_test:
        test_df = test_df.sample(n=min(max_test, len(test_df)), random_state=C.SEED)
    calib = np.stack([load_image_array(p, size) for p in train_df.sample(n_calib, random_state=C.SEED)["path"]])
    print(f"Loading {len(test_df)} test images...")
    test_imgs = np.stack([load_image_array(p, size) for p in test_df["path"]])
    y = test_df["label"].values

    print("Converting...")
    variants = convert_all(name, calib)

    rows = []
    keras_model = keras.models.load_model(C.MODELS_DIR / f"{name}.keras")
    kp = keras_model.predict(test_imgs, batch_size=128, verbose=0).ravel()
    m = compute_metrics(y, kp)
    lat = _latency_ms(lambda im: keras_model(im[None, ...], training=False), test_imgs)
    rows.append({"variant": "keras (original)", "size_mb": (C.MODELS_DIR / f"{name}.keras").stat().st_size / 1e6,
                 "latency_ms": lat, **{k: m[k] for k in ("accuracy", "recall_sensitivity", "specificity", "roc_auc")},
                 "agreement_with_keras": 1.0})
    for variant, path in variants.items():
        interp = get_interpreter(path)
        probs = tflite_predict(interp, test_imgs)
        m = compute_metrics(y, probs)
        lat = _latency_ms(lambda im, _i=interp: tflite_predict(_i, im[None, ...]), test_imgs)
        rows.append({"variant": f"tflite {variant}", "size_mb": path.stat().st_size / 1e6, "latency_ms": lat,
                     **{k: m[k] for k in ("accuracy", "recall_sensitivity", "specificity", "roc_auc")},
                     "agreement_with_keras": float(((probs >= .5) == (kp >= .5)).mean())})
        print(f"  {variant:8s} acc={m['accuracy']:.4f}  latency={lat:.2f} ms")

    df = pd.DataFrame(rows).round(4)
    out = C.REPORTS_DIR / "quantization"
    out.mkdir(parents=True, exist_ok=True)
    df.insert(0, "model", name)
    df.to_csv(out / "quantization.csv", index=False)
    with open(out / "quantization.json", "w") as f:
        json.dump(df.to_dict(orient="records"), f, indent=2)
    from .plots import plot_quantization
    plot_quantization(df, C.FIGURES_DIR / "quantization.png")
    print(df.to_string(index=False))
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description="Quantize a trained model to TFLite and benchmark it")
    ap.add_argument("--model", default="custom_cnn", choices=["custom_cnn"])
    ap.add_argument("--max-test", type=int, default=None, help="evaluate on a random subset for speed")
    args = ap.parse_args(argv)
    run(args.model, max_test=args.max_test)


if __name__ == "__main__":
    main()
