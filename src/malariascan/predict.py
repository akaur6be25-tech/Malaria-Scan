# Inference utilities shared by the dashboard and the command line
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from . import config as C

RISK_BANDS = [(0.0, 0.2, "Very likely uninfected"), (0.2, 0.5, "Probably uninfected - low confidence"),
              (0.5, 0.8, "Probably parasitized - review"), (0.8, 1.01, "Very likely parasitized")]


@dataclass
class Prediction:
    prob_parasitized: float
    label: str
    threshold: float
    confidence: float
    band: str

    def to_dict(self):
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def default_model_path() -> Path | None:
    """Best available model: Keras custom CNN, else any TFLite file."""
    for p in [C.MODELS_DIR / "custom_cnn.keras",
              C.MODELS_DIR / "tflite" / "custom_cnn_int8.tflite", *sorted((C.MODELS_DIR / "tflite").glob("*.tflite"))]:
        if p.exists():
            return p
    return None


def load_thresholds(model_key: str) -> dict:
    f = C.REPORTS_DIR / model_key / "metrics.json"
    if f.exists():
        return json.load(open(f))["thresholds_chosen_on_validation"]
    return {"default": 0.5, "youden": 0.5, "screening": 0.5}


class Predictor:
    def __init__(self, model_path: str | Path | None = None, img_size: int | None = None):
        self.path = Path(model_path) if model_path else default_model_path()
        if self.path is None or not self.path.exists():
            raise FileNotFoundError("No trained model found in models/ - train one first (see README).")
        self.kind = "tflite" if self.path.suffix == ".tflite" else "keras"
        self.key = self.path.stem.replace("_fp32", "").replace("_fp16", "").replace("_dynamic", "").replace("_int8", "")
        if self.kind == "keras":
            from tensorflow import keras
            self.model = keras.models.load_model(self.path)
            self.img_size = img_size or int(self.model.input_shape[1])
        else:
            from .quantize import get_interpreter
            self.model = get_interpreter(self.path)
            self.img_size = img_size or int(self.model.get_input_details()[0]["shape"][1])
        self.thresholds = load_thresholds(self.key)

    @property
    def supports_gradcam(self) -> bool:
        return self.kind == "keras"

    def preprocess(self, img: Image.Image | np.ndarray | str | Path) -> np.ndarray:
        if isinstance(img, (str, Path)):
            img = Image.open(img)
        if isinstance(img, np.ndarray):
            img = Image.fromarray(img.astype(np.uint8))
        img = img.convert("RGB").resize((self.img_size, self.img_size), Image.BILINEAR)
        return np.asarray(img, dtype=np.float32)

    def predict_arrays(self, arrays: np.ndarray) -> np.ndarray:
        if len(arrays) == 0:
            return np.zeros(0, dtype=np.float32)
        if self.kind == "keras":
            return self.model.predict(arrays, batch_size=64, verbose=0).ravel()
        from .quantize import tflite_predict
        return tflite_predict(self.model, arrays)

    def predict(self, images, mode: str = "default") -> list[Prediction]:
        t = float(self.thresholds.get(mode, 0.5))
        arrays = np.stack([self.preprocess(i) for i in images]) if len(images) else np.zeros((0,))
        probs = self.predict_arrays(arrays)
        out = []
        for p in probs:
            p = float(p)
            band = next(b for lo, hi, b in RISK_BANDS if lo <= p < hi)
            out.append(Prediction(p, "Parasitized" if p >= t else "Uninfected", t, max(p, 1 - p), band))
        return out

    def explain(self, image) -> tuple[np.ndarray, np.ndarray, float]:
        """Return (resized image, Grad-CAM overlay, probability). Keras models only."""
        from .gradcam import gradcam, overlay
        arr = self.preprocess(image)
        heat, p = gradcam(self.model, arr)
        return arr.astype(np.uint8), overlay(arr, heat), p


def main(argv=None):
    ap = argparse.ArgumentParser(description="Classify cell images or a whole smear")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model", default=None)
    ap.add_argument("--mode", default="default", choices=["default", "youden", "screening"])
    ap.add_argument("--smear", action="store_true", help="treat inputs as whole thin-smear photos")
    args = ap.parse_args(argv)
    pred = Predictor(args.model)
    if args.smear:
        from .smear import analyse_smear
        for p in args.images:
            res = analyse_smear(Image.open(p), pred, mode=args.mode)
            print(json.dumps({"image": p, **res["summary"]}, indent=2))
    else:
        for p, r in zip(args.images, pred.predict(args.images, args.mode)):
            print(json.dumps({"image": p, **r.to_dict()}))


if __name__ == "__main__":
    main()
