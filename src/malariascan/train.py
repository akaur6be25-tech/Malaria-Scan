# Train a model
from __future__ import annotations

import argparse
import json
import time
from dataclasses import fields

import pandas as pd

from . import config as C
from .config import TrainConfig


def parse_args(argv=None) -> TrainConfig:
    ap = argparse.ArgumentParser(description="Train a MalariaScan CNN")
    defaults = TrainConfig()
    for f in fields(TrainConfig):
        if f.name == "extra":
            continue
        flag = "--" + f.name.replace("_", "-")
        default = getattr(defaults, f.name)
        if isinstance(default, bool):
            ap.add_argument(flag, type=lambda s: s.lower() in {"1", "true", "yes"}, default=default)
        else:
            ap.add_argument(flag, type=type(default), default=default)
    ap.add_argument("--no-eval", action="store_true", help="skip test-set evaluation after training")
    args = ap.parse_args(argv)
    cfg = TrainConfig(**{f.name: getattr(args, f.name) for f in fields(TrainConfig) if f.name != "extra"})
    cfg.extra["run_eval"] = not args.no_eval
    return cfg


def _callbacks(cfg: TrainConfig, ckpt_path, log_path, append=False):
    from tensorflow import keras

    return [
        keras.callbacks.ModelCheckpoint(str(ckpt_path), monitor="val_auc", mode="max", save_best_only=True, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=cfg.patience,
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7, verbose=1),
        keras.callbacks.CSVLogger(str(log_path), append=append),
    ]


def train(cfg: TrainConfig) -> dict:
    from tensorflow import keras

    from .data import load_split, make_dataset
    from .models import build_model, compile_model, count_params
    from .plots import plot_training_curves

    C.ensure_dirs()
    keras.utils.set_random_seed(cfg.seed)
    out_dir = C.REPORTS_DIR / cfg.model
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = C.MODELS_DIR / f"{cfg.model}.keras"
    log1 = out_dir / "history_stage1.csv"

    train_df, val_df = load_split("train"), load_split("val")
    train_ds = make_dataset(train_df, cfg.img_size, cfg.batch_size, training=True, augment=cfg.augment, seed=cfg.seed)
    val_ds = make_dataset(val_df, cfg.img_size, cfg.batch_size, training=False)

    model = compile_model(build_model(cfg), cfg.learning_rate)
    with open(out_dir / "model_summary.txt", "w", encoding="utf-8") as f:
        model.summary(expand_nested=True, print_fn=lambda s, **k: f.write(s + "\n"))
    params = count_params(model)
    print(f"Model {cfg.model}: {params}")

    t0 = time.time()
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=cfg.epochs,
                   callbacks=_callbacks(cfg, ckpt, log1), verbose=2)
    hist = pd.DataFrame(h1.history)
    hist["stage"] = 1

    train_seconds = time.time() - t0
    model.save(ckpt)  # EarlyStopping restored the best weights
    hist.insert(0, "epoch", range(1, len(hist) + 1))
    hist.to_csv(out_dir / "history.csv", index=False)
    plot_training_curves(hist, cfg.model, C.FIGURES_DIR / f"{cfg.model}_training_curves.png")

    best = hist.loc[hist["val_auc"].idxmax()]
    info = {
        "config": cfg.to_dict(),
        "params": params,
        "epochs_run": int(len(hist)),
        "best_epoch": int(best["epoch"]),
        "best_val": {k.replace("val_", ""): round(float(best[k]), 4) for k in hist.columns if k.startswith("val_")},
        "train_seconds": round(train_seconds, 1),
        "model_path": str(ckpt),
        "model_size_mb": round(ckpt.stat().st_size / 1e6, 2),
    }
    with open(out_dir / "train_info.json", "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info["best_val"], indent=2))

    if cfg.extra.get("run_eval", True):
        from .evaluate import evaluate_model
        evaluate_model(cfg.model)
    return info


def main(argv=None):
    train(parse_args(argv))


if __name__ == "__main__":
    main()
