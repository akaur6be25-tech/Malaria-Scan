# Hyper-parameter search for the custom CNN (grid search on the validation set)
from __future__ import annotations

import argparse
import itertools
import json
import time

import pandas as pd

from . import config as C
from .config import TrainConfig

DEFAULT_GRID = {
    "learning_rate": [1e-3, 3e-4],
    "dropout": [0.3, 0.5],
    "base_filters": [16, 32],
}

# smaller grid for laptops (CPU): 4 runs, narrow network, short runs
QUICK_GRID = {
    "learning_rate": [1e-3, 3e-4],
    "dropout": [0.3, 0.5],
    "base_filters": [16],
}


def run_grid(grid: dict = DEFAULT_GRID, epochs: int = 4, subset: float = 0.4, img_size: int = 128) -> pd.DataFrame:
    import tensorflow as tf
    from tensorflow import keras

    from .data import load_split, make_dataset
    from .models import build_model, compile_model, count_params
    from .plots import plot_tuning

    out_dir = C.REPORTS_DIR / "tuning"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df = load_split("train"), load_split("val")
    if subset < 1.0:
        train_df = train_df.groupby("label", group_keys=False).sample(frac=subset, random_state=C.SEED)
    train_ds = make_dataset(train_df, img_size, 64, training=True)
    val_ds = make_dataset(val_df, img_size, 64, training=False)

    keys = list(grid)
    rows = []
    combos = list(itertools.product(*(grid[k] for k in keys)))
    for i, values in enumerate(combos, 1):
        params = dict(zip(keys, values))
        print(f"\n[{i}/{len(combos)}] {params}")
        cfg = TrainConfig(model="custom_cnn", img_size=img_size, **params)
        keras.backend.clear_session()
        keras.utils.set_random_seed(C.SEED)
        model = compile_model(build_model(cfg), cfg.learning_rate)
        t0 = time.time()
        h = model.fit(train_ds, validation_data=val_ds, epochs=epochs, verbose=2)
        best = max(range(epochs), key=lambda e: h.history["val_auc"][e])
        rows.append({**params,
                     "val_auc": round(h.history["val_auc"][best], 4),
                     "val_accuracy": round(h.history["val_accuracy"][best], 4),
                     "val_recall": round(h.history["val_recall"][best], 4),
                     "val_loss": round(h.history["val_loss"][best], 4),
                     "params": count_params(model)["total"],
                     "seconds": round(time.time() - t0, 1)})
        del model
        tf.keras.backend.clear_session()

    res = pd.DataFrame(rows).sort_values(["val_auc", "val_loss"], ascending=[False, True]).reset_index(drop=True)
    res.to_csv(out_dir / "tuning_results.csv", index=False)
    # only keep settings that were actually searched (more than one value)
    best = {k: res.loc[0, k].item() if hasattr(res.loc[0, k], "item") else res.loc[0, k]
            for k in keys if len(grid[k]) > 1}
    with open(out_dir / "best_params.json", "w") as f:
        json.dump(best, f, indent=2)
    plot_tuning(res, C.FIGURES_DIR / "tuning_results.png")
    print("\nTuning results (best first):\n", res.to_string(index=False))
    print("\nBest:", best)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="Grid search for the custom CNN")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--subset", type=float, default=0.4, help="fraction of training data per run")
    ap.add_argument("--quick", action="store_true", help="small grid for CPU (about 5-10 min)")
    args = ap.parse_args(argv)
    if args.quick:
        run_grid(QUICK_GRID, epochs=3, subset=0.2)
    else:
        run_grid(epochs=args.epochs, subset=args.subset)


if __name__ == "__main__":
    main()
