# Evaluate trained models on the held-out (patient-level) test split
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import plots
from .metrics import bootstrap_ci, choose_threshold, compute_metrics, per_patient_metrics

PRETTY = {"custom_cnn": "Custom CNN", "baseline_rf": "Baseline: colour features + RF"}


def predict_frame(model, frame: pd.DataFrame, img_size: int, batch_size: int = 128) -> np.ndarray:
    from .data import make_dataset

    ds = make_dataset(frame, img_size, batch_size, training=False, cache=False)
    return model.predict(ds, verbose=0).ravel()


def _img_size(name: str) -> int:
    info = C.REPORTS_DIR / name / "train_info.json"
    if info.exists():
        return json.load(open(info))["config"]["img_size"]
    return 128


def report_from_predictions(name: str, val_df: pd.DataFrame, test_df: pd.DataFrame, extra: dict | None = None) -> dict:
    """Compute metrics + figures from dataframes that already contain a ``prob`` column."""
    out_dir = C.REPORTS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    fig = C.FIGURES_DIR
    title = PRETTY.get(name, name)

    thr = choose_threshold(val_df["label"], val_df["prob"], min_recall=0.98)
    y, p = test_df["label"].values, test_df["prob"].values
    results = {
        "model": name,
        "display_name": title,
        "thresholds_chosen_on_validation": thr,
        "validation": compute_metrics(val_df["label"], val_df["prob"], 0.5),
        "test": {k: compute_metrics(y, p, t) for k, t in thr.items() if k != "screening_min_recall"},
        "test_ci95_at_0.5": bootstrap_ci(y, p, 0.5, n_boot=500),
    }
    pp = per_patient_metrics(test_df, 0.5)
    results["patient_level"] = {
        "patients": int(len(pp)),
        "mean_abs_error_parasitemia_pct_points": round(float(pp["abs_error_pct_points"].mean()), 2),
        "mean_patient_accuracy": round(float(pp["accuracy"].mean()), 4),
    }
    if extra:
        results.update(extra)

    test_df.to_csv(out_dir / "test_predictions.csv", index=False)
    val_df.to_csv(out_dir / "val_predictions.csv", index=False)
    pp.to_csv(out_dir / "per_patient.csv", index=False)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    plots.plot_confusion(results["test"]["default"], fig / f"{name}_confusion.png", f"{title} - test set")
    plots.plot_confusion(results["test"]["screening"], fig / f"{name}_confusion_screening.png",
                         f"{title} - screening threshold")
    plots.plot_roc_pr(y, p, fig / f"{name}_roc_pr.png", f"{title} - test set", thr)
    plots.plot_threshold_tradeoff(y, p, fig / f"{name}_threshold.png", f"{title} - choosing the operating point", thr)
    plots.plot_calibration(y, p, fig / f"{name}_calibration.png", f"{title} - calibration")
    plots.plot_misclassified(test_df, 0.5, fig / f"{name}_errors.png")
    plots.plot_patient_parasitemia(pp, fig / f"{name}_parasitemia.png", f"{title} - per patient")

    d = results["test"]["default"]
    print(f"\n{title} | test @0.5  acc={d['accuracy']:.4f}  sens={d['recall_sensitivity']:.4f}  "
          f"spec={d['specificity']:.4f}  f1={d['f1']:.4f}  auc={d['roc_auc']:.4f}")
    s = results["test"]["screening"]
    print(f"{title} | test @screening({s['threshold']:.3f})  sens={s['recall_sensitivity']:.4f}  "
          f"spec={s['specificity']:.4f}  missed infected cells={s['fn']}")
    return results


def evaluate_model(name: str) -> dict:
    from tensorflow import keras

    from .data import load_split

    model = keras.models.load_model(C.MODELS_DIR / f"{name}.keras")
    size = _img_size(name)
    val_df, test_df = load_split("val"), load_split("test")
    val_df["prob"] = predict_frame(model, val_df, size)
    test_df["prob"] = predict_frame(model, test_df, size)
    return report_from_predictions(name, val_df, test_df)


def comparison_table() -> pd.DataFrame:
    rows = []
    for mfile in sorted(C.REPORTS_DIR.glob("*/metrics.json")):
        m = json.load(open(mfile))
        d = m["test"]["default"]
        info_f = mfile.parent / "train_info.json"
        info = json.load(open(info_f)) if info_f.exists() else {}
        rows.append({
            "model": m.get("display_name", m["model"]),
            "key": m["model"],
            **{k: d[k] for k in ("accuracy", "precision", "recall_sensitivity", "specificity", "f1", "roc_auc",
                                 "pr_auc", "mcc", "fn", "fp")},
            "screening_sensitivity": m["test"]["screening"]["recall_sensitivity"],
            "screening_specificity": m["test"]["screening"]["specificity"],
            "params": info.get("params", {}).get("total", m.get("params", "")),
            "size_mb": info.get("model_size_mb", m.get("size_mb", "")),
            "train_min": round(info["train_seconds"] / 60, 1) if "train_seconds" in info else "",
        })
    order = {"baseline_rf": 0, "custom_cnn": 1}
    return pd.DataFrame(rows).sort_values("key", key=lambda s: s.map(lambda k: order.get(k, 9))).reset_index(drop=True)


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r.values) + " |")
    return "\n".join(lines)


def write_summary() -> Path:
    """Collect every result into reports/results_summary.md (paste-ready for the report/slides)."""
    R = C.REPORTS_DIR
    parts = ["# MalariaScan - results summary\n", "_Auto-generated by `python -m malariascan.evaluate --compare`._\n"]

    cr = R / "data_cleaning_report.json"
    if cr.exists():
        c = json.load(open(cr))
        parts.append("## Data\n")
        parts.append(f"- Images after cleaning: **{c['final_images']:,}** from **{c['patients']}** patients/slides")
        parts.append(f"- Class counts: {c['class_counts']}")
        parts.append(f"- Removed: {c['exact_duplicates_removed']} exact duplicates, {c['label_conflicts_removed']} "
                     f"label-conflict images, {c['corrupt']} corrupt files, {c['non_image_files']} non-image files\n")
        parts.append(_md_table(pd.DataFrame(c["splits"])) + "\n")

    tb = R / "tuning" / "tuning_results.csv"
    if tb.exists():
        t = pd.read_csv(tb)
        parts.append("## Hyper-parameter search (custom CNN)\n")
        parts.append(_md_table(t) + "\n")

    table = comparison_table()
    if len(table):
        table.drop(columns=["key"]).to_csv(R / "model_comparison.csv", index=False)
        plots.plot_model_comparison(table, C.FIGURES_DIR / "model_comparison.png")
        parts.append("## Test-set results (threshold 0.5)\n")
        parts.append(_md_table(table.drop(columns=["key"])) + "\n")
        for mfile in sorted(R.glob("*/metrics.json")):
            m = json.load(open(mfile))
            parts.append(f"### {m.get('display_name', m['model'])}\n")
            parts.append(f"- Thresholds (chosen on validation): `{m['thresholds_chosen_on_validation']}`")
            parts.append(f"- 95% bootstrap CI @0.5: `{m['test_ci95_at_0.5']}`")
            s = m["test"]["screening"]
            parts.append(f"- Screening mode: sensitivity {s['recall_sensitivity']:.4f}, specificity "
                         f"{s['specificity']:.4f}, missed infected cells {s['fn']} of {s['fn'] + s['tp']}")
            parts.append(f"- Patient level: `{m['patient_level']}`\n")

    q = R / "quantization" / "quantization.csv"
    if q.exists():
        parts.append("## Model optimisation (TensorFlow Lite)\n")
        parts.append(_md_table(pd.read_csv(q)) + "\n")

    figs = sorted(p.name for p in C.FIGURES_DIR.glob("*.png"))
    parts.append("## Figures\n")
    parts += [f"- `reports/figures/{f}`" for f in figs]
    out = R / "results_summary.md"
    out.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate MalariaScan models")
    ap.add_argument("--model", choices=["custom_cnn"], action="append")
    ap.add_argument("--compare", action="store_true", help="build comparison table and results_summary.md")
    args = ap.parse_args(argv)
    for m in args.model or []:
        evaluate_model(m)
    if args.compare or not args.model:
        write_summary()


if __name__ == "__main__":
    main()
