# Run the whole MalariaScan pipeline on your own computer (Windows, macOS or Linux)
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# name: (custom CNN args, tuning args or None)
PROFILES = {
    "fast": (["--epochs", "8", "--base-filters", "16"], ["--quick"]),
    "laptop": (["--epochs", "12"], ["--quick"]),
    "full": (["--epochs", "25"], []),
}

STEPS = ["download", "prepare", "eda", "baseline", "tune", "train", "evaluate", "gradcam", "quantize", "summary"]

CURRENT_STEP = ""
PROJECT = Path(os.environ.get("MALARIASCAN_ROOT", ROOT))


def tuned_args() -> list[str]:
    """Best settings from the tuning step, as command-line arguments for train."""
    f = PROJECT / "reports" / "tuning" / "best_params.json"
    if not f.exists():
        return []
    best = json.loads(f.read_text())
    print(f"Using tuned hyper-parameters: {best}")
    return [x for k, v in best.items() for x in (f"--{k.replace('_', '-')}", str(v))]


def run(args: list[str], title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}", flush=True)
    t0 = time.time()
    cmd = [sys.executable, "-m", *args]
    result = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    if result.returncode != 0:
        rest = " ".join(STEPS[STEPS.index(CURRENT_STEP):]) if CURRENT_STEP in STEPS else CURRENT_STEP
        print(f"\nStep '{CURRENT_STEP}' failed: {' '.join(args)}\n"
              f"Fix the error above, then continue with:\n"
              f"  python run_all.py --steps {rest}")
        sys.exit(result.returncode)
    print(f"-- done in {(time.time() - t0) / 60:.1f} min")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", choices=list(PROFILES), default="laptop")
    ap.add_argument("--steps", nargs="+", choices=STEPS, default=None, help="run only these steps")
    ap.add_argument("--list", action="store_true", help="list the steps and exit")
    a = ap.parse_args()
    if a.list:
        print("\n".join(STEPS))
        return

    cnn_args, tune_args = PROFILES[a.profile]
    steps = a.steps or [s for s in STEPS if not (s == "tune" and tune_args is None)]
    print(f"Profile: {a.profile} | steps: {' '.join(steps)}")

    t0 = time.time()
    global CURRENT_STEP
    for s in steps:
        CURRENT_STEP = s
        if s == "download":
            run(["malariascan.data", "download"], "DOWNLOAD dataset (337 MB, once)")
        elif s == "prepare":
            run(["malariascan.data", "prepare"], "PREPARE: clean + patient-level split")
        elif s == "eda":
            run(["malariascan.eda"], "EDA figures")
        elif s == "baseline":
            run(["malariascan.baseline"], "BASELINE: colour features + Random Forest (~3 min)")
        elif s == "tune":
            run(["malariascan.tune", *(tune_args or [])], "TUNE: hyper-parameter grid search")
        elif s == "train":
            run(["malariascan.train", "--model", "custom_cnn", "--no-eval", *cnn_args, *tuned_args()], "TRAIN custom CNN")
        elif s == "evaluate":
            run(["malariascan.evaluate", "--model", "custom_cnn"], "EVALUATE custom_cnn")
        elif s == "gradcam":
            run(["malariascan.gradcam", "--model", "custom_cnn"], "GRADCAM heat-maps (custom CNN)")
        elif s == "quantize":
            run(["malariascan.quantize", "--model", "custom_cnn"], "QUANTIZE to TensorFlow Lite")
        elif s == "summary":
            run(["malariascan.evaluate", "--compare"], "SUMMARY: comparison table + results_summary.md")
    print(f"\nAll done in {(time.time() - t0) / 60:.1f} min.")
    print("Results: reports/results_summary.md   Figures: reports/figures/")
    print("Dashboard: streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
