# MalariaScan

A convolutional neural network (CNN) that looks at one red blood cell image from a Giemsa-stained thin blood smear and says whether it is infected with malaria (*Plasmodium*). It is built for screening support, so every positive result still needs a microscopist to confirm it.

Team project for EST UCS321, problem statement from Biocon Ltd.

## Results

Test set: 3,913 cells from 29 patients that were never used for training or for choosing settings.

| Model | Accuracy | Sensitivity | Specificity | ROC-AUC |
|---|---|---|---|---|
| Colour features + Random Forest (baseline) | 96.2 % | 94.7 % | 97.7 % | 0.992 |
| Custom CNN (main model) | 95.8 % | 94.0 % | 97.4 % | 0.988 |

Screening mode (CNN, threshold 0.09): sensitivity 97.9 %, specificity 84.2 %, so 40 of 1,931 infected test cells are missed.

Compressed TensorFlow Lite model (int8): 1.2 MB, same accuracy as the original.

Full tables, figures and thresholds are in `reports/`.

## Dataset

NIH / U.S. National Library of Medicine malaria cell images: 27,558 cells from 201 patients. Classes are balanced (13,779 each). The download is about 337 MB and is not stored in this repository.

Splits are made by patient, so no patient appears in more than one of train, validation and test.

## Setup (Windows, VS Code)

Use **Python 3.12**. TensorFlow does not yet support Python 3.14.

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

Select the `.venv` interpreter in VS Code (Ctrl+Shift+P, "Python: Select Interpreter").

## Run

Run everything from the project folder:

```bash
python run_all.py --profile laptop
```

Profiles: `fast` (short smoke test), `laptop` (default, 12 epochs, runs on a CPU), `full` (25 epochs). Steps can be run on their own, for example:

```bash
python run_all.py --steps evaluate gradcam quantize summary
```

Keep the laptop plugged in and set sleep to "Never" during training.

Dashboard:

```bash
python -m streamlit run app/streamlit_app.py
```

Then open http://localhost:8501.

The notebook `notebooks/MalariaScan_Local.ipynb` runs the same steps cell by cell.

## Project layout

| Path | What it does |
|---|---|
| `src/malariascan/config.py` | Paths, dataset URL, training settings |
| `src/malariascan/data.py` | Download, cleaning (corrupt files, duplicates, label conflicts), patient-level split, input pipeline |
| `src/malariascan/eda.py` | Exploratory data analysis figures |
| `src/malariascan/baseline.py` | Colour features + Random Forest baseline |
| `src/malariascan/models.py` | Custom CNN architecture |
| `src/malariascan/train.py` | Training with checkpoints, early stopping and learning-rate reduction |
| `src/malariascan/tune.py` | Grid search over learning rate, dropout and filter count |
| `src/malariascan/metrics.py` | Metrics, thresholds chosen on validation data, bootstrap confidence intervals |
| `src/malariascan/evaluate.py` | Test-set evaluation and results summary |
| `src/malariascan/gradcam.py` | Grad-CAM heat-maps (where the model looks) |
| `src/malariascan/quantize.py` | TensorFlow Lite conversion and benchmarks |
| `src/malariascan/predict.py` | Prediction for single cells |
| `src/malariascan/smear.py` | Whole-smear segmentation and parasitaemia estimate (experimental) |
| `app/streamlit_app.py` | Dashboard: single cell, batch screening, whole smear, model report |
| `run_all.py` | Runs the full pipeline |
| `reports/` | Metrics, figures and summaries from our run |

## Limitations

- Data from one hospital and one staining protocol. Other sites may give different results, so validate locally before any use.
- Labels are cell-level and come from the public dataset; some are known to be noisy.
- The whole-smear analysis is experimental.
- Research prototype only. Not a diagnostic device.

