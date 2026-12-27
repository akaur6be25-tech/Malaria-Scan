# Central configuration for MalariaScan
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

# Paths
ROOT = Path(os.environ.get("MALARIASCAN_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"                 # extracted NIH images live here
SPLIT_DIR = DATA_DIR / "splits"            # train/val/test CSVs
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Dataset
NIH_URL = "https://data.lhncbc.nlm.nih.gov/public/Malaria/cell_images.zip"
KAGGLE_SLUG = "iarunava/cell-images-for-detecting-malaria"

# Folder names in the NIH archive -> integer label.
CLASS_FOLDERS = {"Uninfected": 0, "Parasitized": 1}
CLASS_NAMES = ["Uninfected", "Parasitized"]

SEED = 42


@dataclass
class TrainConfig:
    """Hyper-parameters for one training run (overridable from the CLI)."""

    model: str = "custom_cnn"
    img_size: int = 128                 # cells are ~130x130 px on average
    batch_size: int = 64
    epochs: int = 25
    learning_rate: float = 1e-3
    dropout: float = 0.4
    base_filters: int = 32              # custom CNN width
    l2: float = 1e-4                    # weight decay for custom CNN
    augment: bool = True
    patience: int = 5
    seed: int = SEED
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def ensure_dirs() -> None:
    for d in (RAW_DIR, SPLIT_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
