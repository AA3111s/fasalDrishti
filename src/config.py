"""FasalDrishti — project-wide configuration.

Central configuration for the Sehore-district crop-health monitoring pipeline.
Covers study area geometry, satellite collection IDs, study periods,
vegetation index bands, model hyperparameter defaults, and file paths.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Project root (resolved relative to this file)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Study-area bounds — Sehore district, Madhya Pradesh
# ---------------------------------------------------------------------------
SEHORE_BOUNDS: Dict[str, float] = {
    "min_lon": 76.60,
    "max_lon": 77.75,
    "min_lat": 22.75,
    "max_lat": 23.60,
}

SEHORE_BLOCKS: List[str] = [
    "Sehore",
    "Ashta",
    "Ichhawar",
    "Budhni",
    "Nasrullaganj",
]

# ---------------------------------------------------------------------------
# Sentinel collection IDs (Google Earth Engine)
# ---------------------------------------------------------------------------
SENTINEL1_COLLECTION: str = "COPERNICUS/S1_GRD"
SENTINEL2_COLLECTION: str = "COPERNICUS/S2_SR_HARMONIZED"

# ---------------------------------------------------------------------------
# Study periods — Kharif season (June → November) for 2021-2023
# ---------------------------------------------------------------------------
@dataclass
class SeasonWindow:
    """A single Kharif growing-season window."""
    year: int
    start: str  # ISO date
    end: str    # ISO date

KHARIF_SEASONS: List[SeasonWindow] = [
    SeasonWindow(year=2021, start="2021-06-01", end="2021-11-30"),
    SeasonWindow(year=2022, start="2022-06-01", end="2022-11-30"),
    SeasonWindow(year=2023, start="2023-06-01", end="2023-11-30"),
]

# ---------------------------------------------------------------------------
# Vegetation / spectral index band names
# ---------------------------------------------------------------------------
VEGETATION_INDICES: List[str] = [
    "NDVI",   # Normalised Difference Vegetation Index
    "EVI",    # Enhanced Vegetation Index
    "LSWI",   # Land Surface Water Index
    "SAVI",   # Soil-Adjusted Vegetation Index
    "NDWI",   # Normalised Difference Water Index
    "NDBI",   # Normalised Difference Built-up Index
]

# Sentinel-2 band aliases used for index computation
S2_BANDS: Dict[str, str] = {
    "blue":  "B2",
    "green": "B3",
    "red":   "B4",
    "nir":   "B8",
    "swir1": "B11",
    "swir2": "B12",
}

# SAR polarisations of interest
SAR_POLARISATIONS: List[str] = ["VV", "VH"]

# ---------------------------------------------------------------------------
# Model hyperparameter defaults
# ---------------------------------------------------------------------------
@dataclass
class XGBDefaults:
    n_estimators: int = 300
    max_depth: int = 6
    learning_rate: float = 0.1
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    objective: str = "binary:logistic"
    eval_metric: str = "logloss"

@dataclass
class LSTMDefaults:
    hidden_size: int = 128
    num_layers: int = 2
    dropout: float = 0.2
    learning_rate: float = 1e-3
    batch_size: int = 64
    epochs: int = 50

@dataclass
class AnomalyDefaults:
    """Defaults for anomaly detection (Isolation Forest / z-score)."""
    contamination: float = 0.05
    z_threshold: float = 2.0
    min_cluster_size: int = 50

MODEL_DEFAULTS = {
    "xgboost": XGBDefaults(),
    "lstm": LSTMDefaults(),
    "anomaly": AnomalyDefaults(),
}

# ---------------------------------------------------------------------------
# File / directory paths
# ---------------------------------------------------------------------------
@dataclass
class Paths:
    root: Path = PROJECT_ROOT
    data_raw: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "raw")
    data_interim: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "interim")
    ground_truth: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "ground_truth")
    reports: Path = field(default_factory=lambda: PROJECT_ROOT / "reports")
    experiments: Path = field(default_factory=lambda: PROJECT_ROOT / "experiments")
    notebooks: Path = field(default_factory=lambda: PROJECT_ROOT / "notebooks")
    models_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "experiments" / "models")
    mlflow_tracking: Path = field(default_factory=lambda: PROJECT_ROOT / "experiments" / "mlruns")

PATHS = Paths()

# ---------------------------------------------------------------------------
# API / server defaults
# ---------------------------------------------------------------------------
API_HOST: str = "0.0.0.0"
API_PORT: int = 8000
DATABASE_URL: str = "postgresql://fasaldrishti:fasaldrishti@localhost:5432/fasaldrishti"

# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------
RANDOM_SEED: int = 42
CRS_EPSG: int = 4326  # WGS-84
TARGET_RESOLUTION_M: int = 10  # Sentinel-2 native 10 m
