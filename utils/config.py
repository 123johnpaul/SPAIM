import os
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "datasets"
SAVED_MODEL_DIR = ROOT_DIR / "saved_models"
MPLCONFIG_DIR = ROOT_DIR / ".matplotlib"

TRAIN_TEST_SPLIT = 0.8
DEFAULT_WINDOW_SIZE = 30
DEFAULT_FORECAST_DAYS = 30

MODEL_TYPES = (
    "Random Forest",
    "Linear Regression",
    "LSTM",
)

FEATURE_COLUMNS = [
    "Return_lag1",
    "Return_lag2",
    "Return_lag3",
    "Vol_lag1",
    "Vol_lag2",
    "Rolling_Mean_5",
    "Rolling_Std_5",
]

TARGET_COLUMN = "Target"

REQUIRED_COLUMNS = [
    "Date",
    "Price",
    "Open",
    "High",
    "Low",
    "Vol.",
    "Change %",
]


def ensure_runtime_dirs():
    SAVED_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    MPLCONFIG_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG_DIR))


ensure_runtime_dirs()
