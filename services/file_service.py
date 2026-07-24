from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from services.preprocessing_service import validate_dataset_columns
from utils.config import DATASET_DIR


def get_dataset_files():
    return sorted(path.name for path in DATASET_DIR.glob("*.csv"))


def get_full_path(filename):
    return str(DATASET_DIR / filename)


def resolve_dataset_by_stock_name(stock_name: str):
    stock_name_lower = stock_name.lower()
    for dataset_name in get_dataset_files():
        if stock_name_lower in dataset_name.lower():
            return get_full_path(dataset_name)
    raise ValueError(f"Stock '{stock_name}' not found in datasets.")


def validate_dataset_file(file_path: str):
    df = pd.read_csv(file_path, nrows=5)
    df.columns = df.columns.str.strip()
    validate_dataset_columns(df)


def import_dataset(source_path: str):
    source = Path(source_path)
    if source.suffix.lower() != ".csv":
        raise ValueError("Only CSV files can be uploaded.")

    validate_dataset_file(str(source))

    destination = DATASET_DIR / source.name
    if destination.resolve() != source.resolve():
        if destination.exists():
            destination = DATASET_DIR / f"{source.stem}_uploaded{source.suffix}"
        shutil.copy2(source, destination)

    return destination.name
