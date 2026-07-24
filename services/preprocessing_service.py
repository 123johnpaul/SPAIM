from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from features.feature_engineer import FeatureEngineer
from utils.config import (
    DEFAULT_WINDOW_SIZE,
    FEATURE_COLUMNS,
    REQUIRED_COLUMNS,
    TARGET_COLUMN,
    TRAIN_TEST_SPLIT,
)


@dataclass
class PreparedDataset:
    feature_df: pd.DataFrame
    feature_columns: list[str]
    target_column: str
    window_size: int


def validate_dataset_columns(df: pd.DataFrame):
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: "
            + ", ".join(missing_columns)
        )


def convert_volume(value):
    value = str(value).replace(",", "").strip()

    if value in {"", "-"}:
        return np.nan

    suffix_map = {
        "K": 1_000,
        "M": 1_000_000,
        "B": 1_000_000_000,
    }

    suffix = value[-1].upper()
    if suffix in suffix_map:
        return float(value[:-1]) * suffix_map[suffix]

    return float(value)


def clean_stock_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned.columns = cleaned.columns.str.strip()

    validate_dataset_columns(cleaned)

    cleaned["Date"] = pd.to_datetime(
        cleaned["Date"],
        errors="coerce",
        dayfirst=True,
    )

    numeric_columns = ["Price", "Open", "High", "Low"]
    for column in numeric_columns:
        cleaned[column] = cleaned[column].astype(str).str.replace(",", "", regex=False)
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    cleaned["Vol."] = cleaned["Vol."].apply(convert_volume)
    cleaned["Change %"] = cleaned["Change %"].astype(str).str.replace("%", "", regex=False)
    cleaned["Change %"] = pd.to_numeric(cleaned["Change %"], errors="coerce")

    cleaned = cleaned.dropna(
        subset=["Date", "Price", "Open", "High", "Low", "Vol.", "Change %"]
    )
    cleaned = cleaned.sort_values("Date").reset_index(drop=True)

    return cleaned


def prepare_feature_dataframe(file_path: str) -> PreparedDataset:
    raw_df = pd.read_csv(file_path)
    cleaned_df = clean_stock_dataframe(raw_df)

    feature_df = FeatureEngineer(cleaned_df).create_features()
    feature_df = feature_df.dropna().reset_index(drop=True)

    if len(feature_df) < 10:
        raise ValueError(
            "Dataset is too small after preprocessing. "
            "Need at least 10 rows of usable feature data."
        )

    return PreparedDataset(
        feature_df=feature_df,
        feature_columns=list(FEATURE_COLUMNS),
        target_column=TARGET_COLUMN,
        window_size=DEFAULT_WINDOW_SIZE,
    )


def split_tabular_dataset(prepared: PreparedDataset):
    feature_df = prepared.feature_df

    X = feature_df[prepared.feature_columns].values
    y = feature_df[prepared.target_column].values
    current_prices = feature_df["Price"].values
    target_prices = feature_df["Target_Price"].values
    target_dates = pd.to_datetime(feature_df["Target_Date"]).tolist()

    split_index = int(len(X) * TRAIN_TEST_SPLIT)

    return {
        "feature_columns": prepared.feature_columns,
        "window_size": prepared.window_size,
        "X_train": X[:split_index],
        "X_test": X[split_index:],
        "y_train": y[:split_index],
        "y_test": y[split_index:],
        "current_prices_test": current_prices[split_index:],
        "target_prices_test": target_prices[split_index:],
        "target_dates_test": target_dates[split_index:],
        "feature_df": feature_df,
    }


def split_sequence_dataset(prepared: PreparedDataset):
    feature_df = prepared.feature_df

    if len(feature_df) <= prepared.window_size:
        raise ValueError(
            "Dataset is too small for LSTM after preprocessing. "
            f"Need more than {prepared.window_size} usable rows."
        )

    feature_values = feature_df[prepared.feature_columns].values
    targets = feature_df[prepared.target_column].values
    current_prices = feature_df["Price"].values
    target_prices = feature_df["Target_Price"].values
    target_dates = pd.to_datetime(feature_df["Target_Date"]).tolist()

    X = []
    y = []
    current_price_targets = []
    next_price_targets = []
    date_targets = []

    for index in range(len(feature_values) - prepared.window_size):
        target_index = index + prepared.window_size
        X.append(feature_values[index:target_index])
        y.append(targets[target_index])
        current_price_targets.append(current_prices[target_index])
        next_price_targets.append(target_prices[target_index])
        date_targets.append(target_dates[target_index])

    X = np.array(X)
    y = np.array(y)
    current_price_targets = np.array(current_price_targets)
    next_price_targets = np.array(next_price_targets)

    split_index = int(len(X) * TRAIN_TEST_SPLIT)

    return {
        "feature_columns": prepared.feature_columns,
        "window_size": prepared.window_size,
        "X_train": X[:split_index],
        "X_test": X[split_index:],
        "y_train": y[:split_index],
        "y_test": y[split_index:],
        "current_prices_test": current_price_targets[split_index:],
        "target_prices_test": next_price_targets[split_index:],
        "target_dates_test": date_targets[split_index:],
        "feature_df": feature_df,
        "input_shape": (X.shape[1], X.shape[2]),
    }


def get_feature_columns(model_type: str | None = None) -> list[str]:
    return list(FEATURE_COLUMNS)
