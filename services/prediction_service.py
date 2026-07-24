from __future__ import annotations

import numpy as np
import pandas as pd

from services.file_service import resolve_dataset_by_stock_name
from services.training_service import get_or_train_model, prepare_training_context
from utils.config import DEFAULT_FORECAST_DAYS, FEATURE_COLUMNS


def build_forecast_features(prices, volumes):
    df = pd.DataFrame(
        {
            "Price": prices,
            "Vol.": volumes,
        }
    )

    df["Log_Return"] = np.log(df["Price"] / df["Price"].shift(1))
    df["Return_lag1"] = df["Log_Return"].shift(1)
    df["Return_lag2"] = df["Log_Return"].shift(2)
    df["Return_lag3"] = df["Log_Return"].shift(3)
    df["Vol_lag1"] = df["Vol."].shift(1)
    df["Vol_lag2"] = df["Vol."].shift(2)
    df["Rolling_Mean_5"] = df["Log_Return"].rolling(window=5).mean()
    df["Rolling_Std_5"] = df["Log_Return"].rolling(window=5).std()

    return df.dropna().reset_index(drop=True)


def forecast_prices(model_wrapper, model_type, feature_df, feature_columns, window_size, days):
    prices = feature_df["Price"].tolist()
    volumes = feature_df["Vol."].tolist()

    future_prices = []

    for _ in range(days):
        feature_window_df = build_forecast_features(prices, volumes)

        if model_type == "LSTM":
            X_input = (
                feature_window_df[feature_columns]
                .iloc[-window_size:]
                .values.reshape(1, window_size, len(feature_columns))
            )
        else:
            X_input = feature_window_df[feature_columns].iloc[-1].values.reshape(1, -1)

        predicted_return = float(model_wrapper.predict(X_input)[0])
        predicted_return = float(np.clip(predicted_return, -0.10, 0.10))

        next_price = prices[-1] * np.exp(predicted_return)
        prices.append(next_price)
        volumes.append(volumes[-1])
        future_prices.append(next_price)

    last_observed_date = pd.to_datetime(feature_df["Target_Date"].iloc[-1])
    future_dates = pd.bdate_range(
        start=last_observed_date + pd.Timedelta(days=1),
        periods=days,
    ).tolist()

    return {
        "future_dates": future_dates,
        "future_prices": future_prices,
        "historical_dates": pd.to_datetime(feature_df["Target_Date"]).tolist()[-120:],
        "historical_prices": feature_df["Target_Price"].tolist()[-120:],
    }


def run_prediction(file_path: str, model_type: str = "Random Forest", days: int = DEFAULT_FORECAST_DAYS):
    dataset = prepare_training_context(file_path, model_type)
    model_wrapper, status, metadata, artifact_paths = get_or_train_model(
        file_path,
        model_type,
        dataset,
        force_retrain=False,
    )

    forecast = forecast_prices(
        model_wrapper,
        model_type,
        dataset["feature_df"],
        dataset["feature_columns"],
        dataset["window_size"],
        days,
    )

    return {
        "model_type": model_type,
        "status": status,
        "feature_columns": dataset["feature_columns"],
        "window_size": dataset["window_size"],
        "model_path": str(artifact_paths["model_path"]),
        "metadata_path": str(artifact_paths["metadata_path"]),
        "metadata": metadata,
        **forecast,
    }


def predict_stock(stock_name: str, model_type: str = "Random Forest", days: int = DEFAULT_FORECAST_DAYS):
    file_path = resolve_dataset_by_stock_name(stock_name)
    return run_prediction(file_path, model_type=model_type, days=days)
