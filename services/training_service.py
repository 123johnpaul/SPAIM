from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

from models.linear_model import LinearModel
from models.lstm_model import LSTMModel
from models.random_forest_model import RandomForestModel
from services.model_persistence_service import (
    get_dataset_signature,
    load_model_artifacts,
    save_model_artifacts,
)
from services.preprocessing_service import (
    get_feature_columns,
    prepare_feature_dataframe,
    split_sequence_dataset,
    split_tabular_dataset,
)


def build_model(model_type: str, input_shape=None):
    if model_type == "Linear Regression":
        return LinearModel()
    if model_type == "LSTM":
        return LSTMModel(input_shape)
    return RandomForestModel()


def reconstruct_prices(current_prices, predicted_returns):
    current_prices = np.asarray(current_prices)
    predicted_returns = np.asarray(predicted_returns)
    return current_prices * np.exp(predicted_returns)


def build_metric_block(y_true, y_pred, prefix):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)

    return {
        f"{prefix}_mse": float(mse),
        f"{prefix}_rmse": float(rmse),
        f"{prefix}_mae": float(mae),
    }


def build_price_metrics(y_true_prices, y_pred_prices):
    safe_true = np.where(np.asarray(y_true_prices) == 0, 1e-8, y_true_prices)
    mape = np.mean(np.abs((np.asarray(y_true_prices) - np.asarray(y_pred_prices)) / safe_true)) * 100

    metrics = build_metric_block(y_true_prices, y_pred_prices, "price")
    metrics["price_mape"] = float(mape)
    return metrics


def prepare_training_context(file_path: str, model_type: str):
    prepared = prepare_feature_dataframe(file_path)
    if model_type == "LSTM":
        dataset = split_sequence_dataset(prepared)
    else:
        dataset = split_tabular_dataset(prepared)

    dataset["prepared"] = prepared
    dataset["model_type"] = model_type
    dataset["file_path"] = file_path
    return dataset


def get_or_train_model(file_path: str, model_type: str, dataset: dict, force_retrain: bool = False):
    cached = None if force_retrain else load_model_artifacts(file_path, model_type)
    if cached:
        return cached["model_wrapper"], "loaded", cached["metadata"], cached["paths"]

    input_shape = dataset.get("input_shape")
    model = build_model(model_type, input_shape)
    model.train(dataset["X_train"], dataset["y_train"])

    metadata = {
        "model_type": model_type,
        "dataset_signature": get_dataset_signature(file_path),
        "feature_columns": dataset["feature_columns"],
        "window_size": dataset["window_size"],
        "input_shape": list(input_shape) if input_shape else None,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    paths = save_model_artifacts(file_path, model_type, model, metadata)
    return model, "trained", metadata, paths


def evaluate_model_result(model, dataset: dict, model_type: str, status: str, metadata: dict, artifact_paths: dict):
    predicted_returns = model.predict(dataset["X_test"])
    actual_returns = np.asarray(dataset["y_test"])

    predicted_prices = reconstruct_prices(dataset["current_prices_test"], predicted_returns)
    actual_prices = np.asarray(dataset["target_prices_test"])

    return_metrics = build_metric_block(actual_returns, predicted_returns, "return")
    price_metrics = build_price_metrics(actual_prices, predicted_prices)

    result = {
        "model_type": model_type,
        "status": status,
        "feature_columns": dataset["feature_columns"],
        "window_size": dataset["window_size"],
        "samples": len(actual_returns),
        "dates": dataset["target_dates_test"],
        "y_true_returns": actual_returns,
        "y_pred_returns": np.asarray(predicted_returns),
        "y_true_prices": actual_prices,
        "y_pred_prices": predicted_prices,
        "current_prices": np.asarray(dataset["current_prices_test"]),
        "metadata": metadata,
        "model_path": str(artifact_paths["model_path"]),
        "metadata_path": str(artifact_paths["metadata_path"]),
        "mse": return_metrics["return_mse"],
        "rmse": return_metrics["return_rmse"],
        "mae": return_metrics["return_mae"],
    }
    result.update(return_metrics)
    result.update(price_metrics)

    return result


def run_training_pipeline(file_path: str, model_type: str, force_retrain: bool = False):
    dataset = prepare_training_context(file_path, model_type)
    model, status, metadata, artifact_paths = get_or_train_model(
        file_path,
        model_type,
        dataset,
        force_retrain=force_retrain,
    )

    return evaluate_model_result(
        model,
        dataset,
        model_type,
        status,
        metadata,
        artifact_paths,
    )


def run_model_comparison(file_path: str, model_types=None, force_retrain: bool = False):
    selected_models = list(model_types or ("Linear Regression", "Random Forest", "LSTM"))
    return [
        run_training_pipeline(file_path, model_type, force_retrain=force_retrain)
        for model_type in selected_models
    ]


def get_training_feature_columns(model_type: str):
    return get_feature_columns(model_type)
