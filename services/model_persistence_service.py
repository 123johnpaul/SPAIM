from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import tensorflow as tf

from models.linear_model import LinearModel
from models.lstm_model import LSTMModel
from models.random_forest_model import RandomForestModel
from utils.config import SAVED_MODEL_DIR


MODEL_FILE_NAMES = {
    "Random Forest": "model.joblib",
    "Linear Regression": "model.joblib",
    "LSTM": "model.keras",
}


def slugify(value: str) -> str:
    allowed = []
    for character in value.lower():
        if character.isalnum():
            allowed.append(character)
        else:
            allowed.append("_")
    return "".join(allowed).strip("_")


def hash_file(file_path: str) -> str:
    digest = hashlib.sha256()
    with open(file_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_artifact_directory(file_path: str, model_type: str) -> Path:
    dataset_name = Path(file_path).stem
    return SAVED_MODEL_DIR / slugify(dataset_name) / slugify(model_type)


def get_dataset_signature(file_path: str) -> dict:
    path = Path(file_path)
    return {
        "file_name": path.name,
        "file_size": path.stat().st_size,
        "modified_time_ns": path.stat().st_mtime_ns,
        "sha256": hash_file(file_path),
    }


def get_artifact_paths(file_path: str, model_type: str) -> dict:
    artifact_dir = get_artifact_directory(file_path, model_type)
    return {
        "artifact_dir": artifact_dir,
        "model_path": artifact_dir / MODEL_FILE_NAMES[model_type],
        "metadata_path": artifact_dir / "metadata.json",
    }


def save_model_artifacts(file_path: str, model_type: str, model_wrapper, metadata: dict):
    paths = get_artifact_paths(file_path, model_type)
    paths["artifact_dir"].mkdir(parents=True, exist_ok=True)

    if model_type == "LSTM":
        model_wrapper.model.save(paths["model_path"], overwrite=True)
    else:
        joblib.dump(model_wrapper.model, paths["model_path"])

    metadata_payload = {
        **metadata,
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }

    with open(paths["metadata_path"], "w", encoding="utf-8") as handle:
        json.dump(metadata_payload, handle, indent=2, default=str)

    return paths


def load_model_artifacts(file_path: str, model_type: str):
    paths = get_artifact_paths(file_path, model_type)

    if not paths["model_path"].exists() or not paths["metadata_path"].exists():
        return None

    with open(paths["metadata_path"], "r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    if metadata.get("dataset_signature") != get_dataset_signature(file_path):
        return None

    if model_type == "Random Forest":
        model_wrapper = RandomForestModel()
        model_wrapper.model = joblib.load(paths["model_path"])
    elif model_type == "Linear Regression":
        model_wrapper = LinearModel()
        model_wrapper.model = joblib.load(paths["model_path"])
    else:
        input_shape = tuple(metadata["input_shape"])
        model_wrapper = LSTMModel(input_shape)
        model_wrapper.model = tf.keras.models.load_model(paths["model_path"])

    return {
        "model_wrapper": model_wrapper,
        "metadata": metadata,
        "paths": paths,
    }
