from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from src.preprocess import load_from_bytes, preprocess_image

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "aquashield_efficientnet.h5"
LABEL_PATH = BASE_DIR / "models" / "label_encoder.pkl"

SEVERITY_MAP = {
    "clean_water": {"Low": 1.00, "Medium": 0.00, "High": 0.00},
    "algal_bloom": {"Low": 0.50, "Medium": 0.30, "High": 0.20},
    "oil_spill": {"Low": 0.30, "Medium": 0.30, "High": 0.40},
    "sewage": {"Low": 0.40, "Medium": 0.35, "High": 0.25},
    "industrial_waste": {"Low": 0.20, "Medium": 0.30, "High": 0.50},
}

SEVERITY_THRESHOLDS = {
    "clean_water": (0.90, 0.70),
    "algal_bloom": (0.80, 0.55),
    "oil_spill": (0.75, 0.50),
    "sewage": (0.80, 0.55),
    "industrial_waste": (0.70, 0.45),
}

_model = None
_labels = None


def _require_tensorflow():
    try:
        import tensorflow as tf
    except Exception as exc:
        raise RuntimeError(
            "TensorFlow inference dependencies are unavailable. "
            "Use Python 3.10 or 3.11 and install requirements.txt."
        ) from exc
    return tf


def _load() -> None:
    global _model, _labels

    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
        tf = _require_tensorflow()
        _model = tf.keras.models.load_model(str(MODEL_PATH))

    if _labels is None:
        if not LABEL_PATH.exists():
            raise FileNotFoundError(f"Label encoder not found: {LABEL_PATH}")
        with open(LABEL_PATH, "rb") as file_obj:
            idx_to_class = {index: label for label, index in pickle.load(file_obj).items()}
        _labels = idx_to_class


def _predict_array(image: np.ndarray) -> dict:
    _load()
    img_batch = np.expand_dims(image, axis=0)
    probs = _model.predict(img_batch, verbose=0)[0]
    class_idx = int(np.argmax(probs))
    confidence = float(probs[class_idx])
    label = _labels[class_idx]
    severity = _get_severity(label, confidence)
    return {
        "label": label,
        "confidence": round(confidence * 100, 2),
        "severity": severity,
        "all_probs": {_labels[i]: round(float(prob) * 100, 2) for i, prob in enumerate(probs)},
        "is_polluted": label != "clean_water",
    }


def predict_from_bytes(image_bytes: bytes) -> dict:
    """Run full prediction from uploaded bytes."""
    return _predict_array(load_from_bytes(image_bytes))


def predict_from_path(image_path: str) -> dict:
    """Run full prediction from a file path."""
    return _predict_array(preprocess_image(image_path))


def _get_severity(label: str, confidence: float) -> str:
    if label == "clean_water":
        return "None"
    high_thresh, med_thresh = SEVERITY_THRESHOLDS.get(label, (0.75, 0.50))
    if confidence >= high_thresh:
        return "High"
    if confidence >= med_thresh:
        return "Medium"
    return "Low"
