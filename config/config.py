"""
AquaShield AI - Configuration Module
Central configuration for all project parameters.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ─── Project Paths ──────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLE_DATA_DIR = DATA_DIR / "sample"
MODELS_DIR = BASE_DIR / "models" / "saved"

# Create directories if they don't exist
for d in [RAW_DATA_DIR, PROCESSED_DATA_DIR, SAMPLE_DATA_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─── Image Configuration ────────────────────────────────────────
IMG_SIZE = (224, 224)
IMG_CHANNELS = 3
INPUT_SHAPE = (*IMG_SIZE, IMG_CHANNELS)

# ─── Classification Labels ──────────────────────────────────────
CLASS_LABELS = [
    "Clean Water",
    "Algal Bloom",
    "Oil Spill",
    "Sewage",
    "Industrial Waste",
]
NUM_CLASSES = len(CLASS_LABELS)

# ─── Severity Levels ────────────────────────────────────────────
SEVERITY_LEVELS = ["Low", "Medium", "High"]
NUM_SEVERITY = len(SEVERITY_LEVELS)

# Severity color mapping for UI
SEVERITY_COLORS = {
    "Low": "#2ecc71",
    "Medium": "#f39c12",
    "High": "#e74c3c",
}

# Severity thresholds based on confidence
SEVERITY_THRESHOLDS = {
    "Low": (0.0, 0.4),
    "Medium": (0.4, 0.7),
    "High": (0.7, 1.0),
}

# ─── Training Configuration ─────────────────────────────────────
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 1e-4
VALIDATION_SPLIT = 0.2
TEST_SPLIT = 0.1
EARLY_STOPPING_PATIENCE = 5
REDUCE_LR_PATIENCE = 3

# ─── CNN Model Configuration ────────────────────────────────────
CNN_MODEL_PATH = os.getenv("CNN_MODEL_PATH", str(MODELS_DIR / "aquashield_cnn.keras"))
SEVERITY_MODEL_PATH = os.getenv("SEVERITY_MODEL_PATH", str(MODELS_DIR / "severity_model.keras"))
EFFICIENTNET_WEIGHTS = "imagenet"
DROPOUT_RATE = 0.3
DENSE_UNITS = 256

# ─── Gemma Configuration ────────────────────────────────────────
GEMMA_BACKEND = os.getenv("GEMMA_BACKEND", "ollama")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = "gemma3:4b"
HF_TOKEN = os.getenv("HF_TOKEN", "")
GEMMA_MODEL_NAME = os.getenv("GEMMA_MODEL_NAME", "google/gemma-3-4b-it")
GEMMA_MAX_TOKENS = 512
GEMMA_TEMPERATURE = 0.7

# ─── Alert Configuration ────────────────────────────────────────
ALERT_THRESHOLDS = {
    "Clean Water": {"alert": False, "level": "info"},
    "Algal Bloom": {"alert": True, "level": "warning"},
    "Oil Spill": {"alert": True, "level": "critical"},
    "Sewage": {"alert": True, "level": "warning"},
    "Industrial Waste": {"alert": True, "level": "critical"},
}

# ─── Dashboard Configuration ────────────────────────────────────
STREAMLIT_PORT = int(os.getenv("STREAMLIT_PORT", 8501))
DEBUG_MODE = os.getenv("DEBUG_MODE", "False").lower() == "true"

# ─── Data Source URLs ────────────────────────────────────────────
DATA_SOURCES = {
    "kaggle": "https://www.kaggle.com/datasets",
    "nasa_earthdata": "https://earthdata.nasa.gov",
    "usgs_landsat": "https://earthexplorer.usgs.gov",
    "sentinel2": "https://scihub.copernicus.eu",
    "google_earth_engine": "https://earthengine.google.com",
}
