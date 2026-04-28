"""
AquaShield AI - Image Preprocessing Pipeline
Handles satellite image preprocessing for CNN input.
"""

import cv2
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config.config import IMG_SIZE, IMG_CHANNELS


def load_image(image_path: str) -> np.ndarray:
    """Load an image from disk."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def resize_image(image: np.ndarray, target_size: tuple = IMG_SIZE) -> np.ndarray:
    """Resize image to target dimensions."""
    return cv2.resize(image, target_size, interpolation=cv2.INTER_LANCZOS4)


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Normalize pixel values to [0, 1] range."""
    return image.astype(np.float32) / 255.0


def apply_clahe(image: np.ndarray) -> np.ndarray:
    """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    to enhance satellite image contrast."""
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_channel = clahe.apply(l_channel)

    enhanced = cv2.merge([l_channel, a_channel, b_channel])
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)


def denoise_image(image: np.ndarray) -> np.ndarray:
    """Apply denoising to reduce satellite image noise."""
    return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)


def extract_water_indices(image: np.ndarray) -> dict:
    """Extract water-related spectral indices from RGB image.
    In practice, these would use multispectral bands (NIR, SWIR).
    Here we approximate using RGB channels for demonstration.
    """
    r = image[:, :, 0].astype(np.float32)
    g = image[:, :, 1].astype(np.float32)
    b = image[:, :, 2].astype(np.float32)

    # Normalized Difference Water Index (approximation from RGB)
    epsilon = 1e-7
    ndwi_approx = (g - r) / (g + r + epsilon)

    # Green-Blue ratio (useful for algal bloom detection)
    gb_ratio = g / (b + epsilon)

    # Turbidity index approximation
    turbidity = (r - b) / (r + b + epsilon)

    return {
        "ndwi": np.mean(ndwi_approx),
        "gb_ratio": np.mean(gb_ratio),
        "turbidity": np.mean(turbidity),
        "mean_r": np.mean(r),
        "mean_g": np.mean(g),
        "mean_b": np.mean(b),
    }


def preprocess_for_prediction(image: np.ndarray) -> np.ndarray:
    """Full preprocessing pipeline for a single image before CNN prediction."""
    # Resize
    processed = resize_image(image)
    # Enhance contrast
    processed = apply_clahe(processed)
    # Normalize
    processed = normalize_image(processed)
    # Add batch dimension
    processed = np.expand_dims(processed, axis=0)
    return processed


def preprocess_from_path(image_path: str) -> np.ndarray:
    """Load and preprocess an image from file path."""
    image = load_image(image_path)
    return preprocess_for_prediction(image)


def preprocess_uploaded_image(uploaded_file) -> tuple:
    """Process a Streamlit uploaded file.
    Returns (original_image, preprocessed_image).
    """
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    preprocessed = preprocess_for_prediction(image)
    return image, preprocessed
