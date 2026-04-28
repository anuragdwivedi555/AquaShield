"""
AquaShield AI - Prediction Module
Handles pollution detection and classification inference.
"""

import numpy as np
from pathlib import Path
import sys
import json

try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config.config import (
    CNN_MODEL_PATH,
    CLASS_LABELS,
    MODELS_DIR,
)
from src.data.preprocessing import preprocess_for_prediction, load_image


class PollutionDetector:
    """CNN-based water pollution detector using EfficientNetB0."""

    def __init__(self, model_path: str = CNN_MODEL_PATH):
        self.model_path = model_path
        self.model = None
        self.class_labels = CLASS_LABELS
        self._load_model()

    def _load_model(self):
        """Load the trained CNN model."""
        if not TF_AVAILABLE:
            print("⚠️ TensorFlow not available. Using demo mode.")
            self.model = None
        else:
            model_file = Path(self.model_path)
            if model_file.exists():
                print(f"📦 Loading pollution detection model from: {self.model_path}")
                self.model = tf.keras.models.load_model(self.model_path)
                print("✅ Model loaded successfully!")
            else:
                print(f"⚠️ Model not found at {self.model_path}")
                print("   Using demo mode with simulated predictions.")
                self.model = None

        # Try to load class indices mapping
        indices_path = MODELS_DIR / "class_indices.json"
        if indices_path.exists():
            with open(indices_path, "r") as f:
                class_indices = json.load(f)
            # Invert mapping: {index: label}
            self.index_to_label = {v: k.replace("_", " ") for k, v in class_indices.items()}
        else:
            self.index_to_label = {i: label for i, label in enumerate(self.class_labels)}

    def predict(self, image: np.ndarray) -> dict:
        """Run pollution detection on a preprocessed image.

        Args:
            image: Raw RGB image (H, W, 3) or preprocessed batch (1, 224, 224, 3)

        Returns:
            dict with keys: class, confidence, all_probabilities
        """
        # Preprocess if raw image
        if len(image.shape) == 3:
            processed = preprocess_for_prediction(image)
        else:
            processed = image

        if self.model is not None:
            # Real model prediction
            predictions = self.model.predict(processed, verbose=0)
            predicted_class = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_class])

            all_probs = {
                self.index_to_label.get(i, self.class_labels[i]): float(predictions[0][i])
                for i in range(len(predictions[0]))
            }
        else:
            # Demo mode: simulated prediction
            predicted_class, confidence, all_probs = self._simulate_prediction(processed)

        label = self.index_to_label.get(predicted_class, self.class_labels[predicted_class])

        return {
            "class": label,
            "class_index": int(predicted_class),
            "confidence": confidence,
            "all_probabilities": all_probs,
        }

    def _simulate_prediction(self, image: np.ndarray) -> tuple:
        """Simulate prediction for demo mode when no trained model is available."""
        # Use image statistics to create varied but consistent demo predictions
        img_mean = np.mean(image)
        img_std = np.std(image)

        # Generate pseudo-random but deterministic probabilities based on image features
        np.random.seed(int(img_mean * 1000) % 2**31)
        raw_probs = np.random.dirichlet(np.ones(len(self.class_labels)) * 0.5)

        # Boost one class based on image characteristics
        dominant = int(img_mean * len(self.class_labels)) % len(self.class_labels)
        raw_probs[dominant] += 0.3
        raw_probs = raw_probs / raw_probs.sum()

        predicted_class = np.argmax(raw_probs)
        confidence = float(raw_probs[predicted_class])

        all_probs = {
            self.class_labels[i]: float(raw_probs[i])
            for i in range(len(self.class_labels))
        }

        return predicted_class, confidence, all_probs

    def predict_from_path(self, image_path: str) -> dict:
        """Predict pollution type from image file path."""
        image = load_image(image_path)
        return self.predict(image)

    def predict_batch(self, images: list) -> list:
        """Predict pollution type for a batch of images."""
        return [self.predict(img) for img in images]

    def is_model_loaded(self) -> bool:
        """Check if a trained model is loaded."""
        return self.model is not None
