"""
AquaShield AI - Severity Prediction Module
Predicts pollution severity level: Low / Medium / High.
"""

import numpy as np
from pathlib import Path
import sys

try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config.config import (
    SEVERITY_MODEL_PATH,
    SEVERITY_LEVELS,
    SEVERITY_COLORS,
    SEVERITY_THRESHOLDS,
    CLASS_LABELS,
)
from src.data.preprocessing import preprocess_for_prediction


class SeverityPredictor:
    """Predicts pollution severity level from images and classification results."""

    def __init__(self, model_path: str = SEVERITY_MODEL_PATH):
        self.model_path = model_path
        self.model = None
        self.severity_levels = SEVERITY_LEVELS
        self._load_model()

    def _load_model(self):
        """Load severity prediction model if available."""
        if not TF_AVAILABLE:
            print("⚠️ TensorFlow not available. Using rule-based severity prediction.")
            self.model = None
            return

        model_file = Path(self.model_path)
        if model_file.exists():
            print(f"📦 Loading severity model from: {self.model_path}")
            self.model = tf.keras.models.load_model(self.model_path)
            print("✅ Severity model loaded!")
        else:
            print("⚠️ Severity model not found. Using rule-based prediction.")
            self.model = None

    def predict(self, image: np.ndarray, pollution_result: dict) -> dict:
        """Predict severity level.

        Uses trained model if available, otherwise falls back to
        rule-based severity estimation from pollution type + confidence.

        Args:
            image: Raw RGB image or preprocessed batch
            pollution_result: Output from PollutionDetector.predict()

        Returns:
            dict with severity, confidence, score, color
        """
        if self.model is not None:
            return self._model_prediction(image)
        else:
            return self._rule_based_prediction(pollution_result)

    def _model_prediction(self, image: np.ndarray) -> dict:
        """Use trained severity model for prediction."""
        if len(image.shape) == 3:
            processed = preprocess_for_prediction(image)
        else:
            processed = image

        predictions = self.model.predict(processed, verbose=0)
        severity_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][severity_idx])

        severity = self.severity_levels[severity_idx]

        return {
            "severity": severity,
            "severity_index": int(severity_idx),
            "confidence": confidence,
            "score": self._calculate_score(severity_idx, confidence),
            "color": SEVERITY_COLORS[severity],
            "all_probabilities": {
                self.severity_levels[i]: float(predictions[0][i])
                for i in range(len(self.severity_levels))
            },
        }

    def _rule_based_prediction(self, pollution_result: dict) -> dict:
        """Rule-based severity estimation from pollution classification.

        Rules:
        - Clean Water → Low
        - Algal Bloom → confidence-based (Low if <0.6, Medium if <0.8, High otherwise)
        - Oil Spill → Medium/High (always serious)
        - Sewage → confidence-based
        - Industrial Waste → Medium/High (always serious)
        """
        pollution_class = pollution_result["class"]
        confidence = pollution_result["confidence"]

        # Base severity mapping
        severity_map = {
            "Clean Water": {"base": "Low", "score": 0.1},
            "Algal Bloom": {"base": "Medium", "score": 0.5},
            "Oil Spill": {"base": "High", "score": 0.85},
            "Sewage": {"base": "Medium", "score": 0.6},
            "Industrial Waste": {"base": "High", "score": 0.9},
        }

        base_info = severity_map.get(
            pollution_class, {"base": "Medium", "score": 0.5}
        )

        # Adjust severity based on confidence
        raw_score = base_info["score"] * (0.7 + 0.3 * confidence)
        raw_score = min(max(raw_score, 0.0), 1.0)

        # Determine severity level from score
        if raw_score < 0.4:
            severity = "Low"
        elif raw_score < 0.7:
            severity = "Medium"
        else:
            severity = "High"

        severity_idx = self.severity_levels.index(severity)

        # Generate probability distribution
        probs = np.zeros(len(self.severity_levels))
        probs[severity_idx] = 0.6 + 0.2 * confidence
        remaining = 1.0 - probs[severity_idx]
        for i in range(len(self.severity_levels)):
            if i != severity_idx:
                probs[i] = remaining / (len(self.severity_levels) - 1)

        return {
            "severity": severity,
            "severity_index": severity_idx,
            "confidence": float(probs[severity_idx]),
            "score": float(raw_score),
            "color": SEVERITY_COLORS[severity],
            "all_probabilities": {
                self.severity_levels[i]: float(probs[i])
                for i in range(len(self.severity_levels))
            },
        }

    def _calculate_score(self, severity_idx: int, confidence: float) -> float:
        """Calculate normalized severity score (0-1)."""
        base_scores = {0: 0.2, 1: 0.5, 2: 0.85}
        return base_scores.get(severity_idx, 0.5) * confidence

    def get_severity_description(self, severity: str) -> str:
        """Get human-readable severity description."""
        descriptions = {
            "Low": "Minor pollution levels detected. Water quality is within acceptable limits with minor deviations.",
            "Medium": "Moderate pollution detected. Water quality shows concerning levels that require monitoring and potential intervention.",
            "High": "Critical pollution levels detected! Immediate action required. Water body poses significant environmental and health risks.",
        }
        return descriptions.get(severity, "Unknown severity level.")
