"""
AquaShield AI - CNN Model Architecture
EfficientNetB0-based model for water pollution classification.
"""

import tensorflow as tf
from tensorflow.keras import layers, models, Model
from tensorflow.keras.applications import EfficientNetB0
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config.config import (
    INPUT_SHAPE,
    NUM_CLASSES,
    NUM_SEVERITY,
    EFFICIENTNET_WEIGHTS,
    DROPOUT_RATE,
    DENSE_UNITS,
)


def build_pollution_classifier() -> Model:
    """Build EfficientNetB0-based pollution classification model.

    Architecture:
        EfficientNetB0 (pretrained ImageNet) → Global Average Pooling
        → Dense(256) → BatchNorm → Dropout → Dense(NUM_CLASSES, softmax)
    """
    # Base model: EfficientNetB0 with pretrained ImageNet weights
    base_model = EfficientNetB0(
        weights=EFFICIENTNET_WEIGHTS,
        include_top=False,
        input_shape=INPUT_SHAPE,
    )

    # Freeze base model layers initially (for transfer learning)
    base_model.trainable = False

    # Build classification head
    inputs = layers.Input(shape=INPUT_SHAPE, name="input_image")
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dense(DENSE_UNITS, activation="relu", name="dense_features")(x)
    x = layers.BatchNormalization(name="batch_norm")(x)
    x = layers.Dropout(DROPOUT_RATE, name="dropout")(x)

    # Pollution classification output
    pollution_output = layers.Dense(
        NUM_CLASSES, activation="softmax", name="pollution_class"
    )(x)

    model = Model(inputs=inputs, outputs=pollution_output, name="AquaShield_CNN")

    return model


def build_severity_model() -> Model:
    """Build severity prediction model.

    Takes the same image input and predicts severity level (Low/Medium/High).
    Uses a separate EfficientNetB0 backbone for independent severity estimation.
    """
    base_model = EfficientNetB0(
        weights=EFFICIENTNET_WEIGHTS,
        include_top=False,
        input_shape=INPUT_SHAPE,
    )
    base_model.trainable = False

    inputs = layers.Input(shape=INPUT_SHAPE, name="input_image")
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="severity_gap")(x)
    x = layers.Dense(128, activation="relu", name="severity_dense")(x)
    x = layers.BatchNormalization(name="severity_bn")(x)
    x = layers.Dropout(0.3, name="severity_dropout")(x)
    severity_output = layers.Dense(
        NUM_SEVERITY, activation="softmax", name="severity_level"
    )(x)

    model = Model(inputs=inputs, outputs=severity_output, name="AquaShield_Severity")
    return model


def build_multi_output_model() -> Model:
    """Build combined multi-output model for both pollution type + severity.

    Single backbone with two heads:
        - Pollution classification (5 classes)
        - Severity prediction (3 levels)
    """
    base_model = EfficientNetB0(
        weights=EFFICIENTNET_WEIGHTS,
        include_top=False,
        input_shape=INPUT_SHAPE,
    )
    base_model.trainable = False

    inputs = layers.Input(shape=INPUT_SHAPE, name="input_image")
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="shared_gap")(x)
    shared = layers.Dense(DENSE_UNITS, activation="relu", name="shared_dense")(x)
    shared = layers.BatchNormalization(name="shared_bn")(shared)
    shared = layers.Dropout(DROPOUT_RATE, name="shared_dropout")(shared)

    # Head 1: Pollution classification
    poll_x = layers.Dense(128, activation="relu", name="poll_dense")(shared)
    pollution_output = layers.Dense(
        NUM_CLASSES, activation="softmax", name="pollution_class"
    )(poll_x)

    # Head 2: Severity prediction
    sev_x = layers.Dense(64, activation="relu", name="sev_dense")(shared)
    severity_output = layers.Dense(
        NUM_SEVERITY, activation="softmax", name="severity_level"
    )(sev_x)

    model = Model(
        inputs=inputs,
        outputs=[pollution_output, severity_output],
        name="AquaShield_MultiOutput",
    )

    return model


def unfreeze_model(model: Model, num_layers_to_unfreeze: int = 20) -> Model:
    """Unfreeze top layers of the base model for fine-tuning."""
    # Find the EfficientNetB0 layer
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            layer.trainable = True
            # Freeze all but the last N layers
            for sub_layer in layer.layers[:-num_layers_to_unfreeze]:
                sub_layer.trainable = False
            break

    return model


def get_model_summary(model: Model) -> str:
    """Get model summary as string."""
    summary_lines = []
    model.summary(print_fn=lambda x: summary_lines.append(x))
    return "\n".join(summary_lines)


if __name__ == "__main__":
    print("🔧 Building AquaShield CNN Model...\n")

    model = build_pollution_classifier()
    print(get_model_summary(model))

    print(f"\nTotal parameters: {model.count_params():,}")
    print("✅ Model built successfully!")
