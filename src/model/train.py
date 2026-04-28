"""
AquaShield AI - Training Pipeline
Complete training pipeline for the pollution detection CNN.
"""

import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import tensorflow as tf
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint,
    TensorBoard,
    CSVLogger,
)
from tensorflow.keras.optimizers import Adam

from config.config import (
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    CNN_MODEL_PATH,
    SEVERITY_MODEL_PATH,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    IMG_SIZE,
    CLASS_LABELS,
    SEVERITY_LEVELS,
    EARLY_STOPPING_PATIENCE,
    REDUCE_LR_PATIENCE,
)
from src.model.cnn_model import build_pollution_classifier, build_severity_model, unfreeze_model
from src.data.augmentation import create_data_generators


def get_callbacks(model_path: str, log_name: str = "pollution") -> list:
    """Create training callbacks."""
    log_dir = MODELS_DIR.parent / "logs" / f"{log_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    log_dir.mkdir(parents=True, exist_ok=True)

    csv_log_path = MODELS_DIR.parent / "logs" / f"{log_name}_training_log.csv"

    return [
        EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=REDUCE_LR_PATIENCE,
            min_lr=1e-7,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=model_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        TensorBoard(log_dir=str(log_dir), histogram_freq=1),
        CSVLogger(str(csv_log_path), append=True),
    ]


def train_pollution_classifier(
    train_dir: str = None,
    val_dir: str = None,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    fine_tune: bool = True,
    fine_tune_epochs: int = 10,
) -> tuple:
    """Train the pollution classification model.

    Phase 1: Train with frozen base (transfer learning)
    Phase 2: Fine-tune top layers of EfficientNetB0
    """
    if train_dir is None:
        train_dir = str(PROCESSED_DATA_DIR / "train")
    if val_dir is None:
        val_dir = str(PROCESSED_DATA_DIR / "val")

    print("=" * 60)
    print("🚀 AquaShield AI - Pollution Classifier Training")
    print("=" * 60)

    # Create data generators
    print("\n📦 Loading data...")
    train_gen, val_gen = create_data_generators(
        train_dir, val_dir, batch_size=batch_size, target_size=IMG_SIZE
    )

    # Verify class indices match our expected labels
    print(f"  Classes found: {train_gen.class_indices}")
    print(f"  Training samples: {train_gen.samples}")
    print(f"  Validation samples: {val_gen.samples}")

    # Build model
    print("\n🔧 Building EfficientNetB0 model...")
    model = build_pollution_classifier()

    # Phase 1: Transfer Learning (frozen base)
    print("\n📈 Phase 1: Transfer Learning...")
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = get_callbacks(CNN_MODEL_PATH, "pollution_phase1")

    history_phase1 = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1,
    )

    # Phase 2: Fine-tuning
    if fine_tune:
        print("\n🔥 Phase 2: Fine-tuning top layers...")
        model = unfreeze_model(model, num_layers_to_unfreeze=20)

        model.compile(
            optimizer=Adam(learning_rate=LEARNING_RATE / 10),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )

        callbacks_ft = get_callbacks(CNN_MODEL_PATH, "pollution_phase2")

        history_phase2 = model.fit(
            train_gen,
            epochs=fine_tune_epochs,
            validation_data=val_gen,
            callbacks=callbacks_ft,
            verbose=1,
        )

    # Save final model
    model.save(CNN_MODEL_PATH)
    print(f"\n💾 Model saved to: {CNN_MODEL_PATH}")

    # Save class indices mapping
    class_indices = train_gen.class_indices
    indices_path = MODELS_DIR / "class_indices.json"
    with open(indices_path, "w") as f:
        json.dump(class_indices, f, indent=2)
    print(f"📋 Class indices saved to: {indices_path}")

    # Plot training history
    plot_training_history(
        history_phase1,
        save_path=str(MODELS_DIR.parent / "logs" / "training_history.png"),
    )

    return model, history_phase1


def train_severity_model(
    train_dir: str = None,
    val_dir: str = None,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
) -> tuple:
    """Train the severity prediction model."""
    if train_dir is None:
        train_dir = str(PROCESSED_DATA_DIR / "train")
    if val_dir is None:
        val_dir = str(PROCESSED_DATA_DIR / "val")

    print("=" * 60)
    print("🚀 AquaShield AI - Severity Model Training")
    print("=" * 60)

    # Note: For severity model, you need severity-labeled data
    # If using the same dataset, severity can be derived from pollution type
    print("\n🔧 Building Severity model...")
    model = build_severity_model()

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    # Create data generators (severity-labeled data needed)
    train_gen, val_gen = create_data_generators(
        train_dir, val_dir, batch_size=batch_size, target_size=IMG_SIZE
    )

    callbacks = get_callbacks(SEVERITY_MODEL_PATH, "severity")

    history = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1,
    )

    model.save(SEVERITY_MODEL_PATH)
    print(f"\n💾 Severity model saved to: {SEVERITY_MODEL_PATH}")

    return model, history


def plot_training_history(history, save_path: str = None):
    """Plot and optionally save training history."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    axes[0].plot(history.history["accuracy"], label="Train Accuracy", linewidth=2)
    axes[0].plot(history.history["val_accuracy"], label="Val Accuracy", linewidth=2)
    axes[0].set_title("Model Accuracy", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(history.history["loss"], label="Train Loss", linewidth=2)
    axes[1].plot(history.history["val_loss"], label="Val Loss", linewidth=2)
    axes[1].set_title("Model Loss", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"📊 Training history plot saved to: {save_path}")

    plt.close()


if __name__ == "__main__":
    print("Starting AquaShield AI training pipeline...\n")
    model, history = train_pollution_classifier()
    print("\n✅ Training complete!")
