from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np
from sklearn.utils.class_weight import compute_class_weight

BASE_DIR = Path(__file__).resolve().parent.parent
CLASSES = ["clean_water", "algal_bloom", "oil_spill", "sewage", "industrial_waste"]
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 30
TRAIN_DIR = BASE_DIR / "data" / "splits" / "train"
VAL_DIR = BASE_DIR / "data" / "splits" / "val"
MODEL_PATH = BASE_DIR / "models" / "aquashield_efficientnet.h5"
LABEL_PATH = BASE_DIR / "models" / "label_encoder.pkl"


def _require_training_stack():
    try:
        import tensorflow as tf
        from tensorflow.keras import Model, layers
        from tensorflow.keras.applications import EfficientNetB0
        from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
        from tensorflow.keras.preprocessing.image import ImageDataGenerator
    except Exception as exc:
        raise RuntimeError(
            "TensorFlow training dependencies are unavailable. "
            "Use Python 3.10 or 3.11 and install requirements.txt."
        ) from exc

    return (
        tf,
        Model,
        layers,
        EfficientNetB0,
        ImageDataGenerator,
        ModelCheckpoint,
        EarlyStopping,
        ReduceLROnPlateau,
    )


def build_model(num_classes: int):
    """Build the EfficientNetB0 classifier used by AquaShield."""
    _, Model, layers, EfficientNetB0, _, _, _, _ = _require_training_stack()

    base = EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_shape=(*IMG_SIZE, 3),
    )
    freeze_until = int(len(base.layers) * 0.8)
    for layer in base.layers[:freeze_until]:
        layer.trainable = False

    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    return Model(inputs=base.input, outputs=out)


def get_generators():
    """Create training and validation generators from the canonical split folders."""
    _, _, _, _, ImageDataGenerator, _, _, _ = _require_training_stack()

    if not TRAIN_DIR.exists() or not VAL_DIR.exists():
        raise FileNotFoundError(
            "Dataset splits were not found. Run `python scripts/organize_dataset.py` first."
        )

    train_aug = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        vertical_flip=True,
        zoom_range=0.2,
        brightness_range=[0.8, 1.2],
    )
    val_aug = ImageDataGenerator(rescale=1.0 / 255.0)

    train_gen = train_aug.flow_from_directory(
        str(TRAIN_DIR),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        classes=CLASSES,
        shuffle=True,
    )
    val_gen = val_aug.flow_from_directory(
        str(VAL_DIR),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        classes=CLASSES,
        shuffle=False,
    )
    return train_gen, val_gen


def train():
    """Train the canonical EfficientNetB0 classifier and save model artifacts."""
    tf, _, _, _, _, ModelCheckpoint, EarlyStopping, ReduceLROnPlateau = _require_training_stack()

    os.makedirs(MODEL_PATH.parent, exist_ok=True)
    train_gen, val_gen = get_generators()

    with open(LABEL_PATH, "wb") as file_obj:
        pickle.dump(train_gen.class_indices, file_obj)

    labels = train_gen.classes
    class_weights = compute_class_weight("balanced", classes=np.unique(labels), y=labels)
    class_weight_dict = dict(enumerate(class_weights))

    model = build_model(len(CLASSES))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        ModelCheckpoint(str(MODEL_PATH), save_best_only=True, monitor="val_accuracy", verbose=1),
        EarlyStopping(patience=7, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-6, verbose=1),
    ]

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks,
        class_weight=class_weight_dict,
    )
    model.save(str(MODEL_PATH))
    print(f"[DONE] Model saved -> {MODEL_PATH}")
    return history


if __name__ == "__main__":
    train()
