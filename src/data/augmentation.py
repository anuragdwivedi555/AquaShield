"""
AquaShield AI - Data Augmentation Pipeline
Augmentation strategies for satellite water body images.
"""

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config.config import IMG_SIZE


def get_train_augmentation() -> ImageDataGenerator:
    """Get training data augmentation generator."""
    return ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.1,
        zoom_range=0.2,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode="reflect",
        rescale=1.0 / 255.0,
    )


def get_val_augmentation() -> ImageDataGenerator:
    """Get validation data augmentation (only rescaling)."""
    return ImageDataGenerator(rescale=1.0 / 255.0)


def get_test_augmentation() -> ImageDataGenerator:
    """Get test data augmentation (only rescaling)."""
    return ImageDataGenerator(rescale=1.0 / 255.0)


def create_data_generators(
    train_dir: str,
    val_dir: str,
    batch_size: int = 32,
    target_size: tuple = IMG_SIZE,
) -> tuple:
    """Create training and validation data generators from directories.

    Expected directory structure:
        train_dir/
            Clean_Water/
            Algal_Bloom/
            Oil_Spill/
            Sewage/
            Industrial_Waste/
    """
    train_gen = get_train_augmentation()
    val_gen = get_val_augmentation()

    train_generator = train_gen.flow_from_directory(
        train_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=True,
        seed=42,
    )

    val_generator = val_gen.flow_from_directory(
        val_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    return train_generator, val_generator


def tf_augment(image: tf.Tensor) -> tf.Tensor:
    """TensorFlow-based augmentation for tf.data pipeline."""
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.random_brightness(image, max_delta=0.2)
    image = tf.image.random_contrast(image, lower=0.8, upper=1.2)
    image = tf.image.random_saturation(image, lower=0.8, upper=1.2)
    image = tf.clip_by_value(image, 0.0, 1.0)
    return image
