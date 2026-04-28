from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

IMG_SIZE = (224, 224)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def _normalize_image(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32) / 255.0
    return (image - MEAN) / STD


def preprocess_image(image_path: str) -> np.ndarray:
    """Load, resize, and normalize a single image for inference."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Cannot load image: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, IMG_SIZE)
    return _normalize_image(img)


def preprocess_batch(folder: str, output_folder: str) -> None:
    """Preprocess all images in a folder and save them as .npy files."""
    src = Path(folder)
    dst = Path(output_folder)
    dst.mkdir(parents=True, exist_ok=True)

    image_paths = [
        image_path
        for image_path in src.rglob("*")
        if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES
    ]

    for image_path in tqdm(image_paths, desc="Preprocessing images"):
        try:
            arr = preprocess_image(str(image_path))
            rel = image_path.relative_to(src)
            out = dst / rel.with_suffix(".npy")
            out.parent.mkdir(parents=True, exist_ok=True)
            np.save(str(out), arr)
        except Exception as exc:
            print(f"[ERROR] {image_path}: {exc}")


def load_from_bytes(image_bytes: bytes) -> np.ndarray:
    """Load and preprocess an image from uploaded bytes."""
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Cannot decode uploaded image bytes.")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, IMG_SIZE)
    return _normalize_image(img)
