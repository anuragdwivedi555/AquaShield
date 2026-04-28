from __future__ import annotations

import random
import shutil
from pathlib import Path

CLASSES = ["clean_water", "algal_bloom", "oil_spill", "sewage", "industrial_waste"]
SPLITS = {"train": 0.7, "val": 0.15, "test": 0.15}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def _reset_destination(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def organize(raw_dir: str = "data/raw", out_dir: str = "data/splits", seed: int = 42) -> None:
    rng = random.Random(seed)
    raw_path = Path(raw_dir)
    out_path = Path(out_dir)

    for class_name in CLASSES:
        src = raw_path / class_name
        if not src.exists():
            print(f"[SKIP] {class_name} folder not found in {raw_dir}")
            continue

        images = [
            image_path
            for image_path in src.iterdir()
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES
        ]
        rng.shuffle(images)

        total = len(images)
        train_end = int(total * SPLITS["train"])
        val_end = train_end + int(total * SPLITS["val"])

        split_images = {
            "train": images[:train_end],
            "val": images[train_end:val_end],
            "test": images[val_end:],
        }

        for split_name, selected_images in split_images.items():
            destination = out_path / split_name / class_name
            _reset_destination(destination)
            for image_path in selected_images:
                shutil.copy2(image_path, destination / image_path.name)

        print(f"[OK] {class_name}: {total} images split into train/val/test")


if __name__ == "__main__":
    organize()
