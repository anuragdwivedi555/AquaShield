"""
AquaShield AI - Dataset Management
Handles dataset loading, splitting, and management.
"""

import os
import shutil
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config.config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    CLASS_LABELS,
    VALIDATION_SPLIT,
    TEST_SPLIT,
)


def get_class_directory_name(label: str) -> str:
    """Convert class label to directory-friendly name."""
    return label.replace(" ", "_")


def create_directory_structure(base_dir: Path) -> dict:
    """Create train/val/test directory structure for all classes."""
    splits = ["train", "val", "test"]
    dirs = {}

    for split in splits:
        dirs[split] = {}
        for label in CLASS_LABELS:
            dir_name = get_class_directory_name(label)
            dir_path = base_dir / split / dir_name
            dir_path.mkdir(parents=True, exist_ok=True)
            dirs[split][label] = dir_path

    return dirs


def organize_dataset(raw_dir: Path = RAW_DATA_DIR, output_dir: Path = PROCESSED_DATA_DIR):
    """Organize raw images into train/val/test splits.

    Expected raw directory structure:
        raw/
            Clean_Water/
                img001.jpg
                ...
            Algal_Bloom/
                ...
            Oil_Spill/
                ...
            Sewage/
                ...
            Industrial_Waste/
                ...
    """
    print("📂 Organizing dataset into train/val/test splits...")
    dirs = create_directory_structure(output_dir)

    for label in CLASS_LABELS:
        dir_name = get_class_directory_name(label)
        source_dir = raw_dir / dir_name

        if not source_dir.exists():
            print(f"  ⚠️ Directory not found: {source_dir}, skipping {label}")
            continue

        # Get all image files
        image_files = [
            f for f in source_dir.iterdir()
            if f.suffix.lower() in [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"]
        ]

        if len(image_files) == 0:
            print(f"  ⚠️ No images found in {source_dir}")
            continue

        # Split into train/val/test
        train_files, test_files = train_test_split(
            image_files, test_size=TEST_SPLIT, random_state=42
        )
        train_files, val_files = train_test_split(
            train_files, test_size=VALIDATION_SPLIT / (1 - TEST_SPLIT), random_state=42
        )

        # Copy files
        for f in tqdm(train_files, desc=f"  Train - {label}"):
            shutil.copy2(f, dirs["train"][label] / f.name)

        for f in tqdm(val_files, desc=f"  Val   - {label}"):
            shutil.copy2(f, dirs["val"][label] / f.name)

        for f in tqdm(test_files, desc=f"  Test  - {label}"):
            shutil.copy2(f, dirs["test"][label] / f.name)

        print(
            f"  ✅ {label}: {len(train_files)} train, "
            f"{len(val_files)} val, {len(test_files)} test"
        )

    print("✅ Dataset organization complete!")
    return dirs


def get_dataset_stats(data_dir: Path = PROCESSED_DATA_DIR) -> dict:
    """Get statistics about the organized dataset."""
    stats = {}

    for split in ["train", "val", "test"]:
        stats[split] = {}
        split_dir = data_dir / split
        if not split_dir.exists():
            continue

        for label in CLASS_LABELS:
            dir_name = get_class_directory_name(label)
            class_dir = split_dir / dir_name
            if class_dir.exists():
                count = len([
                    f for f in class_dir.iterdir()
                    if f.suffix.lower() in [".jpg", ".jpeg", ".png", ".tif", ".tiff"]
                ])
                stats[split][label] = count
            else:
                stats[split][label] = 0

    return stats


def verify_dataset(data_dir: Path = PROCESSED_DATA_DIR) -> bool:
    """Verify dataset integrity."""
    stats = get_dataset_stats(data_dir)
    total = 0
    all_good = True

    print("\n📊 Dataset Statistics:")
    print("-" * 50)

    for split in ["train", "val", "test"]:
        if split not in stats:
            print(f"  ❌ Missing split: {split}")
            all_good = False
            continue

        split_total = sum(stats[split].values())
        total += split_total
        print(f"\n  {split.upper()} ({split_total} images):")

        for label, count in stats[split].items():
            status = "✅" if count > 0 else "❌"
            print(f"    {status} {label}: {count}")
            if count == 0:
                all_good = False

    print(f"\n  Total images: {total}")
    print("-" * 50)

    return all_good


if __name__ == "__main__":
    organize_dataset()
    verify_dataset()
