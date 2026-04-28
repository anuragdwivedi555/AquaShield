"""
AquaShield AI - Sample Data Generator
Generates synthetic satellite-like water body images for testing/demo purposes.
This creates realistic-looking test images when real datasets aren't available.
"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.config import RAW_DATA_DIR, IMG_SIZE, CLASS_LABELS
from src.data.dataset import get_class_directory_name


def generate_clean_water(size: tuple = (224, 224)) -> np.ndarray:
    """Generate synthetic clean water satellite image."""
    img = np.zeros((*size, 3), dtype=np.uint8)

    # Deep blue water base
    base_blue = np.random.randint(140, 200)
    base_green = np.random.randint(60, 100)
    img[:, :, 0] = np.random.randint(20, 50, size)  # R
    img[:, :, 1] = np.random.normal(base_green, 15, size).clip(0, 255)  # G
    img[:, :, 2] = np.random.normal(base_blue, 20, size).clip(0, 255)  # B

    # Add water texture (wave patterns)
    for _ in range(3):
        freq = np.random.uniform(0.01, 0.05)
        phase = np.random.uniform(0, 2 * np.pi)
        y_coords = np.arange(size[0]).reshape(-1, 1)
        x_coords = np.arange(size[1]).reshape(1, -1)
        wave = (np.sin(freq * x_coords + phase) * np.cos(freq * y_coords * 0.7) * 15).astype(np.int16)
        img = np.clip(img.astype(np.int16) + wave[:, :, np.newaxis], 0, 255).astype(np.uint8)

    # Gaussian blur for natural look
    img = cv2.GaussianBlur(img, (5, 5), 1.5)

    return img


def generate_algal_bloom(size: tuple = (224, 224)) -> np.ndarray:
    """Generate synthetic algal bloom satellite image."""
    img = generate_clean_water(size)

    # Add green algal patches
    num_patches = np.random.randint(3, 8)
    for _ in range(num_patches):
        cx, cy = np.random.randint(30, size[0] - 30), np.random.randint(30, size[1] - 30)
        radius = np.random.randint(20, 60)

        y, x = np.ogrid[-cx:size[0] - cx, -cy:size[1] - cy]
        mask = (x * x + y * y <= radius * radius).astype(np.float32)
        mask = cv2.GaussianBlur(mask, (21, 21), 10)

        # Green-yellow algal color
        img[:, :, 0] = np.clip(img[:, :, 0] + (mask * np.random.randint(30, 80)).astype(np.uint8), 0, 255)
        img[:, :, 1] = np.clip(img[:, :, 1] + (mask * np.random.randint(80, 160)).astype(np.uint8), 0, 255)
        img[:, :, 2] = np.clip(img[:, :, 2] - (mask * np.random.randint(20, 60)).astype(np.uint8), 0, 255)

    img = cv2.GaussianBlur(img, (7, 7), 2)
    return img


def generate_oil_spill(size: tuple = (224, 224)) -> np.ndarray:
    """Generate synthetic oil spill satellite image."""
    img = generate_clean_water(size)

    # Add dark oil patches with iridescent shimmer
    num_patches = np.random.randint(2, 5)
    for _ in range(num_patches):
        # Create irregular oil shape using multiple overlapping ellipses
        mask = np.zeros(size, dtype=np.float32)
        num_ellipses = np.random.randint(3, 7)
        for _ in range(num_ellipses):
            cx = np.random.randint(40, size[0] - 40)
            cy = np.random.randint(40, size[1] - 40)
            axes = (np.random.randint(15, 50), np.random.randint(15, 50))
            angle = np.random.randint(0, 180)
            cv2.ellipse(mask, (cy, cx), axes, angle, 0, 360, 1.0, -1)

        mask = cv2.GaussianBlur(mask, (15, 15), 5)

        # Dark oily color with slight iridescence
        img[:, :, 0] = np.clip(img[:, :, 0] - (mask * 30).astype(np.uint8) + (mask * np.random.randint(0, 30)).astype(np.uint8), 0, 255)
        img[:, :, 1] = np.clip(img[:, :, 1] - (mask * 40).astype(np.uint8), 0, 255)
        img[:, :, 2] = np.clip(img[:, :, 2] - (mask * 60).astype(np.uint8), 0, 255)

        # Rainbow shimmer on oil
        shimmer = (np.sin(np.arange(size[1]) * 0.1) * 20).astype(np.int16)
        for ch in range(3):
            shift = int(ch * 2 * np.pi / 3)
            ch_shimmer = (np.sin(np.arange(size[1]) * 0.1 + shift) * 15 * mask).astype(np.int16)
            img[:, :, ch] = np.clip(img[:, :, ch].astype(np.int16) + ch_shimmer, 0, 255).astype(np.uint8)

    return img


def generate_sewage(size: tuple = (224, 224)) -> np.ndarray:
    """Generate synthetic sewage pollution satellite image."""
    img = generate_clean_water(size)

    # Brownish-grey turbid water
    turbidity_mask = np.random.uniform(0.3, 0.8, size).astype(np.float32)
    turbidity_mask = cv2.GaussianBlur(turbidity_mask, (31, 31), 15)

    # Brown/murky coloring
    img[:, :, 0] = np.clip(img[:, :, 0] + (turbidity_mask * np.random.randint(60, 100)).astype(np.uint8), 0, 255)
    img[:, :, 1] = np.clip(img[:, :, 1] + (turbidity_mask * np.random.randint(40, 70)).astype(np.uint8), 0, 255)
    img[:, :, 2] = np.clip(img[:, :, 2] - (turbidity_mask * np.random.randint(30, 70)).astype(np.uint8), 0, 255)

    # Add discharge point
    cx, cy = np.random.randint(50, size[0] - 50), np.random.randint(50, size[1] - 50)
    y, x = np.ogrid[-cx:size[0] - cx, -cy:size[1] - cy]
    discharge = np.exp(-(x * x + y * y) / (2 * 40 ** 2)).astype(np.float32)

    img[:, :, 0] = np.clip(img[:, :, 0] + (discharge * 80).astype(np.uint8), 0, 255)
    img[:, :, 1] = np.clip(img[:, :, 1] + (discharge * 50).astype(np.uint8), 0, 255)

    img = cv2.GaussianBlur(img, (5, 5), 1.5)
    return img


def generate_industrial_waste(size: tuple = (224, 224)) -> np.ndarray:
    """Generate synthetic industrial waste satellite image."""
    img = generate_clean_water(size)

    # Unnatural coloring (chemical discharge)
    color_type = np.random.choice(["reddish", "yellowish", "greenish", "dark"])

    mask = np.random.uniform(0.2, 0.7, size).astype(np.float32)
    mask = cv2.GaussianBlur(mask, (25, 25), 12)

    if color_type == "reddish":
        img[:, :, 0] = np.clip(img[:, :, 0] + (mask * 120).astype(np.uint8), 0, 255)
        img[:, :, 1] = np.clip(img[:, :, 1] - (mask * 20).astype(np.uint8), 0, 255)
    elif color_type == "yellowish":
        img[:, :, 0] = np.clip(img[:, :, 0] + (mask * 100).astype(np.uint8), 0, 255)
        img[:, :, 1] = np.clip(img[:, :, 1] + (mask * 80).astype(np.uint8), 0, 255)
    elif color_type == "greenish":
        img[:, :, 1] = np.clip(img[:, :, 1] + (mask * 100).astype(np.uint8), 0, 255)
        img[:, :, 2] = np.clip(img[:, :, 2] - (mask * 40).astype(np.uint8), 0, 255)
    else:
        img[:, :, 0] = np.clip(img[:, :, 0] - (mask * 30).astype(np.uint8), 0, 255)
        img[:, :, 1] = np.clip(img[:, :, 1] - (mask * 30).astype(np.uint8), 0, 255)
        img[:, :, 2] = np.clip(img[:, :, 2] - (mask * 30).astype(np.uint8), 0, 255)

    # Add discharge stream
    for _ in range(np.random.randint(1, 3)):
        start = (np.random.randint(0, size[1]), np.random.randint(0, size[0]))
        end = (np.random.randint(0, size[1]), np.random.randint(0, size[0]))
        thickness = np.random.randint(5, 20)
        stream_color = (
            np.random.randint(100, 200),
            np.random.randint(50, 150),
            np.random.randint(20, 80),
        )
        cv2.line(img, start, end, stream_color, thickness)

    img = cv2.GaussianBlur(img, (7, 7), 2)
    return img


# Generator mapping
GENERATORS = {
    "Clean Water": generate_clean_water,
    "Algal Bloom": generate_algal_bloom,
    "Oil Spill": generate_oil_spill,
    "Sewage": generate_sewage,
    "Industrial Waste": generate_industrial_waste,
}


def generate_sample_dataset(
    output_dir: str = None,
    images_per_class: int = 100,
    image_size: tuple = IMG_SIZE,
):
    """Generate a complete sample dataset for testing and demo purposes.

    Args:
        output_dir: Output directory (defaults to data/raw)
        images_per_class: Number of images to generate per class
        image_size: Size of generated images
    """
    if output_dir is None:
        output_dir = str(RAW_DATA_DIR)

    output_path = Path(output_dir)

    print("=" * 60)
    print("🎨 AquaShield AI - Sample Data Generator")
    print("=" * 60)
    print(f"Output directory: {output_path}")
    print(f"Images per class: {images_per_class}")
    print(f"Image size: {image_size}")
    print(f"Total images: {images_per_class * len(CLASS_LABELS)}")
    print()

    for label in CLASS_LABELS:
        dir_name = get_class_directory_name(label)
        class_dir = output_path / dir_name
        class_dir.mkdir(parents=True, exist_ok=True)

        generator = GENERATORS[label]

        print(f"  Generating {label}...")
        for i in tqdm(range(images_per_class), desc=f"    {label}"):
            img = generator(image_size)
            # Save as BGR for cv2
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            filename = class_dir / f"{dir_name}_{i + 1:04d}.jpg"
            cv2.imwrite(str(filename), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])

    total = images_per_class * len(CLASS_LABELS)
    print(f"\n✅ Generated {total} sample images in {output_path}")
    print("   Run 'python -m src.data.dataset' to organize into train/val/test splits")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate sample water body images")
    parser.add_argument("--count", type=int, default=100, help="Images per class")
    parser.add_argument("--output", type=str, default=None, help="Output directory")
    args = parser.parse_args()

    generate_sample_dataset(
        output_dir=args.output,
        images_per_class=args.count,
    )
