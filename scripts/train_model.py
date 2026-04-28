"""
AquaShield AI - Model Training Script
Convenience script to run the full training pipeline.
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.model.train import train_pollution_classifier, train_severity_model
from src.data.dataset import organize_dataset, verify_dataset
from config.config import PROCESSED_DATA_DIR, EPOCHS, BATCH_SIZE


def main():
    parser = argparse.ArgumentParser(description="AquaShield AI - Train CNN Models")
    parser.add_argument(
        "--model",
        type=str,
        choices=["pollution", "severity", "both"],
        default="pollution",
        help="Which model to train",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size")
    parser.add_argument("--no-finetune", action="store_true", help="Skip fine-tuning phase")
    parser.add_argument("--organize", action="store_true", help="Organize dataset before training")
    args = parser.parse_args()

    # Organize dataset if requested
    if args.organize:
        print("\n📂 Organizing dataset...")
        organize_dataset()

    # Verify dataset
    print("\n🔍 Verifying dataset...")
    if not verify_dataset():
        print("\n⚠️ Dataset verification failed!")
        print("   Generate sample data: python scripts/generate_sample_data.py")
        print("   Then organize: python scripts/train_model.py --organize")
        return

    # Train models
    if args.model in ["pollution", "both"]:
        print("\n" + "=" * 60)
        print("Training Pollution Classification Model")
        print("=" * 60)
        train_pollution_classifier(
            epochs=args.epochs,
            batch_size=args.batch_size,
            fine_tune=not args.no_finetune,
        )

    if args.model in ["severity", "both"]:
        print("\n" + "=" * 60)
        print("Training Severity Prediction Model")
        print("=" * 60)
        train_severity_model(
            epochs=args.epochs,
            batch_size=args.batch_size,
        )

    print("\n✅ Training complete!")


if __name__ == "__main__":
    main()
