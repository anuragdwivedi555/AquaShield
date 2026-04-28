#!/usr/bin/env bash
set -euo pipefail

mkdir -p data/raw

echo "Installing Kaggle CLI if needed..."
pip install kaggle

echo "Place kaggle.json in ~/.kaggle/ before running this script."
echo "Downloading sample water-body dataset..."
kaggle datasets download -d franciscoescobar/satellite-images-of-water-bodies -p data/raw/

for zip_file in data/raw/*.zip; do
  if [ -e "$zip_file" ]; then
    unzip -o "$zip_file" -d data/raw/
  fi
done

echo "Download complete. Organize your class folders under data/raw/ before training."
