"""
AquaShield AI - Dataset Download Guide
Instructions and helpers for downloading real satellite imagery datasets.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.config import RAW_DATA_DIR, DATA_SOURCES


def print_download_instructions():
    """Print instructions for downloading datasets."""
    print("=" * 70)
    print("📡 AquaShield AI - Dataset Download Guide")
    print("=" * 70)

    print("""
╔══════════════════════════════════════════════════════════════════════╗
║                    DATASET SOURCES & INSTRUCTIONS                   ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  1. KAGGLE DATASETS (Recommended - Easiest)                         ║
║  ──────────────────────────────────────────                         ║
║  Search for these datasets on kaggle.com:                           ║
║                                                                      ║
║  • "water pollution detection satellite"                            ║
║  • "algal bloom detection"                                          ║
║  • "oil spill detection satellite imagery"                          ║
║  • "water quality satellite images"                                 ║
║  • "sentinel-2 water body classification"                           ║
║                                                                      ║
║  Specific recommended datasets:                                      ║
║  • Water Bodies Dataset (Satellite Images)                          ║
║  • Marine Oil Spill Dataset                                         ║
║  • Algal Bloom Detection Dataset                                    ║
║                                                                      ║
║  Download & extract into: data/raw/<class_name>/                    ║
║                                                                      ║
║  2. NASA EARTHDATA                                                   ║
║  ─────────────────                                                   ║
║  URL: https://earthdata.nasa.gov                                    ║
║  • Register for free account                                        ║
║  • Search for MODIS water quality products                          ║
║  • Download GeoTIFF format                                          ║
║                                                                      ║
║  3. USGS LANDSAT (via EarthExplorer)                                ║
║  ────────────────────────────────────                                ║
║  URL: https://earthexplorer.usgs.gov                                ║
║  • Use Landsat 8/9 Collection 2                                     ║
║  • Select water body regions                                        ║
║  • Download Level-2 surface reflectance                             ║
║                                                                      ║
║  4. SENTINEL-2 (via Copernicus Open Access Hub)                     ║
║  ──────────────────────────────────────────────                      ║
║  URL: https://scihub.copernicus.eu                                  ║
║  • Free registration required                                       ║
║  • 10m resolution multispectral data                                ║
║  • Excellent for water quality monitoring                           ║
║                                                                      ║
║  5. GOOGLE EARTH ENGINE                                              ║
║  ──────────────────────                                              ║
║  URL: https://earthengine.google.com                                ║
║  • Academic/research access available                               ║
║  • Programmatic access to satellite imagery                         ║
║  • Use Python API (ee library)                                      ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝

REQUIRED DIRECTORY STRUCTURE:
─────────────────────────────
data/raw/
├── Clean_Water/
│   ├── img001.jpg
│   └── ...
├── Algal_Bloom/
│   ├── img001.jpg
│   └── ...
├── Oil_Spill/
│   ├── img001.jpg
│   └── ...
├── Sewage/
│   ├── img001.jpg
│   └── ...
└── Industrial_Waste/
    ├── img001.jpg
    └── ...

SUPPORTED FORMATS: .jpg, .jpeg, .png, .tif, .tiff, .bmp

QUICK START (using synthetic data):
────────────────────────────────────
  python scripts/generate_sample_data.py --count 200
  python scripts/train_model.py --organize

""")

    print(f"📁 Raw data directory: {RAW_DATA_DIR}")
    print(f"🌐 Data source URLs:")
    for name, url in DATA_SOURCES.items():
        print(f"   • {name}: {url}")


if __name__ == "__main__":
    print_download_instructions()
