# AquaShield AI

Remote sensing for water body pollution detection using EfficientNetB0 plus Gemma analysis.

## Canonical Build

This repo now follows `/Users/pohorrid/Downloads/SKILL.md` as the source of truth.

- CNN handles detection and classification.
- Gemma explains the CNN result and suggests actions.
- The canonical runtime is the single-page Streamlit app in `dashboard/app.py`.
- Analysis records and alerts can be persisted to Neon PostgreSQL through `DATABASE_URL`.

## Python Version

Use Python `3.10` or `3.11`.

Do not use the checked-in `venv` for the final setup. It currently uses Python `3.14`, which is not the intended TensorFlow environment for this project.

## Quick Start

### 1. Create a clean environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Hugging Face access

```bash
cp .env.example .env
```

By default the project now uses Ollama with:

```bash
GEMMA_BACKEND=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=gemma3:4b
```

Recommended setup:

```bash
ollama pull gemma3:4b
ollama serve
```

If you prefer Hugging Face instead, set:

```bash
HF_TOKEN=your_token
GEMMA_BACKEND=huggingface
GEMMA_MODEL_NAME=google/gemma-3-1b-it
```

If you are using Neon PostgreSQL, also set:

```bash
DATABASE_URL=postgresql://USER:PASSWORD@YOUR-NEON-HOST/DBNAME?sslmode=require
```

The app will create its tables automatically on first successful connection.

### 3. Prepare the dataset

Place images into:

```text
data/raw/
├── clean_water/
├── algal_bloom/
├── oil_spill/
├── sewage/
└── industrial_waste/
```

Then organize the dataset:

```bash
python scripts/organize_dataset.py
```

Optional Kaggle helper:

```bash
bash scripts/download_kaggle_data.sh
```

### 4. Train the CNN

```bash
python src/train.py
```

This produces:

- `models/aquashield_efficientnet.h5`
- `models/label_encoder.pkl`

### 5. Launch the dashboard

```bash
streamlit run dashboard/app.py
```

When `DATABASE_URL` is configured, each analysis run is stored with:

- uploaded image bytes and file metadata
- location
- predicted class, confidence, severity, and probability distribution
- Gemma enabled/disabled state and backend/model metadata
- final report text and report source
- generated alert details

## Project Flow

```text
Satellite Image
-> Preprocessing
-> EfficientNetB0 CNN
-> Pollution Detection
-> Severity Logic
-> Gemma Analysis
-> Alert + Dashboard Report
```

## Canonical Public Interfaces

- `src/preprocess.py`
- `src/train.py`
- `src/predict.py`
- `src/gemma_analysis.py`
- `src/alert_system.py`
- `src/database.py`
- `src/utils.py`
- `dashboard/app.py`

## Classes

- `clean_water`
- `algal_bloom`
- `oil_spill`
- `sewage`
- `industrial_waste`

## Tests

Run:

```bash
pytest tests/ -v
```

The included tests cover:

- prediction output and severity logic
- Gemma fallback behavior
- alert generation
- dashboard smoke scenarios
- a mocked training smoke path

## Notes

- Gemma live analysis uses Ollama with `gemma3:4b` by default.
- If Ollama is unavailable, the dashboard falls back to a rule-based report.
- Hugging Face is still supported as an optional backend.
- Validation accuracy depends on dataset quality and balance; code alone does not guarantee the target metric.
