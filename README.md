# AI vs Human Content Detector

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![uv](https://img.shields.io/badge/Package%20Manager-uv-DE5FE9)
![Ruff](https://img.shields.io/badge/Linter-Ruff-D7FF64?logo=ruff&logoColor=black)

A production-ready NLP detection service and interactive web app that classifies text as **AI-generated** or **Human-written**. It combines a **RAID-leading DeBERTa-v3-large detector**, a fast calibrated **TF-IDF + LightGBM** baseline, and **zero-shot LLM perplexity & SHAP explainability** behind a typed FastAPI backend.

---

## Key Capabilities

- **Three Detection Branches**
  - **DeBERTa-v3 RAID (`desklib/ai-text-detector-v1.01`)** — Pretrained DeBERTa-v3-large transformer fine-tuned on the RAID benchmark for modern LLMs and adversarial/humanized prompts.
  - **Baseline (`TF-IDF + Stylometrics + Calibrated LightGBM`)** — Sub-millisecond inference combining 1–2 n-gram TF-IDF with 12 stylometric signals (sentence length variance, burstiness, hapax ratio, type-token ratio).
  - **Modern Embeddings (`all-MiniLM-L6-v2 + Stylometrics`)** — Dense sentence embeddings paired with scaled stylometric features and sigmoid probability calibration.
- **Explainability & Statistical Signals**
  - **SHAP Feature Contributions** (`shap.TreeExplainer`) showing top n-gram and stylometric drivers.
  - **LLM Perplexity & Token Predictability** (`distilgpt2`) reporting perplexity, top-10/top-100 token ratios, mean log-rank, and sentence perplexity burstiness.
  - **Sentence-Level Highlights** coloring individual sentences by AI likelihood.
- **Robustness & Production API**
  - Overlapping word-window chunking for long documents, plus warnings for short (<15 words) or predominantly non-English inputs.
  - FastAPI `lifespan` model loading, CORS, sliding-window rate limiting, batch inference, `.txt`/`.pdf` upload, and a built-in dark-mode web UI.

---

## Architecture

```mermaid
flowchart LR
    A[Text / .txt / .pdf] --> B{Edge-Case Checks}
    B -->|Short or Non-ASCII| W[Warnings]
    B -->|Long Document| C[Overlapping Chunker]
    C --> D[DeBERTa-v3 RAID<br/>desklib/ai-text-detector-v1.01]
    C --> E[Baseline<br/>TF-IDF + Stylometrics + LightGBM]
    C --> F[Modern<br/>MiniLM Embeddings + Stylometrics]
    D & E & F --> G[Explainability<br/>SHAP + distilgpt2 Perplexity + Sentence Highlights]
    G --> H[FastAPI Service & Web UI]
```

---

## Benchmark Results

Evaluated on held-out test samples from the balanced 10,000-sample `Hello-SimpleAI/HC3` split (`80/20` stratified, `random_state=42`):

| Model Branch | Eval Split | Accuracy | F1 Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `desklib/ai-text-detector-v1.01` (DeBERTa-v3-large) | 100 samples | **0.9800** | **0.9800** | **1.0000** | — |
| `baseline_tfidf_lgbm` (TF-IDF + Stylometrics + LightGBM) | 2,000 samples | 0.9665 | 0.9665 | 0.9955 | 0.9957 |
| `modern_embedding_stylometric` (`all-MiniLM-L6-v2` + Stylometrics) | 2,000 samples | 0.9360 | 0.9366 | 0.9757 | 0.9682 |

> **Note:** Short inputs under 15–30 words carry higher variance across all detectors; multi-sentence paragraphs (50+ words) yield the most reliable predictions.

---

## Quickstart

### 1. Setup with `uv`

```powershell
# Install runtime and dev dependencies (pytest, httpx, ruff)
uv sync --group dev

# Download NLTK corpora into the local virtual environment
uv run python -c "import nltk; nltk.download('stopwords', download_dir='.venv/nltk_data'); nltk.download('wordnet', download_dir='.venv/nltk_data')"
```

### 2. Prepare Data, Train & Benchmark

```powershell
# Download balanced HC3 dataset (10,000 samples)
uv run python -m src.download_dataset

# Ingest, preprocess, train baseline + embedding models, and evaluate
uv run python -m src.run_ingestion
uv run python -m src.preprocess_pipeline
uv run python -m src.train_model
uv run python -m src.evaluate_model
```

### 3. Launch the Web UI & API

```powershell
uv run uvicorn api.app:app --host 0.0.0.0 --port 8000
```

- **Web UI**: [http://localhost:8000](http://localhost:8000) — paste text or upload `.txt`/`.pdf` files, switch models, and inspect confidence bars, sentence highlights, perplexity metrics, and SHAP explanations.
- **Interactive Swagger Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Interactive browser UI |
| `GET` | `/health` | Service status and loaded model branches |
| `POST` | `/predict` | Classify a single text with optional explanations |
| `POST` | `/predict/batch` | Classify up to 50 texts in one request |
| `POST` | `/predict/file` | Upload and analyze a `.txt` or `.pdf` file |

### Example Request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Artificial intelligence systems are increasingly used to draft structured reports and summarize complex topics across industries.",
    "model": "transformer",
    "explain": true
  }'
```

---

## Configuration (`pydantic-settings`)

Default paths and model names live in [`configs/config.yaml`](configs/config.yaml) and can be overridden at runtime via environment variables prefixed with `AI_DETECTOR_` (see [`src/settings.py`](src/settings.py)), e.g.:

- `AI_DETECTOR_RATE_LIMIT_PER_MINUTE=120`
- `AI_DETECTOR_TRANSFORMER_DETECTOR_NAME=desklib/ai-text-detector-v1.01`

---

## Docker

```powershell
docker build -t ai-content-detector .
docker run -p 8000:8000 ai-content-detector
```

---

## Development & CI

```powershell
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```

---

## Project Structure

```text
ai-content-detector/
├── .github/workflows/ci.yml    # GitHub Actions CI (ruff lint/format + pytest)
├── api/
│   ├── app.py                  # FastAPI app (lifespan, CORS, rate limit, endpoints)
│   └── static/index.html       # Interactive web UI
├── configs/
│   └── config.yaml             # Relative paths, TF-IDF, and model defaults
├── data/                       # Raw and processed datasets
├── models/                     # Trained LightGBM, TF-IDF, and MiniLM artifacts
├── reports/                    # Saved evaluation and benchmark JSON reports
├── src/
│   ├── settings.py             # pydantic-settings configuration
│   ├── download_dataset.py     # Balanced HC3 dataset downloader
│   ├── data_ingestion.py       # Validation & label normalization
│   ├── data_preprocessing.py   # Cleaning, stopword removal, lemmatization
│   ├── feature_engineering.py  # TF-IDF + 12 stylometric features
│   ├── embeddings.py           # MiniLM embeddings + calibrated classifier
│   ├── modern_detector.py      # Desklib DeBERTa-v3 + distilgpt2 perplexity
│   ├── explainability.py       # SHAP TreeExplainer, chunking, edge-case warnings
│   ├── train_model.py          # Model training entrypoint
│   └── evaluate_model.py       # Accuracy, F1, ROC-AUC, PR-AUC benchmarking
├── tests/
│   └── test_pipeline.py        # Unit and FastAPI integration tests
├── Dockerfile
└── pyproject.toml
```
