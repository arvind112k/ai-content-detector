from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Environment-aware application settings with YAML defaults."""

    model_config = SettingsConfigDict(
        env_prefix="AI_DETECTOR_",
        env_file=".env",
        extra="ignore",
    )

    config_path: Path = PROJECT_ROOT / "configs" / "config.yaml"
    dataset_path: Path = PROJECT_ROOT / "data" / "raw" / "ai_human_dataset.csv"
    processed_path: Path = PROJECT_ROOT / "data" / "processed" / "processed_data.csv"
    cleaned_path: Path = PROJECT_ROOT / "data" / "processed" / "cleaned_data.csv"

    models_dir: Path = PROJECT_ROOT / "models"
    baseline_model_path: Path = PROJECT_ROOT / "models" / "lgbm_model.joblib"
    baseline_vectorizer_path: Path = PROJECT_ROOT / "models" / "tfidf_vectorizer.joblib"
    modern_model_path: Path = PROJECT_ROOT / "models" / "modern_calibrated_model.joblib"
    modern_scaler_path: Path = PROJECT_ROOT / "models" / "modern_stylometric_scaler.joblib"

    reports_dir: Path = PROJECT_ROOT / "reports"
    metrics_path: Path = PROJECT_ROOT / "reports" / "evaluation_metrics.json"
    benchmark_path: Path = PROJECT_ROOT / "reports" / "benchmark_metrics.json"

    tfidf_max_features: int = 10000
    tfidf_ngram_range: tuple[int, int] = (1, 2)
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    transformer_detector_name: str = "desklib/ai-text-detector-v1.01"
    perplexity_model_name: str = "distilgpt2"

    test_size: float = 0.2
    random_state: int = 42

    # Chunking & robustness
    chunk_max_words: int = 250
    chunk_overlap_words: int = 50
    short_text_min_words: int = 15

    # API settings
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    rate_limit_per_minute: int = 60

    def resolve_path(self, path: Path) -> Path:
        return path if path.is_absolute() else PROJECT_ROOT / path

    @classmethod
    def from_yaml(cls, config_path: Path | str | None = None) -> "Settings":
        target = Path(config_path) if config_path else PROJECT_ROOT / "configs" / "config.yaml"
        if not target.is_absolute():
            target = PROJECT_ROOT / target

        overrides: dict[str, Any] = {}
        if target.exists():
            with open(target, encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}

            for key in ("dataset_path", "processed_path", "cleaned_path"):
                if key in raw:
                    overrides[key] = PROJECT_ROOT / raw[key]

            artifacts = raw.get("artifacts", {})
            if "models_dir" in artifacts:
                overrides["models_dir"] = PROJECT_ROOT / artifacts["models_dir"]
            if "model_path" in artifacts:
                overrides["baseline_model_path"] = PROJECT_ROOT / artifacts["model_path"]
            if "vectorizer_path" in artifacts:
                overrides["baseline_vectorizer_path"] = PROJECT_ROOT / artifacts["vectorizer_path"]
            if "modern_model_path" in artifacts:
                overrides["modern_model_path"] = PROJECT_ROOT / artifacts["modern_model_path"]
            if "modern_scaler_path" in artifacts:
                overrides["modern_scaler_path"] = PROJECT_ROOT / artifacts["modern_scaler_path"]
            if "metrics_path" in artifacts:
                overrides["metrics_path"] = PROJECT_ROOT / artifacts["metrics_path"]
            if "benchmark_path" in artifacts:
                overrides["benchmark_path"] = PROJECT_ROOT / artifacts["benchmark_path"]

            tfidf = raw.get("tfidf", {})
            if "max_features" in tfidf:
                overrides["tfidf_max_features"] = int(tfidf["max_features"])
            if "ngram_range" in tfidf:
                overrides["tfidf_ngram_range"] = tuple(tfidf["ngram_range"])

            model_cfg = raw.get("model", {})
            if "embedding_model" in model_cfg:
                overrides["embedding_model_name"] = str(model_cfg["embedding_model"])
            if "transformer_detector" in model_cfg:
                overrides["transformer_detector_name"] = str(model_cfg["transformer_detector"])
            if "perplexity_model" in model_cfg:
                overrides["perplexity_model_name"] = str(model_cfg["perplexity_model"])

            train_cfg = raw.get("train", {})
            if "test_size" in train_cfg:
                overrides["test_size"] = float(train_cfg["test_size"])
            if "random_state" in train_cfg:
                overrides["random_state"] = int(train_cfg["random_state"])

        return cls(**overrides)
