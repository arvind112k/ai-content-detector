import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.feature_engineering import extract_text_statistics


class EmbeddingExtractor:
    """Lazy-loading wrapper around SentenceTransformer for dense text embeddings."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        encoder: Any | None = None,
    ):
        self.model_name = model_name
        self._encoder = encoder

    def _get_encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer

            self._encoder = SentenceTransformer(self.model_name)
        return self._encoder

    def encode(self, texts: Iterable[str], batch_size: int = 32) -> np.ndarray:
        text_list = [t if isinstance(t, str) else ("" if t is None else str(t)) for t in texts]
        encoder = self._get_encoder()
        embeddings = encoder.encode(
            text_list,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return np.asarray(embeddings, dtype=np.float32)


class ModernDetector:
    """Calibrated classifier combining dense transformer embeddings and stylometric features."""

    def __init__(
        self,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        random_state: int = 42,
        encoder: Any | None = None,
    ):
        self.embedding_model_name = embedding_model_name
        self.random_state = random_state
        self.extractor = EmbeddingExtractor(model_name=embedding_model_name, encoder=encoder)
        self.scaler = StandardScaler()
        self.classifier = CalibratedClassifierCV(
            estimator=LogisticRegression(max_iter=1000, C=1.0, random_state=random_state),
            method="sigmoid",
            cv=3,
        )

    def _build_features(self, raw_texts: Iterable[str], fit_scaler: bool = False) -> np.ndarray:
        text_list = [t if isinstance(t, str) else ("" if t is None else str(t)) for t in raw_texts]
        embeddings = self.extractor.encode(text_list)
        stats = extract_text_statistics(text_list)
        scaled_stats = (
            self.scaler.fit_transform(stats) if fit_scaler else self.scaler.transform(stats)
        )
        return np.hstack([embeddings, scaled_stats])

    def fit(self, raw_texts: Iterable[str], labels: np.ndarray) -> "ModernDetector":
        features = self._build_features(raw_texts, fit_scaler=True)
        self.classifier.fit(features, labels)
        return self

    def predict_proba(self, raw_texts: Iterable[str]) -> np.ndarray:
        features = self._build_features(raw_texts, fit_scaler=False)
        return self.classifier.predict_proba(features)

    def predict(self, raw_texts: Iterable[str]) -> np.ndarray:
        features = self._build_features(raw_texts, fit_scaler=False)
        return self.classifier.predict(features)

    def save(self, model_path: str | Path, scaler_path: str | Path) -> None:
        os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
        os.makedirs(os.path.dirname(scaler_path) or ".", exist_ok=True)
        joblib.dump(
            {
                "classifier": self.classifier,
                "embedding_model_name": self.embedding_model_name,
                "random_state": self.random_state,
            },
            model_path,
        )
        joblib.dump(self.scaler, scaler_path)

    @classmethod
    def load(
        cls,
        model_path: str | Path,
        scaler_path: str | Path,
        encoder: Any | None = None,
    ) -> "ModernDetector":
        payload = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        detector = cls(
            embedding_model_name=payload["embedding_model_name"],
            random_state=int(payload.get("random_state", 42)),
            encoder=encoder,
        )
        detector.classifier = payload["classifier"]
        detector.scaler = scaler
        return detector
