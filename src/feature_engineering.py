import os
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer

from src.settings import Settings

PUNCTUATION_CHARS = set(".,!?;:-'\"")
SENTENCE_SPLIT_RE = re.compile(r"[.!?]+(?:\s+|$)")

STYLOMETRIC_FEATURE_NAMES = [
    "stat:char_count",
    "stat:word_count",
    "stat:avg_word_len",
    "stat:sentence_count",
    "stat:avg_sentence_len",
    "stat:sentence_len_std",
    "stat:burstiness",
    "stat:upper_ratio",
    "stat:digit_ratio",
    "stat:punct_ratio",
    "stat:unique_word_ratio",
    "stat:hapax_ratio",
]


def extract_text_statistics(texts: Iterable[str]) -> np.ndarray:
    """Compute stylometric and lexical statistics for each text."""
    rows: list[list[float]] = []
    for text in texts:
        s = text if isinstance(text, str) else ("" if text is None else str(text))
        char_count = len(s)
        words = s.split()
        word_count = len(words)
        avg_word_len = char_count / word_count if word_count > 0 else 0.0

        sentences = [seg.strip() for seg in SENTENCE_SPLIT_RE.split(s) if seg.strip()]
        sentence_count = len(sentences) if sentences else (1 if word_count > 0 else 0)
        if sentences:
            sent_lengths = [len(seg.split()) for seg in sentences]
            avg_sentence_len = float(np.mean(sent_lengths))
            sentence_len_std = float(np.std(sent_lengths))
        else:
            avg_sentence_len = float(word_count)
            sentence_len_std = 0.0
        burstiness = sentence_len_std / avg_sentence_len if avg_sentence_len > 0 else 0.0

        upper_ratio = sum(1 for c in s if c.isupper()) / char_count if char_count > 0 else 0.0
        digit_ratio = sum(1 for c in s if c.isdigit()) / char_count if char_count > 0 else 0.0
        punct_ratio = (
            sum(1 for c in s if c in PUNCTUATION_CHARS) / char_count if char_count > 0 else 0.0
        )

        lower_words = [w.lower() for w in words]
        unique_word_ratio = len(set(lower_words)) / word_count if word_count > 0 else 0.0
        word_freq = Counter(lower_words)
        hapax_count = sum(1 for freq in word_freq.values() if freq == 1)
        hapax_ratio = hapax_count / word_count if word_count > 0 else 0.0

        rows.append(
            [
                float(char_count),
                float(word_count),
                float(avg_word_len),
                float(sentence_count),
                float(avg_sentence_len),
                float(sentence_len_std),
                float(burstiness),
                float(upper_ratio),
                float(digit_ratio),
                float(punct_ratio),
                float(unique_word_ratio),
                float(hapax_ratio),
            ]
        )
    return np.asarray(rows, dtype=np.float32)


class FeatureEngineer:
    """Combines TF-IDF n-gram features with stylometric text statistics."""

    def __init__(
        self,
        max_features: int = 10000,
        ngram_range: tuple[int, int] = (1, 2),
        use_text_stats: bool = True,
    ):
        self.max_features = max_features
        self.ngram_range = tuple(ngram_range)
        self.use_text_stats = use_text_stats
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
        )

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "FeatureEngineer":
        cfg = settings or Settings.from_yaml()
        return cls(
            max_features=cfg.tfidf_max_features,
            ngram_range=cfg.tfidf_ngram_range,
        )

    @classmethod
    def from_config(cls, config_path: str | Path = "configs/config.yaml") -> "FeatureEngineer":
        return cls.from_settings(Settings.from_yaml(config_path))

    def get_feature_names(self) -> list[str]:
        tfidf_names = list(self.vectorizer.get_feature_names_out())
        if self.use_text_stats:
            return tfidf_names + STYLOMETRIC_FEATURE_NAMES
        return tfidf_names

    @staticmethod
    def _normalize_texts(texts: Iterable[str]) -> list[str]:
        return [
            "" if t is None or (isinstance(t, float) and np.isnan(t)) else str(t) for t in texts
        ]

    def fit_transform(
        self,
        clean_texts: Iterable[str],
        raw_texts: Iterable[str] | None = None,
    ) -> csr_matrix:
        clean_list = self._normalize_texts(clean_texts)
        tfidf_matrix = self.vectorizer.fit_transform(clean_list)
        if not self.use_text_stats:
            return tfidf_matrix
        stats_source = clean_list if raw_texts is None else self._normalize_texts(raw_texts)
        stats = csr_matrix(extract_text_statistics(stats_source))
        return hstack([tfidf_matrix, stats], format="csr")

    def transform(
        self,
        clean_texts: Iterable[str],
        raw_texts: Iterable[str] | None = None,
    ) -> csr_matrix:
        clean_list = self._normalize_texts(clean_texts)
        tfidf_matrix = self.vectorizer.transform(clean_list)
        if not self.use_text_stats:
            return tfidf_matrix
        stats_source = clean_list if raw_texts is None else self._normalize_texts(raw_texts)
        stats = csr_matrix(extract_text_statistics(stats_source))
        return hstack([tfidf_matrix, stats], format="csr")

    def save(self, path: str | Path = "models/tfidf_vectorizer.joblib") -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        payload = {
            "vectorizer": self.vectorizer,
            "max_features": self.max_features,
            "ngram_range": self.ngram_range,
            "use_text_stats": self.use_text_stats,
        }
        joblib.dump(payload, path)

    @classmethod
    def load(cls, path: str | Path = "models/tfidf_vectorizer.joblib") -> "FeatureEngineer":
        data = joblib.load(path)
        if isinstance(data, cls):
            return data
        obj = cls(
            max_features=int(data["max_features"]),
            ngram_range=tuple(data["ngram_range"]),
            use_text_stats=bool(data.get("use_text_stats", True)),
        )
        obj.vectorizer = data["vectorizer"]
        return obj


def run_feature_engineering(config_path: str = "configs/config.yaml") -> FeatureEngineer:
    settings = Settings.from_yaml(config_path)
    df = pd.read_csv(settings.cleaned_path)
    clean_texts = df["clean_text"].fillna("")
    raw_texts = df["text"].fillna("") if "text" in df.columns else clean_texts

    fe = FeatureEngineer.from_settings(settings)
    features = fe.fit_transform(clean_texts, raw_texts=raw_texts)
    fe.save(settings.baseline_vectorizer_path)
    print(
        f"Feature engineering complete. Shape: {features.shape}. "
        f"Saved to {settings.baseline_vectorizer_path}"
    )
    return fe


if __name__ == "__main__":
    run_feature_engineering()
