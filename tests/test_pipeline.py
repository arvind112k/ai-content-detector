import os
import tempfile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV

from api.app import app, bundle
from src.data_preprocessing import TextPreprocessor
from src.embeddings import ModernDetector
from src.explainability import chunk_text, detect_text_warnings, explain_with_shap
from src.feature_engineering import STYLOMETRIC_FEATURE_NAMES, FeatureEngineer
from src.settings import Settings


class DummyEncoder:
    """Deterministic lightweight encoder for offline unit testing."""

    def encode(self, texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True):
        vecs = []
        for t in texts:
            s = str(t).lower()
            v = np.array(
                [
                    1.0 if "artificial" in s or "model" in s else 0.1,
                    1.0 if "coffee" in s or "cat" in s else 0.1,
                    float(len(s) % 17) / 17.0,
                    float(len(s.split()) % 11) / 11.0,
                ],
                dtype=np.float32,
            )
            norm = np.linalg.norm(v)
            vecs.append(v / norm if norm > 0 else v)
        return np.vstack(vecs)


def test_settings_from_yaml_and_env(monkeypatch):
    monkeypatch.setenv("AI_DETECTOR_RATE_LIMIT_PER_MINUTE", "120")
    settings = Settings.from_yaml("configs/config.yaml")
    assert settings.tfidf_max_features == 10000
    assert settings.tfidf_ngram_range == (1, 2)
    assert settings.rate_limit_per_minute == 120


def test_text_preprocessor_cleans_and_lemmatizes():
    preprocessor = TextPreprocessor()
    raw = "Running FASTER! Visit https://example.com for more details, 123."
    cleaned = preprocessor.preprocess(raw)
    assert "http" not in cleaned
    assert "123" not in cleaned
    assert "!" not in cleaned
    assert cleaned == cleaned.lower()
    assert len(cleaned) > 0


def test_text_preprocessor_handles_empty_and_none():
    preprocessor = TextPreprocessor()
    assert preprocessor.preprocess("") == ""
    assert preprocessor.preprocess(None) == ""


def test_feature_engineer_stylometrics_and_roundtrip():
    clean_texts = [
        "machine learning model generate text",
        "yesterday walked dog park sunny morning",
        "artificial intelligence system produce coherent essay",
        "cooked pasta dinner watched movie friend",
    ]
    raw_texts = [
        "Machine learning models generate text. It is structured.",
        "Yesterday I walked my dog in the park on a sunny morning! What a great day.",
        "Artificial intelligence systems produce coherent essays.",
        "I cooked pasta for dinner and watched a movie with a friend.",
    ]

    fe = FeatureEngineer(max_features=100, ngram_range=(1, 2))
    X = fe.fit_transform(clean_texts, raw_texts=raw_texts)

    expected_cols = len(fe.vectorizer.vocabulary_) + len(STYLOMETRIC_FEATURE_NAMES)
    assert X.shape == (4, expected_cols)
    assert len(fe.get_feature_names()) == expected_cols

    with tempfile.TemporaryDirectory() as tmpdir:
        vec_path = os.path.join(tmpdir, "vec.joblib")
        fe.save(vec_path)
        loaded_fe = FeatureEngineer.load(vec_path)
        X_loaded = loaded_fe.transform(clean_texts, raw_texts=raw_texts)
        assert X_loaded.shape == X.shape
        assert np.allclose(X.toarray(), X_loaded.toarray())


def test_chunk_text_and_edge_case_warnings():
    long_doc = " ".join(["word"] * 520)
    chunks = chunk_text(long_doc, max_words=250, overlap_words=50)
    assert len(chunks) >= 3

    short_warnings = detect_text_warnings("Too short.", short_text_min_words=15)
    assert any("Short input" in w for w in short_warnings)

    non_en_warnings = detect_text_warnings(
        "これは日本語のテスト文章です。機械学習のテストを行っています。"
    )
    assert any("non-English" in w for w in non_en_warnings)


def test_modern_detector_and_shap_explanations():
    texts = [
        "Artificial intelligence models generate structured paragraphs consistently.",
        "Language models synthesize coherent explanations across domains.",
        "I spilled coffee on my keyboard and my cat walked across the desk!",
        "Honestly I forgot my umbrella on the bus this rainy Tuesday.",
    ] * 4
    labels = np.array([1, 1, 0, 0] * 4)

    detector = ModernDetector(encoder=DummyEncoder())
    detector.fit(texts, labels)
    probs = detector.predict_proba(texts[:2])
    assert probs.shape == (2, 2)
    assert np.allclose(probs.sum(axis=1), 1.0)

    preprocessor = TextPreprocessor()
    cleaned = [preprocessor.preprocess(t) for t in texts]
    fe = FeatureEngineer(max_features=50, ngram_range=(1, 2))
    X = fe.fit_transform(cleaned, raw_texts=texts)
    clf = LGBMClassifier(n_estimators=10, random_state=42, verbose=-1)
    clf.fit(X, labels)

    explanations = explain_with_shap(clf, X[0], fe.get_feature_names(), top_k=5)
    assert len(explanations) == 5
    assert all(e["direction"] in {"AI", "Human"} for e in explanations)


@pytest.fixture
def configured_client():
    """Ensure API bundle is loaded with deterministic test artifacts."""
    preprocessor = TextPreprocessor()
    texts = [
        "Artificial intelligence generates structured text with consistent phrasing.",
        "Large language models synthesize information across diverse domains.",
        "Honestly I just grabbed coffee and forgot my umbrella on the bus today.",
        "My cat knocked over the plant again, what a chaotic Tuesday morning!",
    ] * 5
    labels = np.array([1, 1, 0, 0] * 5)
    cleaned = [preprocessor.preprocess(t) for t in texts]

    fe = FeatureEngineer(max_features=100, ngram_range=(1, 2))
    X = fe.fit_transform(cleaned, raw_texts=texts)
    base_clf = LGBMClassifier(n_estimators=10, random_state=42, verbose=-1)
    calibrated = CalibratedClassifierCV(estimator=base_clf, method="sigmoid", cv=3)
    calibrated.fit(X, labels)

    modern = ModernDetector(encoder=DummyEncoder())
    modern.fit(texts, labels)

    bundle.preprocessor = preprocessor
    bundle.feature_engineer = fe
    bundle.baseline_model = calibrated
    bundle.modern_detector = modern
    bundle.tree_explainer = None

    class DummyTransformerDetector:
        def predict_proba(self, input_texts):
            return np.array(
                [[0.05, 0.95] if "artificial" in t.lower() else [0.92, 0.08] for t in input_texts],
                dtype=np.float32,
            )

    class DummyPerplexityAnalyzer:
        def analyze(self, text):
            return {
                "perplexity": 18.4,
                "top10_ratio": 0.62,
                "top100_ratio": 0.89,
                "mean_log_rank": 1.85,
                "ppl_burstiness": 0.21,
            }

    bundle.transformer_detector = DummyTransformerDetector()
    bundle.perplexity_analyzer = DummyPerplexityAnalyzer()

    with TestClient(app) as client:
        yield client


def test_ui_and_health_endpoints(configured_client):
    ui_res = configured_client.get("/")
    assert ui_res.status_code == 200
    assert "AI vs Human Content Detector" in ui_res.text

    health_res = configured_client.get("/health")
    assert health_res.status_code == 200
    data = health_res.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert "transformer" in data["available_models"]
    assert "baseline" in data["available_models"]
    assert "modern" in data["available_models"]


def test_predict_and_batch_and_file_endpoints(configured_client):
    res = configured_client.post(
        "/predict",
        json={
            "text": "Artificial intelligence models generate fluent paragraphs efficiently. They maintain uniform structure.",
            "model": "baseline",
            "explain": True,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["label"] in {"AI", "Human"}
    assert 0.0 <= data["confidence"] <= 1.0
    assert abs((data["ai_probability"] + data["human_probability"]) - 1.0) < 1e-4
    assert len(data["explanations"]) > 0
    assert len(data["sentence_highlights"]) == 2
    assert data["llm_metrics"]["perplexity"] == 18.4

    tr_res = configured_client.post(
        "/predict",
        json={
            "text": "Artificial intelligence models generate fluent paragraphs efficiently.",
            "model": "transformer",
            "explain": True,
        },
    )
    assert tr_res.status_code == 200
    assert tr_res.json()["label"] == "AI"
    assert tr_res.json()["model_used"] == "desklib_deberta_v3_large"

    batch_res = configured_client.post(
        "/predict/batch",
        json={
            "texts": [
                "Artificial intelligence models generate fluent paragraphs.",
                "I walked my dog and spilled coffee on my jacket.",
            ],
            "model": "modern",
            "explain": False,
        },
    )
    assert batch_res.status_code == 200
    assert len(batch_res.json()["results"]) == 2

    file_res = configured_client.post(
        "/predict/file",
        files={
            "file": ("sample.txt", b"Artificial intelligence models generate text.", "text/plain")
        },
        data={"model": "baseline", "explain": "true"},
    )
    assert file_res.status_code == 200
    assert file_res.json()["label"] in {"AI", "Human"}


def test_predict_endpoint_rejects_empty_text(configured_client):
    assert configured_client.post("/predict", json={"text": "   "}).status_code == 422
    assert configured_client.post("/predict", json={"text": ""}).status_code == 422
