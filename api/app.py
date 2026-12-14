import io
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import shap
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator
from pypdf import PdfReader
from starlette.middleware.base import BaseHTTPMiddleware

from src.data_preprocessing import TextPreprocessor
from src.embeddings import ModernDetector
from src.explainability import (
    _unwrap_tree_estimator,
    chunk_text,
    detect_text_warnings,
    explain_with_shap,
    split_sentences,
)
from src.feature_engineering import FeatureEngineer
from src.modern_detector import PerplexityAnalyzer, TransformerAIDetector
from src.settings import Settings

STATIC_UI_PATH = Path(__file__).resolve().parent / "static" / "index.html"


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Input text to classify as AI or Human")
    model: Literal["baseline", "modern", "transformer"] = Field(
        default="transformer",
        description="Model branch to use for inference ('transformer', 'baseline', or 'modern').",
    )
    explain: bool = Field(
        default=True,
        description="Whether to include SHAP feature contributions, LLM metrics, and sentence highlights.",
    )

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Input text must not be empty or whitespace only.")
        return value


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=50)
    model: Literal["baseline", "modern", "transformer"] = "transformer"
    explain: bool = False

    @field_validator("texts")
    @classmethod
    def texts_must_not_be_blank(cls, values: list[str]) -> list[str]:
        for idx, item in enumerate(values):
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"Item at index {idx} must not be empty or whitespace only.")
        return values


class FeatureContribution(BaseModel):
    feature: str
    shap_value: float
    direction: Literal["AI", "Human"]


class SentenceHighlight(BaseModel):
    text: str
    ai_probability: float = Field(..., ge=0.0, le=1.0)
    label: Literal["AI", "Human"]


class PredictResponse(BaseModel):
    label: Literal["AI", "Human"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    ai_probability: float = Field(..., ge=0.0, le=1.0)
    human_probability: float = Field(..., ge=0.0, le=1.0)
    model_used: str
    chunks_analyzed: int = Field(..., ge=1)
    warnings: list[str] = Field(default_factory=list)
    explanations: list[FeatureContribution] = Field(default_factory=list)
    sentence_highlights: list[SentenceHighlight] = Field(default_factory=list)
    llm_metrics: dict[str, float] | None = None


class BatchPredictResponse(BaseModel):
    results: list[PredictResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    available_models: list[str]


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Simple sliding-window in-memory rate limiter per client IP."""

    def __init__(self, app: FastAPI, max_requests_per_minute: int = 60):
        super().__init__(app)
        self.max_requests = max_requests_per_minute
        self.hits: dict[str, deque[float]] = defaultdict(deque)

    async def dispatch(self, request: Request, call_next):
        if request.url.path in {"/", "/health", "/docs", "/openapi.json"}:
            return await call_next(request)

        client_ip = request.client.host if request.client else "unknown"
        now = time.monotonic()
        window = self.hits[client_ip]
        while window and now - window[0] > 60.0:
            window.popleft()

        if len(window) >= self.max_requests:
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Try again in a minute."},
            )
        window.append(now)
        return await call_next(request)


class ModelBundle:
    def __init__(self):
        self.settings: Settings = Settings.from_yaml()
        self.preprocessor: TextPreprocessor | None = None
        self.feature_engineer: FeatureEngineer | None = None
        self.baseline_model = None
        self.tree_explainer = None
        self.modern_detector: ModernDetector | None = None
        self.transformer_detector: TransformerAIDetector | None = None
        self.perplexity_analyzer: PerplexityAnalyzer | None = None

    def load(self, config_path: str | Path | None = None) -> None:
        self.settings = Settings.from_yaml(config_path)
        if (
            not self.settings.baseline_model_path.exists()
            or not self.settings.baseline_vectorizer_path.exists()
        ):
            raise FileNotFoundError(
                "Baseline model artifacts not found. Run training first: uv run python -m src.train_model"
            )

        self.preprocessor = TextPreprocessor()
        self.feature_engineer = FeatureEngineer.load(self.settings.baseline_vectorizer_path)
        self.baseline_model = joblib.load(self.settings.baseline_model_path)

        tree_est = _unwrap_tree_estimator(self.baseline_model)
        self.tree_explainer = shap.TreeExplainer(tree_est) if tree_est is not None else None

        if self.settings.modern_model_path.exists() and self.settings.modern_scaler_path.exists():
            self.modern_detector = ModernDetector.load(
                self.settings.modern_model_path,
                self.settings.modern_scaler_path,
            )

        self.transformer_detector = TransformerAIDetector(
            model_name=self.settings.transformer_detector_name
        )
        self.perplexity_analyzer = PerplexityAnalyzer(
            model_name=self.settings.perplexity_model_name
        )

    @property
    def is_ready(self) -> bool:
        return (
            self.preprocessor is not None
            and self.feature_engineer is not None
            and self.baseline_model is not None
        )

    @property
    def available_models(self) -> list[str]:
        models: list[str] = []
        if self.transformer_detector is not None:
            models.append("transformer")
        if self.is_ready:
            models.append("baseline")
        if self.modern_detector is not None:
            models.append("modern")
        return models


bundle = ModelBundle()


def _predict_single(
    text: str,
    model_choice: Literal["baseline", "modern", "transformer"] = "transformer",
    explain: bool = True,
) -> PredictResponse:
    if not bundle.is_ready:
        raise HTTPException(
            status_code=503,
            detail="Model artifacts are not loaded. Train the model before calling /predict.",
        )

    if model_choice == "modern" and bundle.modern_detector is None:
        raise HTTPException(
            status_code=400,
            detail="Modern embedding model is not loaded. Use 'transformer' or 'baseline'.",
        )
    if model_choice == "transformer" and bundle.transformer_detector is None:
        raise HTTPException(
            status_code=400,
            detail="Transformer detector is not loaded.",
        )

    chunks = chunk_text(
        text,
        max_words=bundle.settings.chunk_max_words,
        overlap_words=bundle.settings.chunk_overlap_words,
    )
    warnings = detect_text_warnings(text, short_text_min_words=bundle.settings.short_text_min_words)
    if len(chunks) > 1:
        warnings.append(
            f"Long document split into {len(chunks)} overlapping chunks for aggregated scoring."
        )

    assert bundle.preprocessor is not None
    assert bundle.feature_engineer is not None

    if model_choice == "transformer" and bundle.transformer_detector is not None:
        chunk_probs = bundle.transformer_detector.predict_proba(chunks)
        model_used = "desklib_deberta_v3_large"
    elif model_choice == "modern" and bundle.modern_detector is not None:
        chunk_probs = bundle.modern_detector.predict_proba(chunks)
        model_used = "modern_embedding_stylometric"
    else:
        cleaned_chunks = [bundle.preprocessor.preprocess(c) for c in chunks]
        chunk_features = bundle.feature_engineer.transform(cleaned_chunks, raw_texts=chunks)
        chunk_probs = bundle.baseline_model.predict_proba(chunk_features)
        model_used = "baseline_tfidf_lgbm"

    mean_probs = np.mean(chunk_probs, axis=0)
    human_prob = float(mean_probs[0])
    ai_prob = float(mean_probs[1])
    label: Literal["AI", "Human"] = "AI" if ai_prob >= human_prob else "Human"
    confidence = ai_prob if label == "AI" else human_prob

    explanations: list[FeatureContribution] = []
    sentence_highlights: list[SentenceHighlight] = []
    llm_metrics: dict[str, float] | None = None

    if explain:
        # SHAP feature contributions from baseline LightGBM + stylometrics
        cleaned_full = bundle.preprocessor.preprocess(chunks[0])
        full_vec = bundle.feature_engineer.transform([cleaned_full], raw_texts=[chunks[0]])
        raw_shap = explain_with_shap(
            bundle.baseline_model,
            full_vec,
            bundle.feature_engineer.get_feature_names(),
            top_k=8,
            explainer=bundle.tree_explainer,
        )
        explanations = [FeatureContribution(**item) for item in raw_shap]

        if bundle.perplexity_analyzer is not None:
            try:
                llm_metrics = bundle.perplexity_analyzer.analyze(chunks[0])
            except Exception:
                llm_metrics = None

        # Use fast baseline/modern scorer for per-sentence highlights to keep latency low on CPU.
        sentences = split_sentences(text)[:20]
        if sentences:
            if model_choice == "modern" and bundle.modern_detector is not None:
                sent_probs = bundle.modern_detector.predict_proba(sentences)[:, 1]
            else:
                cleaned_sents = [bundle.preprocessor.preprocess(s) for s in sentences]
                sent_vecs = bundle.feature_engineer.transform(cleaned_sents, raw_texts=sentences)
                sent_probs = bundle.baseline_model.predict_proba(sent_vecs)[:, 1]
            for sent, prob in zip(sentences, sent_probs):
                p = float(prob)
                sentence_highlights.append(
                    SentenceHighlight(
                        text=sent,
                        ai_probability=round(p, 4),
                        label="AI" if p >= 0.5 else "Human",
                    )
                )

    return PredictResponse(
        label=label,
        confidence=round(confidence, 6),
        ai_probability=round(ai_prob, 6),
        human_probability=round(human_prob, 6),
        model_used=model_used,
        chunks_analyzed=len(chunks),
        warnings=warnings,
        explanations=explanations,
        sentence_highlights=sentence_highlights,
        llm_metrics=llm_metrics,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not bundle.is_ready:
        try:
            bundle.load()
        except FileNotFoundError:
            pass
    yield


app = FastAPI(
    title="AI vs Human Content Detector API",
    description=(
        "Production API for AI-generated content detection using calibrated TF-IDF + LightGBM "
        "and Sentence-Transformer embeddings + stylometric features with SHAP explainability."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

settings_for_middleware = Settings.from_yaml()
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings_for_middleware.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(
    RateLimitMiddleware,
    max_requests_per_minute=settings_for_middleware.rate_limit_per_minute,
)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    if STATIC_UI_PATH.exists():
        return HTMLResponse(content=STATIC_UI_PATH.read_text(encoding="utf-8"))
    return HTMLResponse(content="<h1>AI Content Detector API</h1><p>Visit /docs for API.</p>")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if bundle.is_ready else "degraded",
        model_loaded=bundle.is_ready,
        available_models=bundle.available_models,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    return _predict_single(request.text, model_choice=request.model, explain=request.explain)


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(request: BatchPredictRequest) -> BatchPredictResponse:
    results = [
        _predict_single(text, model_choice=request.model, explain=request.explain)
        for text in request.texts
    ]
    return BatchPredictResponse(results=results)


@app.post("/predict/file", response_model=PredictResponse)
async def predict_file(
    file: UploadFile = File(...),
    model: Literal["baseline", "modern", "transformer"] = Form("transformer"),
    explain: bool = Form(True),
) -> PredictResponse:
    filename = (file.filename or "").lower()
    raw_bytes = await file.read()

    if filename.endswith(".pdf"):
        try:
            reader = PdfReader(io.BytesIO(raw_bytes))
            extracted = "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse PDF: {exc}") from exc
    elif filename.endswith(".txt") or file.content_type == "text/plain":
        extracted = raw_bytes.decode("utf-8", errors="replace")
    else:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Please upload a .txt or .pdf file.",
        )

    if not extracted.strip():
        raise HTTPException(status_code=422, detail="Uploaded file contains no readable text.")

    return _predict_single(extracted, model_choice=model, explain=explain)
