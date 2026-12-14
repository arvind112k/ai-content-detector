import re
from typing import Any

import numpy as np
import shap

SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    """Split text into non-empty sentences while preserving punctuation."""
    stripped = text.strip()
    if not stripped:
        return []
    parts = [p.strip() for p in SENTENCE_PATTERN.split(stripped) if p.strip()]
    return parts if parts else [stripped]


def chunk_text(text: str, max_words: int = 250, overlap_words: int = 50) -> list[str]:
    """Split long documents into overlapping word chunks for stable scoring."""
    words = text.split()
    if len(words) <= max_words:
        return [text]
    step = max(1, max_words - overlap_words)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        end = start + max_words
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
    return chunks


def detect_text_warnings(text: str, short_text_min_words: int = 15) -> list[str]:
    """Detect edge-case conditions like short inputs or predominantly non-English text."""
    warnings: list[str] = []
    words = text.split()
    if len(words) < short_text_min_words:
        warnings.append(
            f"Short input ({len(words)} words): predictions on fewer than {short_text_min_words} words may be less reliable."
        )

    alpha_chars = [c for c in text if c.isalpha()]
    if alpha_chars:
        ascii_alpha = sum(1 for c in alpha_chars if c.isascii())
        if (ascii_alpha / len(alpha_chars)) < 0.7:
            warnings.append(
                "Predominantly non-ASCII/non-English characters detected; model accuracy may vary."
            )
    return warnings


def _unwrap_tree_estimator(model: Any) -> Any | None:
    """Extract underlying LGBMClassifier from CalibratedClassifierCV if wrapped."""
    if hasattr(model, "booster_"):
        return model
    if hasattr(model, "calibrated_classifiers_") and model.calibrated_classifiers_:
        inner = model.calibrated_classifiers_[0]
        est = getattr(inner, "estimator", None)
        if est is not None and hasattr(est, "booster_"):
            return est
    return None


def explain_with_shap(
    model: Any,
    feature_vector: Any,
    feature_names: list[str],
    top_k: int = 8,
    explainer: Any | None = None,
) -> list[dict[str, Any]]:
    """Return top positive (AI) and negative (Human) SHAP feature contributions."""
    tree_model = _unwrap_tree_estimator(model)
    if tree_model is None:
        return []

    tree_explainer = explainer if explainer is not None else shap.TreeExplainer(tree_model)
    dense = (
        feature_vector.toarray()
        if hasattr(feature_vector, "toarray")
        else np.asarray(feature_vector)
    )
    shap_values = tree_explainer.shap_values(dense)

    if isinstance(shap_values, list):
        # Binary LightGBM may return [class_0_vals, class_1_vals]
        vals = np.asarray(shap_values[1] if len(shap_values) > 1 else shap_values[0])[0]
    else:
        arr = np.asarray(shap_values)
        vals = arr[0, :, 1] if arr.ndim == 3 else arr[0]

    nonzero_or_stat = [
        i
        for i in range(len(vals))
        if abs(float(vals[i])) > 1e-6 and (dense[0, i] != 0 or feature_names[i].startswith("stat:"))
    ]
    if not nonzero_or_stat:
        nonzero_or_stat = list(np.argsort(np.abs(vals))[::-1][:top_k])

    ranked = sorted(nonzero_or_stat, key=lambda idx: abs(float(vals[idx])), reverse=True)[:top_k]
    contributions: list[dict[str, Any]] = []
    for idx in ranked:
        sv = float(vals[idx])
        contributions.append(
            {
                "feature": feature_names[idx],
                "shap_value": round(sv, 6),
                "direction": "AI" if sv >= 0 else "Human",
            }
        )
    return contributions
