import json
import os
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.embeddings import ModernDetector
from src.feature_engineering import FeatureEngineer
from src.settings import Settings


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "confusion_matrix": cm.tolist(),
        "test_samples": int(len(y_true)),
    }


def evaluate(config_path: str = "configs/config.yaml") -> dict[str, Any]:
    settings = Settings.from_yaml(config_path)

    df = pd.read_csv(settings.cleaned_path)
    df["clean_text"] = df["clean_text"].fillna("")
    df["text"] = df["text"].fillna("") if "text" in df.columns else df["clean_text"]
    y = df["label"].astype(int).to_numpy()

    _, X_test_df, _, y_test = train_test_split(
        df[["clean_text", "text"]],
        y,
        test_size=settings.test_size,
        random_state=settings.random_state,
        stratify=y,
    )

    feature_engineer = FeatureEngineer.load(settings.baseline_vectorizer_path)
    baseline_model = joblib.load(settings.baseline_model_path)

    X_test_vec = feature_engineer.transform(X_test_df["clean_text"], raw_texts=X_test_df["text"])
    y_pred_base = baseline_model.predict(X_test_vec)
    y_prob_base = baseline_model.predict_proba(X_test_vec)[:, 1]
    baseline_metrics = _compute_metrics(y_test, y_pred_base, y_prob_base)

    benchmark: dict[str, Any] = {
        "baseline_tfidf_lgbm": baseline_metrics,
    }

    if settings.modern_model_path.exists() and settings.modern_scaler_path.exists():
        modern_detector = ModernDetector.load(
            settings.modern_model_path,
            settings.modern_scaler_path,
        )
        raw_test_list = X_test_df["text"].tolist()
        y_pred_mod = modern_detector.predict(raw_test_list)
        y_prob_mod = modern_detector.predict_proba(raw_test_list)[:, 1]
        benchmark["modern_embedding_stylometric"] = _compute_metrics(y_test, y_pred_mod, y_prob_mod)

    os.makedirs(settings.reports_dir, exist_ok=True)
    with open(settings.metrics_path, "w", encoding="utf-8") as f:
        json.dump(baseline_metrics, f, indent=2)
    with open(settings.benchmark_path, "w", encoding="utf-8") as f:
        json.dump(benchmark, f, indent=2)

    print("=== Model Benchmark Results ===")
    for model_name, m in benchmark.items():
        print(
            f"{model_name:30s} | Acc: {m['accuracy']:.4f} | F1: {m['f1_score']:.4f} "
            f"| ROC-AUC: {m['roc_auc']:.4f} | PR-AUC: {m['pr_auc']:.4f}"
        )

    print("\nBaseline Classification Report:")
    print(classification_report(y_test, y_pred_base, target_names=["Human", "AI"], digits=4))
    print(f"Saved metrics to: {settings.metrics_path} and {settings.benchmark_path}")

    return benchmark


if __name__ == "__main__":
    evaluate()
