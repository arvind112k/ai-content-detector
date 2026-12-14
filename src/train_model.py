import argparse
import os

import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split

from src.embeddings import ModernDetector
from src.feature_engineering import FeatureEngineer
from src.settings import Settings


def train(config_path: str = "configs/config.yaml", include_modern: bool = True):
    settings = Settings.from_yaml(config_path)

    if not settings.cleaned_path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at '{settings.cleaned_path}'. "
            "Run 'python -m src.run_ingestion' and 'python -m src.preprocess_pipeline' first."
        )

    df = pd.read_csv(settings.cleaned_path)
    df["clean_text"] = df["clean_text"].fillna("")
    df["text"] = df["text"].fillna("") if "text" in df.columns else df["clean_text"]
    y = df["label"].astype(int).to_numpy()

    X_train_df, X_test_df, y_train, y_test = train_test_split(
        df[["clean_text", "text"]],
        y,
        test_size=settings.test_size,
        random_state=settings.random_state,
        stratify=y,
    )

    # 1. Baseline: TF-IDF + Stylometric Features + Calibrated LightGBM
    feature_engineer = FeatureEngineer.from_settings(settings)
    X_train_vec = feature_engineer.fit_transform(
        X_train_df["clean_text"], raw_texts=X_train_df["text"]
    )
    X_test_vec = feature_engineer.transform(X_test_df["clean_text"], raw_texts=X_test_df["text"])

    base_lgbm = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        random_state=settings.random_state,
        n_jobs=-1,
        verbose=-1,
    )
    calibrated_lgbm = CalibratedClassifierCV(estimator=base_lgbm, method="sigmoid", cv=3)
    calibrated_lgbm.fit(X_train_vec, y_train)

    os.makedirs(settings.models_dir, exist_ok=True)
    joblib.dump(calibrated_lgbm, settings.baseline_model_path)
    feature_engineer.save(settings.baseline_vectorizer_path)

    train_acc = calibrated_lgbm.score(X_train_vec, y_train)
    test_acc = calibrated_lgbm.score(X_test_vec, y_test)
    print(f"[Baseline TF-IDF + LightGBM] Train acc: {train_acc:.4f}, Test acc: {test_acc:.4f}")
    print(f"Saved baseline model to: {settings.baseline_model_path}")
    print(f"Saved vectorizer to: {settings.baseline_vectorizer_path}")

    modern_detector = None
    if include_modern:
        print(f"[Modern] Encoding texts with {settings.embedding_model_name}...")
        modern_detector = ModernDetector(
            embedding_model_name=settings.embedding_model_name,
            random_state=settings.random_state,
        )
        modern_detector.fit(X_train_df["text"].tolist(), y_train)
        modern_detector.save(settings.modern_model_path, settings.modern_scaler_path)
        modern_test_acc = float(
            (modern_detector.predict(X_test_df["text"].tolist()) == y_test).mean()
        )
        print(f"[Modern Embedding + Stylometric] Test acc: {modern_test_acc:.4f}")
        print(f"Saved modern model to: {settings.modern_model_path}")

    return calibrated_lgbm, feature_engineer, modern_detector


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train AI content detection models.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config YAML.")
    parser.add_argument(
        "--skip-modern",
        action="store_true",
        help="Train only the fast TF-IDF + LightGBM baseline.",
    )
    args = parser.parse_args()
    train(config_path=args.config, include_modern=not args.skip_modern)
