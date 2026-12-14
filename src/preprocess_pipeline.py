import os

import pandas as pd

from src.data_preprocessing import TextPreprocessor
from src.settings import Settings


def run_preprocessing(config_path: str = "configs/config.yaml") -> pd.DataFrame:
    settings = Settings.from_yaml(config_path)

    df = pd.read_csv(settings.processed_path)
    df["text"] = df["text"].fillna("")

    preprocessor = TextPreprocessor()
    print("Starting Text Preprocessing...")
    df["clean_text"] = df["text"].apply(preprocessor.preprocess)
    print("Preprocessing Completed")

    os.makedirs(settings.cleaned_path.parent, exist_ok=True)
    df.to_csv(settings.cleaned_path, index=False)
    print(f"Cleaned dataset saved to {settings.cleaned_path}")
    return df


if __name__ == "__main__":
    df = run_preprocessing()
    print(df.head())
