from src.data_ingestion import DataIngestion
from src.settings import Settings

if __name__ == "__main__":
    settings = Settings.from_yaml()
    ingestion = DataIngestion(data_path=str(settings.dataset_path))
    df = ingestion.run_pipeline()
    print(df.head())
