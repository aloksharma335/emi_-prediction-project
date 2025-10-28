from pathlib import Path

# Project structure
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
MLFLOW_DB = BASE_DIR / "mlflow.db"

# MLflow settings
MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB}"
EXPERIMENT_NAME = "emi_predict"

# Model parameters
RANDOM_STATE = 42
TEST_SIZE = 0.2