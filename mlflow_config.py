import os
from pathlib import Path

try:
    import mlflow
    from mlflow.tracking import MlflowClient
except Exception as e:
    raise ImportError("mlflow is required. Install it in the active venv: python -m pip install mlflow") from e

class MLflowTracker:
    def __init__(self, base_dir: str | Path = None, experiment_name: str = "emi_predict"):
        self.base_dir = Path(base_dir) if base_dir else Path(__file__).parent
        self.db_path = self.base_dir / "mlflow.db"
        self.tracking_uri = f"sqlite:///{self.db_path}"
        self.experiment_name = experiment_name

    def setup(self) -> str:
        os.makedirs(self.base_dir / "mlruns", exist_ok=True)
        mlflow.set_tracking_uri(self.tracking_uri)
        client = MlflowClient()
        experiment = client.get_experiment_by_name(self.experiment_name)
        if experiment is None:
            experiment_id = client.create_experiment(self.experiment_name)
        else:
            experiment_id = experiment.experiment_id
        mlflow.set_experiment(self.experiment_name)
        return experiment_id

# Backwards-compatible alias expected by other files
class MLflowConfig(MLflowTracker):
    pass

__all__ = ["MLflowTracker", "MLflowConfig"]