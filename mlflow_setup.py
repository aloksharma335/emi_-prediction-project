import mlflow
from pathlib import Path

class MLflowSetup:
    def __init__(self):
        self.tracking_uri = "sqlite:///mlflow.db"
        self.experiment_name = "emi_predict"
        
    def initialize(self):
        mlflow.set_tracking_uri(self.tracking_uri)
        try:
            mlflow.create_experiment(self.experiment_name)
        except:
            pass
        mlflow.set_experiment(self.experiment_name)