import mlflow
import os

# Set up MLflow
if not os.path.exists("mlruns"):
    os.makedirs("mlruns")

# Configure SQLite backend
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# Create experiment
try:
    mlflow.create_experiment("emi_predict")
except:
    print("Experiment already exists")

print("MLflow setup complete!")