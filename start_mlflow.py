from mlflow_config import MLflowTracker
import subprocess
import sys

def main():
    # Initialize MLflow
    tracker = MLflowTracker()
    experiment_id = tracker.setup()
    print(f"MLflow experiment ID: {experiment_id}")
    
    # Start MLflow UI
    cmd = [
        sys.executable, "-m", "mlflow", "ui",
        "--backend-store-uri", "sqlite:///mlflow.db",
        "--host", "127.0.0.1",
        "--port", "5000"
    ]
    
    subprocess.run(cmd)

if __name__ == "__main__":
    main()