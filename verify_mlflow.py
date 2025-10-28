import mlflow
import requests
import time
from pathlib import Path

def check_mlflow_connection():
    mlflow_url = "http://127.0.0.1:5000"
    max_retries = 5
    
    print("Checking MLflow connection...")
    
    for i in range(max_retries):
        try:
            response = requests.get(mlflow_url)
            if response.status_code == 200:
                print("✅ MLflow server is running!")
                return True
        except requests.exceptions.ConnectionError:
            print(f"Attempt {i+1}/{max_retries}: Server not ready, waiting...")
            time.sleep(2)
    
    print("❌ Could not connect to MLflow server")
    return False

if __name__ == "__main__":
    # Ensure MLflow database exists
    Path("mlflow.db").touch()
    check_mlflow_connection()