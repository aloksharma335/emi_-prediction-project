@echo off
call .venv\Scripts\activate
echo Starting MLflow server...
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000 --workers 1