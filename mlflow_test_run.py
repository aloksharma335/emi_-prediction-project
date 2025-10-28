import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("emi_predict_test")

with mlflow.start_run(run_name="smoke_test"):
    mlflow.log_param("test_param", 1)
    mlflow.log_metric("test_metric", 0.123)
    mlflow.log_text("Smoke test for MLflow", "notes.txt")

print("Logged smoke test run. Check MLflow UI.")