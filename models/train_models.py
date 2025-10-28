import os
import tempfile
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score, 
    mean_squared_error,
    mean_absolute_error,  # Added this import
    r2_score,  # Added this import
    roc_auc_score
)
import xgboost as xgb
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "financial_data_cleaned.csv"
MLFLOW_DB = BASE_DIR / "mlflow.db"
MLFLOW_URI = f"sqlite:///{MLFLOW_DB}"
EXPERIMENT_NAME = "emi_predict"
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Ensure mlflow tracking configured
mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

def load_data(path=DATA_PATH):
    """Load CSV with proper dtype handling"""
    df = pd.read_csv(path, low_memory=False)
    print(f"Loaded {len(df)} rows")
    return df

def prepare_features(df):
    """Prepare features with robust type conversion"""
    # Define expected column types
    categorical = ['gender', 'marital_status', 'education', 'employment_type', 
                  'company_type', 'house_type']
    numeric = ['age', 'monthly_salary', 'years_of_employment', 'monthly_rent',
              'family_size', 'dependents', 'school_fees', 'college_fees',
              'travel_expenses', 'groceries_utilities', 'other_monthly_expenses',
              'current_emi_amount', 'credit_score', 'bank_balance',
              'emergency_fund', 'requested_amount', 'requested_tenure']
    
    # Filter to available columns
    categorical = [c for c in categorical if c in df.columns]
    numeric = [c for c in numeric if c in df.columns]
    features = numeric + categorical
    X = df[features].copy()
    
    # Convert and clean numeric columns
    for col in numeric:
        # Convert to numeric, force non-numeric to NaN
        X[col] = pd.to_numeric(X[col], errors='coerce')
        # Fill NaN with median of valid values
        median_val = X[col].dropna().median()
        X[col] = X[col].fillna(median_val)
    
    # Encode categorical columns
    encoders = {}
    for col in categorical:
        le = LabelEncoder()
        # Convert to string, handle NaN
        X[col] = X[col].astype(str).replace('nan', 'Unknown')
        X[col] = le.fit_transform(X[col])
        encoders[col] = le
    
    print(f"Prepared {len(features)} features: {', '.join(features)}")
    return X, encoders

def train_classification(X, y):
    # label encode target if needed
    le_y = LabelEncoder()
    y_enc = le_y.fit_transform(y.astype(str))
    X_train, X_test, y_train, y_test = train_test_split(X, y_enc, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_enc if len(np.unique(y_enc))>1 else None)
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = {
        "logistic": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
        "xgboost": xgb.XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=RANDOM_STATE)
    }

    results = {}
    for name, model in models.items():
        with mlflow.start_run(run_name=f"class_{name}"):
            model.fit(X_train_s, y_train)
            y_pred = model.predict(X_test_s)
            metrics = {}
            metrics['accuracy'] = accuracy_score(y_test, y_pred)
            metrics['precision'] = precision_score(y_test, y_pred, average='macro', zero_division=0)
            metrics['recall'] = recall_score(y_test, y_pred, average='macro', zero_division=0)
            metrics['f1'] = f1_score(y_test, y_pred, average='macro', zero_division=0)
            try:
                if hasattr(model, "predict_proba"):
                    prob = model.predict_proba(X_test_s)
                    # multiclass AUC
                    metrics['roc_auc'] = roc_auc_score(y_test, prob, multi_class='ovo', average='macro')
                else:
                    metrics['roc_auc'] = None
            except Exception:
                metrics['roc_auc'] = None

            # Log metrics & params
            for k, v in metrics.items():
                if v is not None:
                    mlflow.log_metric(k, float(v))
            mlflow.log_param("model", name)

            # Save model and artifacts
            mlflow.sklearn.log_model(model, artifact_path="model")
            with tempfile.TemporaryDirectory() as td:
                scaler_path = os.path.join(td, "scaler.joblib")
                le_path = os.path.join(td, "y_label_encoder.joblib")
                encs_path = os.path.join(td, "feature_encoders.joblib")
                joblib.dump(scaler, scaler_path)
                joblib.dump(le_y, le_path)
                # feature encoders not available here; handled outside if needed
                mlflow.log_artifact(scaler_path, artifact_path="artifacts")
                mlflow.log_artifact(le_path, artifact_path="artifacts")

            results[name] = {"model": model, "metrics": metrics, "run_id": mlflow.active_run().info.run_id}
    return results

def train_regression(X, y):
    """Train regression models with error handling and input validation"""
    # Ensure numeric target
    y = pd.to_numeric(y, errors='coerce')
    
    # Handle missing/invalid values
    y = y.fillna(y.median())
    
    # Remove any infinite values
    mask = ~np.isinf(y)
    X = X[mask]
    y = y[mask]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = {
        "linear": LinearRegression(),
        "random_forest": RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE),
        "xgboost": xgb.XGBRegressor(random_state=RANDOM_STATE)
    }

    results = {}
    for name, model in models.items():
        try:
            with mlflow.start_run(run_name=f"reg_{name}"):
                # Fit model
                model.fit(X_train_s, y_train)
                
                # Make predictions
                y_pred = model.predict(X_test_s)
                
                # Calculate metrics safely
                metrics = {}
                metrics['rmse'] = float(np.sqrt(mean_squared_error(y_test, y_pred)))
                metrics['mae'] = float(mean_absolute_error(y_test, y_pred))
                metrics['r2'] = float(r2_score(y_test, y_pred))
                
                # Calculate MAPE with zero handling
                with np.errstate(divide='ignore', invalid='ignore'):
                    mape = np.abs((y_test - y_pred) / y_test)
                    mape = np.where(np.isfinite(mape), mape, 0)
                    metrics['mape'] = float(np.mean(mape) * 100)
                
                # Log to MLflow
                for metric_name, value in metrics.items():
                    mlflow.log_metric(metric_name, value)
                mlflow.log_param("model", name)
                
                # Save model and scaler
                mlflow.sklearn.log_model(model, artifact_path="model")
                with tempfile.TemporaryDirectory() as td:
                    scaler_path = os.path.join(td, "scaler.joblib")
                    joblib.dump(scaler, scaler_path)
                    mlflow.log_artifact(scaler_path, artifact_path="artifacts")
                
                results[name] = {
                    "model": model,
                    "metrics": metrics,
                    "run_id": mlflow.active_run().info.run_id
                }
                
        except Exception as e:
            logger.error(f"Error training {name} model: {str(e)}")
            results[name] = {
                "model": None,
                "metrics": {"error": str(e)},
                "run_id": None
            }
    
    return results

def load_and_validate_data():
    """Load CSV and validate required columns exist"""
    logger.info(f"Loading data from {DATA_PATH}")
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Data file not found: {DATA_PATH}")
    
    df = pd.read_csv(DATA_PATH, low_memory=False)
    required_cols = ['emi_eligibility', 'max_monthly_emi']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    logger.info(f"Loaded {len(df)} rows")
    return df

def main():
    try:
        # Initialize MLflow
        mlflow.set_tracking_uri(MLFLOW_URI)
        mlflow.set_experiment(EXPERIMENT_NAME)
        
        # Load and prepare data
        df = load_and_validate_data()
        X, feature_encoders = prepare_features(df)
        df = df.sample(50000, random_state=RANDOM_STATE)  # Sample for quicker training during testing
        
        # Train models
        logger.info("Starting model training...")
        clf_results = train_classification(X, df['emi_eligibility'])
        reg_results = train_regression(X, df['max_monthly_emi'])
        
        # Save summary
        summary = {
            "classification": {k: v["metrics"] for k, v in clf_results.items()},
            "regression": {k: v["metrics"] for k, v in reg_results.items()}
        }
        summary_df = pd.DataFrame(summary).round(4)
        summary_path = BASE_DIR / "models" / "training_summary.csv"
        summary_df.to_csv(summary_path)
        
        logger.info(f"Training complete. Results saved to {summary_path}")
        logger.info("Check MLflow UI (http://127.0.0.1:5000) for detailed metrics")
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}", exc_info=True)
        raise

if __name__ == "__main__":
    main()