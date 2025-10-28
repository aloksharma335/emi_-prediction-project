"""
Enhanced Model Training with Multiple Algorithms and MLflow Integration
Trains minimum 3 models each for classification and regression with comprehensive evaluation
"""

import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import joblib
import os
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    # Classification metrics
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix,
    # Regression metrics
    mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error
)

# Classification models
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
import xgboost as xgb

# Regression models
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuration
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "financial_data_cleaned.csv"
MODELS_DIR = BASE_DIR / "models"
MLFLOW_DB = BASE_DIR / "mlflow.db"
MLFLOW_URI = f"sqlite:///{MLFLOW_DB}"
EXPERIMENT_NAME = "emi_predict_comprehensive"
RANDOM_STATE = 42
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.1

# Ensure directories exist
MODELS_DIR.mkdir(exist_ok=True)

# Setup MLflow
mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment(EXPERIMENT_NAME)


class EMIModelTrainer:
    """Comprehensive model training for EMI prediction"""
    
    def __init__(self, data_path=DATA_PATH):
        self.data_path = data_path
        self.df = None
        self.X = None
        self.y_class = None
        self.y_reg = None
        self.feature_names = []
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        
    def load_and_prepare_data(self):
        """Load and prepare data for modeling"""
        logger.info(f"Loading data from {self.data_path}")
        self.df = pd.read_csv(self.data_path, low_memory=False)
        
        # Select features
        exclude_cols = ['emi_eligibility', 'max_monthly_emi', 'gender', 'marital_status',
                       'education', 'employment_type', 'company_type', 'house_type',
                       'emi_scenario', 'existing_loans']
        
        feature_cols = [col for col in self.df.columns if col not in exclude_cols]
        
        # Handle any remaining non-numeric columns
        self.X = self.df[feature_cols].copy()
        for col in self.X.columns:
            self.X[col] = pd.to_numeric(self.X[col], errors='coerce')
        
        # Fill any NaN values
        self.X = self.X.fillna(self.X.median())
        
        # Remove infinite values
        self.X = self.X.replace([np.inf, -np.inf], np.nan)
        self.X = self.X.fillna(self.X.median())
        
        self.feature_names = self.X.columns.tolist()
        
        # Prepare targets
        self.y_class = self.df['emi_eligibility'].astype(str)
        self.y_reg = pd.to_numeric(self.df['max_monthly_emi'], errors='coerce')
        self.y_reg = self.y_reg.fillna(self.y_reg.median())
        
        logger.info(f"Prepared {len(self.feature_names)} features for {len(self.X)} samples")
        logger.info(f"Classification target classes: {self.y_class.unique()}")
        logger.info(f"Regression target range: {self.y_reg.min():.2f} - {self.y_reg.max():.2f}")
        
        return self.X, self.y_class, self.y_reg
    
    def train_classification_models(self, sample_size=None):
        """Train multiple classification models"""
        logger.info("="*80)
        logger.info("TRAINING CLASSIFICATION MODELS")
        logger.info("="*80)
        
        # Sample data if specified (for faster training)
        if sample_size and sample_size < len(self.X):
            X_sample = self.X.sample(n=sample_size, random_state=RANDOM_STATE)
            y_sample = self.y_class.loc[X_sample.index]
        else:
            X_sample = self.X
            y_sample = self.y_class
        
        # Encode target
        y_encoded = self.label_encoder.fit_transform(y_sample)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_sample, y_encoded, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_encoded
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Define models (minimum 3 required, providing 5 for comprehensive analysis)
        models = {
            "Logistic_Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            "Random_Forest": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
            "XGBoost": xgb.XGBClassifier(n_estimators=100, random_state=RANDOM_STATE, eval_metric='mlogloss'),
            "Gradient_Boosting": GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_STATE),
            "Decision_Tree": DecisionTreeClassifier(max_depth=10, random_state=RANDOM_STATE)
        }
        
        results = {}
        best_accuracy = 0
        best_model_name = None
        
        for name, model in models.items():
            logger.info(f"\nTraining {name}...")
            
            with mlflow.start_run(run_name=f"classification_{name}"):
                # Train model
                model.fit(X_train_scaled, y_train)
                
                # Predictions
                y_pred = model.predict(X_test_scaled)
                y_pred_proba = model.predict_proba(X_test_scaled) if hasattr(model, 'predict_proba') else None
                
                # Calculate metrics
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
                recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
                f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
                
                # ROC AUC (multiclass)
                try:
                    roc_auc = roc_auc_score(y_test, y_pred_proba, multi_class='ovr', average='weighted')
                except:
                    roc_auc = 0.0
                
                # Cross-validation score
                try:
                    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=3, n_jobs=-1)
                    cv_mean = cv_scores.mean()
                except:
                    cv_mean = 0.0
                
                # Log metrics to MLflow
                mlflow.log_param("model_type", name)
                mlflow.log_param("n_features", len(self.feature_names))
                mlflow.log_param("n_samples", len(X_train))
                mlflow.log_metric("accuracy", accuracy)
                mlflow.log_metric("precision", precision)
                mlflow.log_metric("recall", recall)
                mlflow.log_metric("f1_score", f1)
                mlflow.log_metric("roc_auc", roc_auc)
                mlflow.log_metric("cv_score", cv_mean)
                
                # Log model
                mlflow.sklearn.log_model(model, artifact_path="model")
                
                # Save artifacts
                artifacts_dir = MODELS_DIR / "artifacts" / f"classification_{name}"
                artifacts_dir.mkdir(parents=True, exist_ok=True)
                
                joblib.dump(model, artifacts_dir / "model.joblib")
                joblib.dump(self.scaler, artifacts_dir / "scaler.joblib")
                joblib.dump(self.label_encoder, artifacts_dir / "label_encoder.joblib")
                
                # Store results
                results[name] = {
                    'model': model,
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1,
                    'roc_auc': roc_auc,
                    'cv_score': cv_mean,
                    'run_id': mlflow.active_run().info.run_id
                }
                
                # Track best model
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_model_name = name
                
                logger.info(f"{name} - Accuracy: {accuracy:.4f}, F1: {f1:.4f}, ROC-AUC: {roc_auc:.4f}")
        
        logger.info(f"\n{'='*80}")
        logger.info(f"BEST CLASSIFICATION MODEL: {best_model_name} (Accuracy: {best_accuracy:.4f})")
        logger.info(f"{'='*80}\n")
        
        # Save best model info
        with open(MODELS_DIR / "best_classification_model.txt", 'w') as f:
            f.write(f"Best Model: {best_model_name}\n")
            f.write(f"Accuracy: {best_accuracy:.4f}\n")
            f.write(f"Model Path: {MODELS_DIR / 'artifacts' / f'classification_{best_model_name}' / 'model.joblib'}\n")
        
        return results, best_model_name
    
    def train_regression_models(self, sample_size=None):
        """Train multiple regression models"""
        logger.info("="*80)
        logger.info("TRAINING REGRESSION MODELS")
        logger.info("="*80)
        
        # Sample data if specified
        if sample_size and sample_size < len(self.X):
            X_sample = self.X.sample(n=sample_size, random_state=RANDOM_STATE)
            y_sample = self.y_reg.loc[X_sample.index]
        else:
            X_sample = self.X
            y_sample = self.y_reg
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_sample, y_sample, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Define models (minimum 3 required, providing 5 for comprehensive analysis)
        models = {
            "Linear_Regression": LinearRegression(),
            "Random_Forest": RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
            "XGBoost": xgb.XGBRegressor(n_estimators=100, random_state=RANDOM_STATE),
            "Gradient_Boosting": GradientBoostingRegressor(n_estimators=100, random_state=RANDOM_STATE),
            "Ridge_Regression": Ridge(alpha=1.0, random_state=RANDOM_STATE)
        }
        
        results = {}
        best_r2 = -np.inf
        best_model_name = None
        
        for name, model in models.items():
            logger.info(f"\nTraining {name}...")
            
            with mlflow.start_run(run_name=f"regression_{name}"):
                # Train model
                model.fit(X_train_scaled, y_train)
                
                # Predictions
                y_pred = model.predict(X_test_scaled)
                
                # Calculate metrics
                rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                mae = mean_absolute_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                
                # MAPE with handling for zero values
                try:
                    mape = mean_absolute_percentage_error(y_test, y_pred) * 100
                except:
                    mask = y_test != 0
                    if mask.sum() > 0:
                        mape = np.mean(np.abs((y_test[mask] - y_pred[mask]) / y_test[mask])) * 100
                    else:
                        mape = 0.0
                
                # Cross-validation score
                try:
                    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=3, 
                                               scoring='r2', n_jobs=-1)
                    cv_mean = cv_scores.mean()
                except:
                    cv_mean = 0.0
                
                # Log metrics to MLflow
                mlflow.log_param("model_type", name)
                mlflow.log_param("n_features", len(self.feature_names))
                mlflow.log_param("n_samples", len(X_train))
                mlflow.log_metric("rmse", rmse)
                mlflow.log_metric("mae", mae)
                mlflow.log_metric("r2_score", r2)
                mlflow.log_metric("mape", mape)
                mlflow.log_metric("cv_score", cv_mean)
                
                # Log model
                mlflow.sklearn.log_model(model, artifact_path="model")
                
                # Save artifacts
                artifacts_dir = MODELS_DIR / "artifacts" / f"regression_{name}"
                artifacts_dir.mkdir(parents=True, exist_ok=True)
                
                joblib.dump(model, artifacts_dir / "model.joblib")
                joblib.dump(scaler, artifacts_dir / "scaler.joblib")
                
                # Store results
                results[name] = {
                    'model': model,
                    'rmse': rmse,
                    'mae': mae,
                    'r2_score': r2,
                    'mape': mape,
                    'cv_score': cv_mean,
                    'run_id': mlflow.active_run().info.run_id
                }
                
                # Track best model
                if r2 > best_r2:
                    best_r2 = r2
                    best_model_name = name
                
                logger.info(f"{name} - RMSE: {rmse:.2f}, MAE: {mae:.2f}, R²: {r2:.4f}, MAPE: {mape:.2f}%")
        
        logger.info(f"\n{'='*80}")
        logger.info(f"BEST REGRESSION MODEL: {best_model_name} (R²: {best_r2:.4f})")
        logger.info(f"{'='*80}\n")
        
        # Save best model info
        with open(MODELS_DIR / "best_regression_model.txt", 'w') as f:
            f.write(f"Best Model: {best_model_name}\n")
            f.write(f"R² Score: {best_r2:.4f}\n")
            f.write(f"Model Path: {MODELS_DIR / 'artifacts' / f'regression_{best_model_name}' / 'model.joblib'}\n")
        
        return results, best_model_name
    
    def generate_summary_report(self, clf_results, reg_results):
        """Generate summary report of all models"""
        logger.info("Generating summary report...")
        
        # Classification summary
        clf_df = pd.DataFrame({
            'Model': list(clf_results.keys()),
            'Accuracy': [r['accuracy'] for r in clf_results.values()],
            'Precision': [r['precision'] for r in clf_results.values()],
            'Recall': [r['recall'] for r in clf_results.values()],
            'F1_Score': [r['f1_score'] for r in clf_results.values()],
            'ROC_AUC': [r['roc_auc'] for r in clf_results.values()],
            'CV_Score': [r['cv_score'] for r in clf_results.values()]
        })
        clf_df = clf_df.round(4)
        clf_df.to_csv(MODELS_DIR / "classification_models_summary.csv", index=False)
        
        # Regression summary
        reg_df = pd.DataFrame({
            'Model': list(reg_results.keys()),
            'RMSE': [r['rmse'] for r in reg_results.values()],
            'MAE': [r['mae'] for r in reg_results.values()],
            'R2_Score': [r['r2_score'] for r in reg_results.values()],
            'MAPE': [r['mape'] for r in reg_results.values()],
            'CV_Score': [r['cv_score'] for r in reg_results.values()]
        })
        reg_df = reg_df.round(4)
        reg_df.to_csv(MODELS_DIR / "regression_models_summary.csv", index=False)
        
        logger.info(f"\nClassification Models Summary:\n{clf_df.to_string()}")
        logger.info(f"\nRegression Models Summary:\n{reg_df.to_string()}")
        
        logger.info(f"\nSummary reports saved to {MODELS_DIR}")


def main():
    """Main training pipeline"""
    logger.info("="*80)
    logger.info("EMI PREDICTION - COMPREHENSIVE MODEL TRAINING")
    logger.info("="*80)
    
    trainer = EMIModelTrainer()
    
    # Load and prepare data
    X, y_class, y_reg = trainer.load_and_prepare_data()
    
    # Train models (use sample_size=50000 for faster testing, None for full dataset)
    sample_size = 50000  # Change to None to train on full dataset
    
    clf_results, best_clf = trainer.train_classification_models(sample_size=sample_size)
    reg_results, best_reg = trainer.train_regression_models(sample_size=sample_size)
    
    # Generate summary
    trainer.generate_summary_report(clf_results, reg_results)
    
    logger.info("\n" + "="*80)
    logger.info("TRAINING COMPLETED SUCCESSFULLY!")
    logger.info(f"Best Classification Model: {best_clf}")
    logger.info(f"Best Regression Model: {best_reg}")
    logger.info(f"View MLflow UI: mlflow ui --backend-store-uri {MLFLOW_URI}")
    logger.info("="*80 + "\n")


if __name__ == "__main__":
    main()

