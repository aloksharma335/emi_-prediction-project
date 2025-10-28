"""
Simplified Model Training without MLflow Integration
Use this version if you encounter permission errors with MLflow
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error, mean_absolute_error, r2_score
)

# Classification models
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb

# Regression models
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "financial_data_cleaned.csv"
MODELS_DIR = BASE_DIR / "models"
RANDOM_STATE = 42

MODELS_DIR.mkdir(exist_ok=True)
(MODELS_DIR / "artifacts").mkdir(exist_ok=True)

class EMIModelTrainer:
    def __init__(self):
        self.X = None
        self.y_class = None
        self.y_reg = None
        self.feature_names = []
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        
    def load_and_prepare_data(self):
        logger.info(f"Loading data from {DATA_PATH}")
        df = pd.read_csv(DATA_PATH, low_memory=False)
        
        exclude_cols = ['emi_eligibility', 'max_monthly_emi', 'gender', 'marital_status',
                       'education', 'employment_type', 'company_type', 'house_type',
                       'emi_scenario', 'existing_loans']
        
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        self.X = df[feature_cols].copy()
        
        for col in self.X.columns:
            self.X[col] = pd.to_numeric(self.X[col], errors='coerce')
        
        self.X = self.X.fillna(self.X.median())
        self.X = self.X.replace([np.inf, -np.inf], np.nan).fillna(self.X.median())
        
        self.feature_names = self.X.columns.tolist()
        self.y_class = df['emi_eligibility'].astype(str)
        self.y_reg = pd.to_numeric(df['max_monthly_emi'], errors='coerce').fillna(df['max_monthly_emi'].median())
        
        logger.info(f"Prepared {len(self.feature_names)} features for {len(self.X)} samples")
        return self.X, self.y_class, self.y_reg
    
    def train_classification_models(self, sample_size=50000):
        logger.info("Training classification models...")
        
        if sample_size and sample_size < len(self.X):
            indices = np.random.choice(len(self.X), sample_size, replace=False)
            X_sample = self.X.iloc[indices]
            y_sample = self.y_class.iloc[indices]
        else:
            X_sample = self.X
            y_sample = self.y_class
        
        y_encoded = self.label_encoder.fit_transform(y_sample)
        X_train, X_test, y_train, y_test = train_test_split(
            X_sample, y_encoded, test_size=0.2, random_state=RANDOM_STATE, stratify=y_encoded
        )
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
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
            model.fit(X_train_scaled, y_train)
            
            y_pred = model.predict(X_test_scaled)
            
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
            recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
            
            artifacts_dir = MODELS_DIR / "artifacts" / f"classification_{name}"
            artifacts_dir.mkdir(parents=True, exist_ok=True)
            
            joblib.dump(model, artifacts_dir / "model.joblib")
            joblib.dump(self.scaler, artifacts_dir / "scaler.joblib")
            joblib.dump(self.label_encoder, artifacts_dir / "label_encoder.joblib")
            
            results[name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1
            }
            
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_model_name = name
            
            logger.info(f"{name} - Accuracy: {accuracy:.4f}, F1: {f1:.4f}")
        
        with open(MODELS_DIR / "best_classification_model.txt", 'w') as f:
            f.write(f"Best Model: {best_model_name}\nAccuracy: {best_accuracy:.4f}\n")
        
        return results, best_model_name
    
    def train_regression_models(self, sample_size=50000):
        logger.info("Training regression models...")
        
        if sample_size and sample_size < len(self.X):
            indices = np.random.choice(len(self.X), sample_size, replace=False)
            X_sample = self.X.iloc[indices]
            y_sample = self.y_reg.iloc[indices]
        else:
            X_sample = self.X
            y_sample = self.y_reg
        
        X_train, X_test, y_train, y_test = train_test_split(
            X_sample, y_sample, test_size=0.2, random_state=RANDOM_STATE
        )
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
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
            model.fit(X_train_scaled, y_train)
            
            y_pred = model.predict(X_test_scaled)
            
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            artifacts_dir = MODELS_DIR / "artifacts" / f"regression_{name}"
            artifacts_dir.mkdir(parents=True, exist_ok=True)
            
            joblib.dump(model, artifacts_dir / "model.joblib")
            joblib.dump(scaler, artifacts_dir / "scaler.joblib")
            
            results[name] = {
                'rmse': rmse,
                'mae': mae,
                'r2_score': r2
            }
            
            if r2 > best_r2:
                best_r2 = r2
                best_model_name = name
            
            logger.info(f"{name} - RMSE: {rmse:.2f}, MAE: {mae:.2f}, R²: {r2:.4f}")
        
        with open(MODELS_DIR / "best_regression_model.txt", 'w') as f:
            f.write(f"Best Model: {best_model_name}\nR²: {best_r2:.4f}\n")
        
        return results, best_model_name
    
    def generate_summary_report(self, clf_results, reg_results):
        clf_df = pd.DataFrame({
            'Model': list(clf_results.keys()),
            'Accuracy': [r['accuracy'] for r in clf_results.values()],
            'Precision': [r['precision'] for r in clf_results.values()],
            'Recall': [r['recall'] for r in clf_results.values()],
            'F1_Score': [r['f1_score'] for r in clf_results.values()]
        })
        clf_df.to_csv(MODELS_DIR / "classification_models_summary.csv", index=False)
        
        reg_df = pd.DataFrame({
            'Model': list(reg_results.keys()),
            'RMSE': [r['rmse'] for r in reg_results.values()],
            'MAE': [r['mae'] for r in reg_results.values()],
            'R2_Score': [r['r2_score'] for r in reg_results.values()]
        })
        reg_df.to_csv(MODELS_DIR / "regression_models_summary.csv", index=False)
        
        logger.info(f"\nClassification Summary:\n{clf_df}")
        logger.info(f"\nRegression Summary:\n{reg_df}")

def main():
    logger.info("Starting model training...")
    
    trainer = EMIModelTrainer()
    X, y_class, y_reg = trainer.load_and_prepare_data()
    
    sample_size = 50000
    clf_results, best_clf = trainer.train_classification_models(sample_size=sample_size)
    reg_results, best_reg = trainer.train_regression_models(sample_size=sample_size)
    
    trainer.generate_summary_report(clf_results, reg_results)
    
    logger.info(f"\nBest Classification Model: {best_clf}")
    logger.info(f"Best Regression Model: {best_reg}")

if __name__ == "__main__":
    main()

