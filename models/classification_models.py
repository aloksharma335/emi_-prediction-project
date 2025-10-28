import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
import mlflow
import mlflow.sklearn
from .model_utils import prepare_data, split_and_scale_data

def train_classification_models(df: pd.DataFrame):
    """Train and evaluate classification models for EMI eligibility"""
    
    # Prepare features
    X, label_encoders = prepare_data(df)
    y = df['emi_eligibility']
    
    # Split and scale data
    X_train_scaled, X_test_scaled, y_train, y_test, scaler = split_and_scale_data(X, y)
    
    # Define models
    models = {
        'logistic': LogisticRegression(max_iter=1000),
        'random_forest': RandomForestClassifier(n_estimators=100),
        'xgboost': xgb.XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')
    }
    
    results = {}
    
    # Train and evaluate models
    with mlflow.start_run(run_name='classification_models'):
        for name, model in models.items():
            with mlflow.start_run(nested=True, run_name=name):
                # Train model
                model.fit(X_train_scaled, y_train)
                
                # Make predictions
                y_pred = model.predict(X_test_scaled)
                
                # Calculate metrics
                accuracy = accuracy_score(y_test, y_pred)
                
                # Log metrics to MLflow
                mlflow.log_metric('accuracy', accuracy)
                mlflow.log_param('model_type', name)
                
                # Save model
                mlflow.sklearn.log_model(model, name)
                
                results[name] = {
                    'model': model,
                    'accuracy': accuracy,
                    'report': classification_report(y_test, y_pred),
                    'feature_importance': get_feature_importance(model, X.columns, name)
                }
    
    return results, scaler, label_encoders

def get_feature_importance(model, feature_names, model_type):
    """Extract feature importance from models"""
    if model_type == 'logistic':
        importance = np.abs(model.coef_[0])
    elif model_type in ['random_forest', 'xgboost']:
        importance = model.feature_importances_
    else:
        return None
    
    return dict(zip(feature_names, importance))