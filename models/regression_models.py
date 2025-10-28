import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import mlflow
import mlflow.sklearn
from .model_utils import prepare_data, split_and_scale_data

def train_regression_models(df: pd.DataFrame):
    """Train and evaluate regression models for maximum EMI prediction"""
    
    # Prepare features
    X, label_encoders = prepare_data(df)
    y = df['max_monthly_emi']
    
    # Split and scale data
    X_train_scaled, X_test_scaled, y_train, y_test, scaler = split_and_scale_data(X, y)
    
    # Define models
    models = {
        'linear': LinearRegression(),
        'random_forest': RandomForestRegressor(n_estimators=100),
        'xgboost': xgb.XGBRegressor()
    }
    
    results = {}
    
    # Train and evaluate models
    with mlflow.start_run(run_name='regression_models'):
        for name, model in models.items():
            with mlflow.start_run(nested=True, run_name=name):
                # Train model
                model.fit(X_train_scaled, y_train)
                
                # Make predictions
                y_pred = model.predict(X_test_scaled)
                
                # Calculate metrics
                rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                mae = mean_absolute_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                
                # Log metrics to MLflow
                mlflow.log_metric('rmse', rmse)
                mlflow.log_metric('mae', mae)
                mlflow.log_metric('r2', r2)
                mlflow.log_param('model_type', name)
                
                # Save model
                mlflow.sklearn.log_model(model, name)
                
                results[name] = {
                    'model': model,
                    'rmse': rmse,
                    'mae': mae,
                    'r2': r2,
                    'feature_importance': get_feature_importance(model, X.columns, name)
                }
    
    return results, scaler, label_encoders

def get_feature_importance(model, feature_names, model_type):
    """Extract feature importance from regression models"""
    if model_type == 'linear':
        importance = np.abs(model.coef_)
    elif model_type in ['random_forest', 'xgboost']:
        importance = model.feature_importances_
    else:
        return None
    
    return dict(zip(feature_names, importance))