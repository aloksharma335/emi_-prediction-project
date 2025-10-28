import streamlit as st
from mlflow_config import MLflowConfig
import os

# Configure logging
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    # Set page config first
    st.set_page_config(
        page_title="EMIPredict AI",
        page_icon="💰",
        layout="wide"
    )
    
    try:
        # Initialize MLflow once
        mlflow_config = MLflowConfig()
        experiment_id = mlflow_config.setup()
        logger.info(f"MLflow experiment ID: {experiment_id}")
        
        # Your existing app code here
        st.sidebar.title("Navigation")
        page = st.sidebar.selectbox(
            "Select a page",
            ["Home", "Predict EMI", "Model Performance"]
        )
        
        if page == "Home":
            st.title("EMIPredict AI Platform")
            st.write("Welcome to our intelligent financial risk assessment platform")
            
    except Exception as e:
        logger.error(f"Error during startup: {str(e)}")
        st.error("An error occurred during application startup. Please check the logs.")

if __name__ == "__main__":
    main()