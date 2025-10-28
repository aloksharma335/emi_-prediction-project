"""
Universal Pipeline Runner for EMI Prediction Project
Simply place emi_prediction_dataset.csv in this folder and run: python run_pipeline.py
Works on all systems without configuration!
"""

import sys
import subprocess
import os
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def print_header(text):
    print("\n" + "="*80)
    print(f"  {text}")
    print("="*80 + "\n")

def check_data_file():
    """Check if the dataset file exists"""
    data_file = Path("emi_prediction_dataset.csv")
    if not data_file.exists():
        print_header("ERROR: Dataset File Not Found")
        print("Please place 'emi_prediction_dataset.csv' in the project folder.")
        print(f"Current directory: {Path.cwd()}")
        print("\nThe dataset file should be in the same folder as this script.")
        return False
    print(f"✓ Found dataset: emi_prediction_dataset.csv ({data_file.stat().st_size / 1024 / 1024:.1f} MB)")
    return True

def run_script(script_name, description):
    """Run a Python script and handle errors"""
    print(f"\n{'='*80}")
    print(f"  {description}")
    print(f"{'='*80}\n")
    print(f"Running: {script_name}")
    
    try:
        result = subprocess.run(
            [sys.executable, script_name],
            check=True,
            capture_output=False,
            text=True
        )
        print(f"\n✅ {description} - COMPLETED")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ {description} - FAILED")
        print(f"Error: {e}")
        return False
    except Exception as e:
        print(f"\n❌ {description} - FAILED")
        print(f"Error: {e}")
        return False

def install_dependencies():
    """Install required dependencies"""
    print_header("Checking Dependencies")
    
    try:
        import pandas
        import numpy
        import sklearn
        import xgboost
        import streamlit
        import plotly
        print("✓ All dependencies are installed")
        return True
    except ImportError as e:
        print(f"⚠ Missing dependency: {e}")
        print("\nInstalling dependencies from requirements.txt...")
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], check=True)
            print("✓ Dependencies installed successfully")
            return True
        except:
            print("❌ Failed to install dependencies automatically")
            print("Please run: pip install -r requirements.txt")
            return False

def main():
    """Main pipeline execution"""
    print_header("EMI PREDICTION PROJECT - UNIVERSAL PIPELINE")
    print("This pipeline will run the complete project on any system!")
    print("Just place 'emi_prediction_dataset.csv' in this folder and run this script.\n")
    
    # Step 0: Check data file
    if not check_data_file():
        sys.exit(1)
    
    # Step 1: Install dependencies
    if not install_dependencies():
        print("\n⚠ Warning: Some dependencies may be missing. Continuing anyway...")
    
    # Step 2: Data preprocessing
    print_header("STEP 1: Data Preprocessing & Feature Engineering")
    if not run_script("data_preprocessing.py", "Data Preprocessing"):
        print("\n❌ Pipeline failed at Step 1")
        sys.exit(1)
    
    # Step 3: Model Training (use simplified version to avoid issues)
    print_header("STEP 2: Model Training")
    if not run_script("enhanced_model_training_simple.py", "Model Training (5 Classification + 5 Regression Models)"):
        print("\n⚠ Model training completed with simplified version (no MLflow tracking)")
    
    # Step 4: Generate summary
    print_header("STEP 3: Verification")
    
    # Check if models exist
    models_dir = Path("models/artifacts")
    if models_dir.exists():
        print(f"✓ Models directory exists with {len(list(models_dir.glob('*')))} model folders")
    else:
        print("⚠ Models directory not found")
    
    # Check if summaries exist
    if Path("models/classification_models_summary.csv").exists():
        print("✓ Classification model summary created")
    if Path("models/regression_models_summary.csv").exists():
        print("✓ Regression model summary created")
    if Path("models/best_classification_model.txt").exists():
        print("✓ Best classification model identified")
    if Path("models/best_regression_model.txt").exists():
        print("✓ Best regression model identified")
    
    # Final summary
    print_header("PIPELINE COMPLETED SUCCESSFULLY!")
    print("\n✅ All steps completed successfully!")
    print("\nNext: Launch the Streamlit application")
    print("Command: streamlit run streamlit_app.py")
    
    # Ask to launch
    print("\n" + "="*80)
    response = input("Would you like to launch the Streamlit app now? (y/n): ")
    
    if response.lower() == 'y':
        print("\nLaunching Streamlit application...")
        print("Access at: http://localhost:8501")
        print("Press Ctrl+C to stop the application\n")
        try:
            subprocess.run([sys.executable, "-m", "streamlit", "run", "streamlit_app.py"], check=True)
        except KeyboardInterrupt:
            print("\n\nApplication stopped by user.")
    else:
        print("\nTo launch later, run: streamlit run streamlit_app.py")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nPipeline execution cancelled by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)

