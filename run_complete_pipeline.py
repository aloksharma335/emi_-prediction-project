"""
Complete Pipeline Runner - Executes all steps in sequence
Run this script to execute the entire EMI prediction pipeline from start to finish
"""

import subprocess
import sys
import time
from pathlib import Path

def print_header(text):
    """Print formatted header"""
    print("\n" + "="*80)
    print(f"  {text}")
    print("="*80 + "\n")

def run_script(script_name, description):
    """Run a Python script and handle errors"""
    print_header(f"STEP: {description}")
    print(f"Running: {script_name}")
    print("-" * 80)
    
    start_time = time.time()
    
    try:
        result = subprocess.run(
            [sys.executable, script_name],
            check=True,
            capture_output=False,
            text=True
        )
        
        elapsed_time = time.time() - start_time
        print(f"\n✅ {description} completed successfully in {elapsed_time:.2f} seconds")
        return True
        
    except subprocess.CalledProcessError as e:
        elapsed_time = time.time() - start_time
        print(f"\n❌ {description} failed after {elapsed_time:.2f} seconds")
        print(f"Error: {e}")
        return False
    except FileNotFoundError:
        print(f"\n❌ Script not found: {script_name}")
        return False

def main():
    """Run complete pipeline"""
    print_header("EMI PREDICTION - COMPLETE PIPELINE EXECUTION")
    print("This script will run all steps of the EMI prediction pipeline:")
    print("1. Data Preprocessing & Feature Engineering")
    print("2. Exploratory Data Analysis")
    print("3. Model Training (Classification & Regression)")
    print("4. Launch Streamlit Application")
    print("\n" + "-"*80)
    
    input("\nPress Enter to start the pipeline (or Ctrl+C to cancel)...")
    
    # Track overall start time
    pipeline_start = time.time()
    
    # Step 1: Data Preprocessing
    if not run_script("data_preprocessing.py", "Data Preprocessing & Feature Engineering"):
        print("\n❌ Pipeline failed at Step 1")
        sys.exit(1)
    
    # Step 2: EDA (Optional - can fail without stopping pipeline)
    print_header("OPTIONAL: Exploratory Data Analysis")
    print("Running EDA script (visualization generation)...")
    run_script("comprehensive_eda.py", "Exploratory Data Analysis")
    # Don't exit if EDA fails
    
    # Step 3: Model Training
    if not run_script("enhanced_model_training.py", "Model Training & Evaluation"):
        print("\n❌ Pipeline failed at Step 3")
        sys.exit(1)
    
    # Calculate total time
    total_time = time.time() - pipeline_start
    
    print_header("PIPELINE COMPLETED SUCCESSFULLY!")
    print(f"Total execution time: {total_time/60:.2f} minutes")
    print("\nNext Steps:")
    print("1. View model performance: Check models/classification_models_summary.csv and models/regression_models_summary.csv")
    print("2. Launch Streamlit app: streamlit run streamlit_app.py")
    print("3. View MLflow UI: mlflow ui --backend-store-uri sqlite:///mlflow.db")
    print("\n" + "="*80)
    
    # Ask if user wants to launch Streamlit
    print("\nWould you like to launch the Streamlit application now?")
    response = input("Enter 'y' to launch, or any other key to exit: ")
    
    if response.lower() == 'y':
        print("\nLaunching Streamlit application...")
        print("Access the app at: http://localhost:8501")
        print("Press Ctrl+C to stop the application")
        try:
            subprocess.run([sys.executable, "-m", "streamlit", "run", "streamlit_app.py"], check=True)
        except KeyboardInterrupt:
            print("\n\nStreamlit application stopped.")
        except Exception as e:
            print(f"\n❌ Failed to launch Streamlit: {e}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n❌ Pipeline execution cancelled by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)

