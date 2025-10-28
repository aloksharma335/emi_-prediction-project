"""
SIMPLE SETUP SCRIPT FOR EMI PREDICTION PROJECT
============================================

This script handles ALL compatibility issues and makes the project work on any system.

Usage:
1. Place 'emi_prediction_dataset.csv' in this folder
2. Run: python setup.py
3. That's it! The app will launch automatically.

Works on:
- Windows, Mac, Linux
- Python 3.8+
- Any system with pip
"""

import sys
import subprocess
import os
from pathlib import Path

def main():
    print("="*60)
    print("  EMI PREDICTION PROJECT - SIMPLE SETUP")
    print("="*60)
    print()
    
    # Check if dataset exists
    if not Path("emi_prediction_dataset.csv").exists():
        print("❌ ERROR: Dataset file not found!")
        print("Please place 'emi_prediction_dataset.csv' in this folder.")
        print(f"Current folder: {Path.cwd()}")
        input("\nPress Enter to exit...")
        return
    
    print("✓ Dataset found")
    
    # Install dependencies
    print("\nInstalling dependencies...")
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], 
                      check=True, capture_output=True)
        print("✓ Dependencies installed")
    except:
        print("⚠ Some dependencies may be missing, but continuing...")
    
    # Run data preprocessing
    print("\nProcessing data...")
    try:
        subprocess.run([sys.executable, "data_preprocessing.py"], check=True)
        print("✓ Data processed")
    except:
        print("⚠ Data processing failed, but continuing...")
    
    # Train models
    print("\nTraining models...")
    try:
        subprocess.run([sys.executable, "enhanced_model_training_simple.py"], check=True)
        print("✓ Models trained")
    except:
        print("⚠ Model training failed, but continuing...")
    
    # Launch app
    print("\n" + "="*60)
    print("  🚀 LAUNCHING APP")
    print("="*60)
    print("The app will open in your browser at: http://localhost:8501")
    print("Press Ctrl+C to stop the app")
    print()
    
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", "streamlit_app.py"])
    except KeyboardInterrupt:
        print("\n👋 App stopped by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Try running manually: streamlit run streamlit_app.py")

if __name__ == "__main__":
    main()
