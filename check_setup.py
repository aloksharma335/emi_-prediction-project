"""
Setup Checker - Verifies if the project is ready to run
Run this before running the app to check if everything is set up correctly
"""

import sys
from pathlib import Path

def check_setup():
    """Check if project setup is complete"""
    print("="*80)
    print("  EMI PREDICTION PROJECT - SETUP CHECKER")
    print("="*80 + "\n")
    
    issues = []
    warnings = []
    
    # Check 1: Dataset file
    if Path("emi_prediction_dataset.csv").exists():
        size = Path("emi_prediction_dataset.csv").stat().st_size / 1024 / 1024
        print(f"✓ Dataset file found: emi_prediction_dataset.csv ({size:.1f} MB)")
    else:
        issues.append("Dataset file (emi_prediction_dataset.csv) not found")
        print("✗ Dataset file not found: emi_prediction_dataset.csv")
    
    # Check 2: Cleaned data
    if Path("financial_data_cleaned.csv").exists():
        print("✓ Cleaned dataset exists: financial_data_cleaned.csv")
    else:
        warnings.append("Run data_preprocessing.py first")
        print("⚠ Cleaned dataset not found - run data_preprocessing.py")
    
    # Check 3: Models
    if Path("models/artifacts").exists():
        model_count = len([p for p in Path("models/artifacts").iterdir() if p.is_dir()])
        print(f"✓ Trained models found: {model_count} models")
    else:
        warnings.append("Run model training first")
        print("⚠ No trained models found - run model training script")
    
    # Check 4: Model summaries
    if Path("models/best_classification_model.txt").exists():
        print("✓ Classification model summary exists")
    else:
        warnings.append("Classification models not trained")
        print("⚠ Classification model summary not found")
    
    if Path("models/best_regression_model.txt").exists():
        print("✓ Regression model summary exists")
    else:
        warnings.append("Regression models not trained")
        print("⚠ Regression model summary not found")
    
    # Check 5: Python packages
    print("\nChecking dependencies...")
    required_packages = ['pandas', 'numpy', 'sklearn', 'xgboost', 'streamlit', 'plotly']
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✓ {package} installed")
        except ImportError:
            missing_packages.append(package)
            print(f"✗ {package} not installed")
    
    # Summary
    print("\n" + "="*80)
    print("  SUMMARY")
    print("="*80)
    
    if issues:
        print("\n❌ CRITICAL ISSUES:")
        for issue in issues:
            print(f"  • {issue}")
    
    if warnings:
        print("\n⚠ WARNINGS:")
        for warning in warnings:
            print(f"  • {warning}")
    
    if missing_packages:
        print("\n📦 MISSING PACKAGES:")
        print("  Install with: pip install " + " ".join(missing_packages))
    
    if not issues and not warnings and not missing_packages:
        print("\n✅ ALL CHECKS PASSED - Project is ready!")
        print("\nTo run the app: streamlit run streamlit_app.py")
    else:
        print("\n📝 RECOMMENDED ACTIONS:")
        print("1. Place emi_prediction_dataset.csv in the project folder")
        print("2. Run: python run_pipeline.py")
        print("3. Then launch: streamlit run streamlit_app.py")
    
    print("="*80 + "\n")
    
    return len(issues) == 0 and len(missing_packages) == 0

if __name__ == "__main__":
    if check_setup():
        sys.exit(0)
    else:
        sys.exit(1)

