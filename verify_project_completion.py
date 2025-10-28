"""
Project Completion Verification Script
Checks if all components are in place and ready for use
"""

import sys
from pathlib import Path
import importlib.util

# Fix encoding for Windows console
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def check_file(filepath, description):
    """Check if a file exists"""
    path = Path(filepath)
    exists = path.exists()
    size = path.stat().st_size if exists else 0
    status = "[OK]" if exists else "[MISSING]"
    print(f"{status} {description}: {filepath} ({size:,} bytes)" if exists else f"{status} {description}: {filepath} - NOT FOUND")
    return exists

def check_directory(dirpath, description):
    """Check if a directory exists"""
    path = Path(dirpath)
    exists = path.exists() and path.is_dir()
    count = len(list(path.glob('*'))) if exists else 0
    status = "[OK]" if exists else "[MISSING]"
    print(f"{status} {description}: {dirpath} ({count} items)" if exists else f"{status} {description}: {dirpath} - NOT FOUND")
    return exists

def check_module(module_name):
    """Check if a Python module can be imported"""
    try:
        spec = importlib.util.find_spec(module_name)
        exists = spec is not None
        status = "[OK]" if exists else "[MISSING]"
        print(f"{status} Module: {module_name}")
        return exists
    except Exception:
        print(f"[ERROR] Module: {module_name} - ERROR")
        return False

def print_header(text):
    """Print formatted header"""
    print("\n" + "="*80)
    print(f"  {text}")
    print("="*80)

def main():
    """Run all verification checks"""
    print_header("EMI PREDICTION PROJECT - COMPLETION VERIFICATION")
    
    results = {
        'files': 0,
        'files_total': 0,
        'directories': 0,
        'directories_total': 0,
        'modules': 0,
        'modules_total': 0
    }
    
    # Check core application files
    print_header("CORE APPLICATION FILES")
    files_to_check = [
        ("streamlit_app.py", "Main Streamlit Application"),
        ("data_preprocessing.py", "Data Preprocessing Script"),
        ("comprehensive_eda.py", "EDA Analysis Script"),
        ("enhanced_model_training.py", "Model Training Script"),
        ("run_complete_pipeline.py", "Pipeline Automation Script"),
    ]
    
    for filepath, desc in files_to_check:
        results['files_total'] += 1
        if check_file(filepath, desc):
            results['files'] += 1
    
    # Check configuration files
    print_header("CONFIGURATION FILES")
    config_files = [
        ("requirements.txt", "Python Dependencies"),
        (".streamlit/config.toml", "Streamlit Configuration"),
        ("README.md", "Main Documentation"),
        ("DEPLOYMENT_GUIDE.md", "Deployment Instructions"),
        ("PROJECT_SUMMARY.md", "Project Summary"),
    ]
    
    for filepath, desc in config_files:
        results['files_total'] += 1
        if check_file(filepath, desc):
            results['files'] += 1
    
    # Check data files
    print_header("DATA FILES")
    data_files = [
        ("emi_prediction_dataset.csv", "Raw Dataset"),
        ("financial_data_cleaned.csv", "Cleaned Dataset (Generated)"),
    ]
    
    for filepath, desc in data_files:
        results['files_total'] += 1
        if check_file(filepath, desc):
            results['files'] += 1
    
    # Check directories
    print_header("DIRECTORIES")
    directories = [
        ("models", "Models Directory"),
        ("models/artifacts", "Model Artifacts Directory"),
        (".streamlit", "Streamlit Config Directory"),
        ("eda_outputs", "EDA Outputs Directory (Generated)"),
    ]
    
    for dirpath, desc in directories:
        results['directories_total'] += 1
        if check_directory(dirpath, desc):
            results['directories'] += 1
    
    # Check Python modules
    print_header("PYTHON DEPENDENCIES")
    modules = [
        "streamlit",
        "pandas",
        "numpy",
        "sklearn",
        "xgboost",
        "mlflow",
        "plotly",
        "matplotlib",
        "seaborn",
        "joblib",
    ]
    
    for module in modules:
        results['modules_total'] += 1
        if check_module(module):
            results['modules'] += 1
    
    # Check model files (if they exist)
    print_header("MODEL FILES (Generated)")
    model_files = [
        ("models/classification_models_summary.csv", "Classification Summary"),
        ("models/regression_models_summary.csv", "Regression Summary"),
        ("models/best_classification_model.txt", "Best Classification Model"),
        ("models/best_regression_model.txt", "Best Regression Model"),
    ]
    
    model_files_present = 0
    for filepath, desc in model_files:
        if check_file(filepath, desc):
            model_files_present += 1
    
    # Summary
    print_header("VERIFICATION SUMMARY")
    
    files_pct = (results['files'] / results['files_total'] * 100) if results['files_total'] > 0 else 0
    dirs_pct = (results['directories'] / results['directories_total'] * 100) if results['directories_total'] > 0 else 0
    modules_pct = (results['modules'] / results['modules_total'] * 100) if results['modules_total'] > 0 else 0
    
    print(f"\n📄 Files: {results['files']}/{results['files_total']} ({files_pct:.0f}%)")
    print(f"📁 Directories: {results['directories']}/{results['directories_total']} ({dirs_pct:.0f}%)")
    print(f"📦 Modules: {results['modules']}/{results['modules_total']} ({modules_pct:.0f}%)")
    print(f"🤖 Model Files: {model_files_present}/{len(model_files)} (Generated after training)")
    
    # Overall status
    all_core_present = (results['files'] >= 10 and 
                       results['directories'] >= 2 and 
                       results['modules'] == results['modules_total'])
    
    print("\n" + "="*80)
    if all_core_present:
        print("[SUCCESS] PROJECT VERIFICATION PASSED!")
        print("\nCore components are in place. You can proceed with:")
        print("1. Data Preprocessing: python data_preprocessing.py")
        print("2. Model Training: python enhanced_model_training.py")
        print("3. Launch App: streamlit run streamlit_app.py")
        print("\nOr run complete pipeline: python run_complete_pipeline.py")
    else:
        print("[WARNING] PROJECT VERIFICATION INCOMPLETE")
        print("\nMissing components detected. Please check the items marked with [MISSING] above.")
        if results['modules'] < results['modules_total']:
            print("\n[TIP] To install missing dependencies:")
            print("   pip install -r requirements.txt")
    
    print("="*80 + "\n")
    
    # Next steps
    print_header("NEXT STEPS")
    
    if not Path("financial_data_cleaned.csv").exists():
        print("[TODO] Step 1: Run data preprocessing")
        print("   python data_preprocessing.py")
    else:
        print("[DONE] Step 1: Data preprocessing - COMPLETE")
    
    if model_files_present == 0:
        print("\n[TODO] Step 2: Train machine learning models")
        print("   python enhanced_model_training.py")
    else:
        print("\n[DONE] Step 2: Model training - COMPLETE")
    
    if Path("financial_data_cleaned.csv").exists() and model_files_present > 0:
        print("\n[READY] Step 3: Launch Streamlit application")
        print("   streamlit run streamlit_app.py")
    else:
        print("\n[TODO] Step 3: Complete steps 1 and 2 first")
    
    print("\n" + "="*80 + "\n")
    
    return 0 if all_core_present else 1

if __name__ == "__main__":
    sys.exit(main())

