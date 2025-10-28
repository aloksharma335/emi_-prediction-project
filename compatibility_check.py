"""
FINAL COMPATIBILITY CHECK FOR EMI PREDICTION PROJECT
==================================================

This script verifies that the project is ready to run on any system.
Run this to check if everything is properly configured for universal compatibility.
"""

import sys
import os
from pathlib import Path
import importlib.util

def check_python_version():
    """Check Python version compatibility"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8+ required. Current:", f"{version.major}.{version.minor}")
        return False
    print(f"✅ Python version OK: {version.major}.{version.minor}.{version.micro}")
    return True

def check_dataset():
    """Check if dataset exists"""
    dataset_path = Path("emi_prediction_dataset.csv")
    if not dataset_path.exists():
        print("❌ Dataset not found!")
        print("Please place 'emi_prediction_dataset.csv' in this folder")
        return False
    print(f"✅ Dataset found: {dataset_path.stat().st_size / (1024*1024):.1f} MB")
    return True

def check_hardcoded_paths():
    """Check for any remaining hardcoded paths"""
    print("\n🔍 Checking for hardcoded paths...")
    
    # Files to check
    files_to_check = [
        "data_preprocessing.py",
        "enhanced_model_training_simple.py", 
        "streamlit_app.py",
        "setup.py",
        "universal_runner.py"
    ]
    
    issues_found = []
    
    for file_path in files_to_check:
        if Path(file_path).exists():
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                    
                # Check for Windows-specific paths
                if 'C:\\Users' in content or 'C:/Users' in content:
                    issues_found.append(f"{file_path}: Contains hardcoded Windows path")
                elif 'r"C:' in content or "r'C:" in content:
                    issues_found.append(f"{file_path}: Contains hardcoded Windows path")
                    
            except Exception as e:
                issues_found.append(f"{file_path}: Error reading file - {e}")
    
    if issues_found:
        print("❌ Hardcoded paths found:")
        for issue in issues_found:
            print(f"   - {issue}")
        return False
    else:
        print("✅ No hardcoded paths found in main files")
        return True

def check_dependencies():
    """Check if required dependencies can be imported"""
    print("\n🔍 Checking dependencies...")
    
    required_packages = [
        'pandas', 'numpy', 'scikit-learn', 'xgboost', 
        'streamlit', 'plotly', 'matplotlib', 'seaborn', 'joblib'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'scikit-learn':
                importlib.import_module('sklearn')
            else:
                importlib.import_module(package)
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package} (missing)")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n⚠ Missing packages: {', '.join(missing_packages)}")
        print("Run: pip install -r requirements.txt")
        return False
    else:
        print("✅ All dependencies available")
        return True

def check_file_structure():
    """Check if all essential files exist"""
    print("\n🔍 Checking file structure...")
    
    essential_files = [
        "setup.py",
        "universal_runner.py", 
        "streamlit_app.py",
        "data_preprocessing.py",
        "enhanced_model_training_simple.py",
        "requirements.txt",
        "README_UNIVERSAL.md"
    ]
    
    missing_files = []
    
    for file_path in essential_files:
        if Path(file_path).exists():
            print(f"✅ {file_path}")
        else:
            print(f"❌ {file_path} (missing)")
            missing_files.append(file_path)
    
    if missing_files:
        print(f"\n⚠ Missing files: {', '.join(missing_files)}")
        return False
    else:
        print("✅ All essential files present")
        return True

def main():
    """Main compatibility check"""
    print("="*80)
    print("  EMI PREDICTION PROJECT - COMPATIBILITY CHECK")
    print("="*80)
    print()
    
    checks = [
        ("Python Version", check_python_version),
        ("Dataset File", check_dataset),
        ("File Structure", check_file_structure),
        ("Hardcoded Paths", check_hardcoded_paths),
        ("Dependencies", check_dependencies)
    ]
    
    results = []
    
    for check_name, check_func in checks:
        print(f"\n{'='*60}")
        print(f"  {check_name.upper()}")
        print(f"{'='*60}")
        
        try:
            result = check_func()
            results.append((check_name, result))
        except Exception as e:
            print(f"❌ Error during {check_name}: {e}")
            results.append((check_name, False))
    
    # Final summary
    print("\n" + "="*80)
    print("  FINAL COMPATIBILITY SUMMARY")
    print("="*80)
    
    passed = 0
    total = len(results)
    
    for check_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} - {check_name}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} checks passed")
    
    if passed == total:
        print("\n🎉 PROJECT IS READY FOR ANY SYSTEM!")
        print("\nYour friend can now:")
        print("1. Copy the project folder")
        print("2. Place emi_prediction_dataset.csv in the folder")
        print("3. Run: python setup.py")
        print("\nIt will work on Windows, Mac, Linux - anywhere!")
    else:
        print(f"\n⚠ {total - passed} issues need to be fixed before universal compatibility")
    
    return passed == total

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\nCheck cancelled by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)
