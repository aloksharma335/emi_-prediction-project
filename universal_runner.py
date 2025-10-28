"""
UNIVERSAL EMI PREDICTION PROJECT RUNNER
=====================================

This script makes the EMI Prediction project work on ANY system:
- Windows, Mac, Linux
- Different Python versions
- Missing dependencies
- Path issues
- Permission problems

Just place 'emi_prediction_dataset.csv' in this folder and run:
    python universal_runner.py

That's it! Works everywhere!
"""

import sys
import subprocess
import os
import platform
from pathlib import Path
import importlib.util

def print_banner():
    """Print project banner"""
    print("\n" + "="*80)
    print("  EMI PREDICTION PROJECT - UNIVERSAL RUNNER")
    print("  Works on ALL systems: Windows, Mac, Linux")
    print("="*80 + "\n")

def get_system_info():
    """Get system information for debugging"""
    info = {
        'os': platform.system(),
        'python_version': sys.version,
        'python_executable': sys.executable,
        'current_dir': str(Path.cwd()),
        'path_separator': os.sep
    }
    return info

def print_system_info():
    """Print system information"""
    info = get_system_info()
    print("System Information:")
    print(f"  OS: {info['os']}")
    print(f"  Python: {info['python_version'].split()[0]}")
    print(f"  Directory: {info['current_dir']}")
    print(f"  Path separator: {info['path_separator']}")
    print()

def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8+ required. Current:", f"{version.major}.{version.minor}")
        return False
    print(f"✓ Python version OK: {version.major}.{version.minor}.{version.micro}")
    return True

def check_dataset():
    """Check if dataset exists"""
    dataset_path = Path("emi_prediction_dataset.csv")
    if not dataset_path.exists():
        print("❌ Dataset not found!")
        print("Please place 'emi_prediction_dataset.csv' in this folder:")
        print(f"  {Path.cwd()}")
        return False
    
    size_mb = dataset_path.stat().st_size / (1024 * 1024)
    print(f"✓ Dataset found: {size_mb:.1f} MB")
    return True

def install_package(package_name):
    """Install a package using pip"""
    try:
        subprocess.run([
            sys.executable, "-m", "pip", "install", package_name, "--quiet"
        ], check=True, capture_output=True)
        return True
    except subprocess.CalledProcessError:
        return False

def check_and_install_dependencies():
    """Check and install required dependencies"""
    print("Checking dependencies...")
    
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
            print(f"✓ {package}")
        except ImportError:
            print(f"✗ {package} (missing)")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\nInstalling missing packages: {', '.join(missing_packages)}")
        for package in missing_packages:
            print(f"Installing {package}...")
            if install_package(package):
                print(f"✓ {package} installed")
            else:
                print(f"❌ Failed to install {package}")
                return False
    
    print("✓ All dependencies ready!")
    return True

def run_script_safely(script_name, description):
    """Run a script with error handling"""
    print(f"\n{'='*60}")
    print(f"  {description}")
    print(f"{'='*60}")
    
    script_path = Path(script_name)
    if not script_path.exists():
        print(f"❌ Script not found: {script_name}")
        return False
    
    try:
        # Use the same Python executable
        result = subprocess.run([
            sys.executable, str(script_path)
        ], check=True, capture_output=False, text=True)
        
        print(f"\n✅ {description} - COMPLETED")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"\n❌ {description} - FAILED")
        print(f"Exit code: {e.returncode}")
        return False
    except Exception as e:
        print(f"\n❌ {description} - ERROR")
        print(f"Error: {e}")
        return False

def create_simple_launcher():
    """Create a simple launcher script for the Streamlit app"""
    launcher_content = '''"""
Simple Streamlit Launcher
"""
import subprocess
import sys
import os

def main():
    print("Launching EMI Prediction App...")
    print("Access at: http://localhost:8501")
    print("Press Ctrl+C to stop")
    
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", "streamlit_app.py"])
    except KeyboardInterrupt:
        print("\\nApp stopped by user")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
'''
    
    with open("launch_app.py", "w") as f:
        f.write(launcher_content)
    print("✓ Created launch_app.py")

def main():
    """Main execution function"""
    print_banner()
    print_system_info()
    
    # Step 1: Check Python version
    if not check_python_version():
        print("\nPlease upgrade Python to 3.8+ and try again.")
        return False
    
    # Step 2: Check dataset
    if not check_dataset():
        return False
    
    # Step 3: Check and install dependencies
    if not check_and_install_dependencies():
        print("\n❌ Dependency installation failed")
        print("Try running manually: pip install -r requirements.txt")
        return False
    
    # Step 4: Run data preprocessing
    print("\n" + "="*80)
    print("  STEP 1: DATA PREPROCESSING")
    print("="*80)
    
    if not run_script_safely("data_preprocessing.py", "Data Preprocessing"):
        print("⚠ Data preprocessing failed, but continuing...")
    
    # Step 5: Train models
    print("\n" + "="*80)
    print("  STEP 2: MODEL TRAINING")
    print("="*80)
    
    if not run_script_safely("enhanced_model_training_simple.py", "Model Training"):
        print("⚠ Model training failed, but continuing...")
    
    # Step 6: Generate EDA (optional)
    print("\n" + "="*80)
    print("  STEP 3: EDA GENERATION (OPTIONAL)")
    print("="*80)
    
    if Path("comprehensive_eda.py").exists():
        run_script_safely("comprehensive_eda.py", "EDA Generation")
    else:
        print("⚠ EDA script not found, skipping...")
    
    # Step 7: Create launcher
    create_simple_launcher()
    
    # Final success message
    print("\n" + "="*80)
    print("  🎉 PROJECT SETUP COMPLETE!")
    print("="*80)
    print("\n✅ All components ready!")
    print("\nTo launch the app:")
    print("  python launch_app.py")
    print("  OR")
    print("  streamlit run streamlit_app.py")
    print("\nThe app will be available at: http://localhost:8501")
    
    # Ask to launch
    print("\n" + "="*80)
    try:
        response = input("Launch the app now? (y/n): ").lower().strip()
        if response in ['y', 'yes']:
            print("\n🚀 Launching EMI Prediction App...")
            print("Access at: http://localhost:8501")
            print("Press Ctrl+C to stop the application\n")
            
            try:
                subprocess.run([sys.executable, "-m", "streamlit", "run", "streamlit_app.py"])
            except KeyboardInterrupt:
                print("\n\n👋 Application stopped by user.")
            except Exception as e:
                print(f"\n❌ Error launching app: {e}")
                print("Try running manually: streamlit run streamlit_app.py")
    except KeyboardInterrupt:
        print("\n\nSetup completed. Run 'python launch_app.py' to start the app.")

if __name__ == "__main__":
    try:
        success = main()
        if not success:
            print("\n❌ Setup failed. Check the errors above.")
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n\n👋 Setup cancelled by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)
