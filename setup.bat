@echo off
echo ================================================
echo   EMI PREDICTION PROJECT - WINDOWS SETUP
echo ================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8+ from https://python.org
    pause
    exit /b 1
)

echo Python found!

REM Check if dataset exists
if not exist "emi_prediction_dataset.csv" (
    echo ERROR: Dataset file not found!
    echo Please place 'emi_prediction_dataset.csv' in this folder.
    pause
    exit /b 1
)

echo Dataset found!

REM Run the setup
echo.
echo Running setup...
python setup.py

pause
