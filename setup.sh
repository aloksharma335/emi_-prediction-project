#!/bin/bash

echo "================================================"
echo "  EMI PREDICTION PROJECT - MAC/LINUX SETUP"
echo "================================================"
echo

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python 3 is not installed"
    echo "Please install Python 3.8+ from https://python.org"
    exit 1
fi

echo "Python found!"

# Check if dataset exists
if [ ! -f "emi_prediction_dataset.csv" ]; then
    echo "ERROR: Dataset file not found!"
    echo "Please place 'emi_prediction_dataset.csv' in this folder."
    exit 1
fi

echo "Dataset found!"

# Run the setup
echo
echo "Running setup..."
python3 setup.py
