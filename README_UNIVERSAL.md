# EMI Prediction Project - Universal Compatibility

## 🚀 Quick Start (Works on ANY System)

### Option 1: Super Simple (Recommended)
```bash
# 1. Place your CSV file in this folder
# 2. Run this command:
python setup.py
```
**That's it!** The app will launch automatically.

### Option 2: Step by Step
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the complete pipeline
python universal_runner.py

# 3. Launch the app
streamlit run streamlit_app.py
```

## 📋 Requirements

- **Python 3.8+** (any version)
- **Any OS**: Windows, Mac, Linux
- **Dataset**: `emi_prediction_dataset.csv` (place in project folder)

## 🔧 What This Project Does

1. **Data Processing**: Cleans and prepares your financial data
2. **Model Training**: Trains 5 classification + 5 regression models
3. **Web App**: Interactive Streamlit application for predictions
4. **Universal**: Works on any system without configuration

## 📁 Project Structure

```
emi-predict/
├── setup.py                    ← RUN THIS FIRST!
├── universal_runner.py         ← Complete pipeline
├── streamlit_app.py           ← Main web application
├── data_preprocessing.py       ← Data cleaning
├── enhanced_model_training_simple.py ← Model training
├── requirements.txt           ← Dependencies
├── emi_prediction_dataset.csv ← YOUR DATA (required)
└── models/                    ← Generated models
```

## 🎯 Features

- **Real-time EMI Prediction**: Get instant loan eligibility
- **Multiple Models**: 5 classification + 5 regression models
- **Interactive Dashboard**: Beautiful Streamlit interface
- **Cross-Platform**: Works everywhere
- **No Configuration**: Just run and go!

## 🛠️ Troubleshooting

### Common Issues:

1. **"Dataset not found"**
   - Make sure `emi_prediction_dataset.csv` is in the project folder

2. **"Module not found"**
   - Run: `pip install -r requirements.txt`

3. **"Permission denied"**
   - Use the simplified training script (no MLflow)

4. **"App won't start"**
   - Try: `streamlit run streamlit_app.py`

### Still Having Issues?

Run the universal runner:
```bash
python universal_runner.py
```

This script handles ALL compatibility issues automatically.

## 📊 What You Get

- **Classification Models**: Predict EMI eligibility (Eligible/High Risk/Not Eligible)
- **Regression Models**: Predict maximum EMI amount
- **Interactive Web App**: Real-time predictions
- **Model Performance**: Accuracy metrics and comparisons
- **Data Explorer**: Visualize your data

## 🌐 Access the App

After running setup, the app will be available at:
**http://localhost:8501**

## 📞 Support

If you encounter any issues:
1. Check that Python 3.8+ is installed
2. Ensure the CSV file is in the correct location
3. Try running `python universal_runner.py`
4. Check the troubleshooting section above

---

**Made to work on ANY system!** 🎉
