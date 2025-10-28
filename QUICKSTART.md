# 🚀 EMIPredict AI - Quick Start Guide

## ⚡ **Super Simple Setup - Just 2 Steps!**

### **Step 1: Add Your Dataset**
Place `emi_prediction_dataset.csv` in this folder (the project folder)

### **Step 2: Run the Pipeline**
```bash
python run_pipeline.py
```

**That's it!** The pipeline will:
- ✅ Check if the dataset file exists
- ✅ Install any missing dependencies
- ✅ Clean and preprocess the data
- ✅ Train 10 machine learning models (5 classification + 5 regression)
- ✅ Generate model summaries
- ✅ Launch the Streamlit app automatically

---

## 📋 **What Happens Automatically**

1. **Data Preprocessing** (~2-5 minutes)
   - Loads 400,800 records
   - Creates advanced financial features
   - Handles missing values
   - Saves cleaned data

2. **Model Training** (~15-30 minutes)
   - Trains 5 classification models (EMI eligibility)
   - Trains 5 regression models (EMI amount)
   - Best models: XGBoost (94% accuracy, 96% R²)
   - Saves all models to `models/artifacts/`

3. **Application Launch** (automatic)
   - Opens Streamlit web app
   - Access at: http://localhost:8501
   - Full-featured application ready to use!

---

## 🎯 **Usage After Setup**

Once the pipeline completes, you can run the app anytime:

```bash
streamlit run streamlit_app.py
```

Or if running manually:
```bash
# 1. Run data preprocessing (if not already done)
python data_preprocessing.py

# 2. Train models
python enhanced_model_training_simple.py

# 3. Launch app
streamlit run streamlit_app.py
```

---

## 🔍 **Before Running - Check Setup**

Want to verify everything is ready?

```bash
python check_setup.py
```

This will tell you:
- ✓ If the dataset file is present
- ✓ If dependencies are installed
- ✓ If models are trained
- ⚠ What's missing

---

## 📁 **Required Files**

### **Must Have (Manual):**
- `emi_prediction_dataset.csv` - Original dataset (~72MB, 400K records)
  - Download from your original source
  - Or use your own financial dataset with similar structure

### **Auto-Generated (by pipeline):**
- `financial_data_cleaned.csv` - Cleaned data (created by data_preprocessing.py)
- `models/artifacts/` - Trained models (created by training script)
- `models/*.csv` - Model summaries (created by training script)

---

## 🛠️ **System Requirements**

- **Python**: 3.11 or higher
- **Disk Space**: ~500MB for data and models
- **RAM**: 8GB recommended (will work with 4GB)
- **Time**: ~30-45 minutes for complete pipeline

---

## 🌐 **Platform Support**

### **Windows** ✅
Works perfectly! Tested on Windows 10/11

### **Mac** ✅
Works perfectly! No special setup needed

### **Linux** ✅
Works perfectly! Standard Python setup

---

## ⚠️ **Troubleshooting**

### **Error: "Dataset file not found"**
- Make sure `emi_prediction_dataset.csv` is in the project folder
- Check the filename is exactly correct (case-sensitive)

### **Error: "Module not found"**
- Run: `pip install -r requirements.txt`

### **Training takes too long**
- The simplified training script uses 50,000 samples by default
- Edit `enhanced_model_training_simple.py` line 143 to change sample size
- For full dataset: set `sample_size = None`

### **Permission Errors**
- Run Python as administrator (Windows)
- Check folder permissions
- Use the simplified training script (no MLflow)

---

## 📊 **Project Features**

### **Machine Learning Models:**
- Classification: Logistic Regression, Random Forest, XGBoost, Gradient Boosting, Decision Tree
- Regression: Linear, Random Forest, XGBoost, Gradient Boosting, Ridge
- Best Performance: 94% accuracy, 96% R² score

### **Streamlit Application:**
- 🏠 Home page with project overview
- 📊 Data exploration with interactive charts
- 🔮 Real-time EMI prediction
- 🏆 Model performance comparison
- ℹ️ Comprehensive documentation

---

## 💡 **Tips**

1. **First Time**: Run `python run_pipeline.py` - it does everything
2. **Quick Test**: Use `python check_setup.py` to verify setup
3. **Subsequent Runs**: Just `streamlit run streamlit_app.py`
4. **Model Retraining**: Run `python enhanced_model_training_simple.py` again

---

## 🎓 **Project Structure**

```
emi predict/
├── emi_prediction_dataset.csv    ← PLACE YOUR DATASET HERE
├── run_pipeline.py              ← RUN THIS FIRST TIME
├── check_setup.py               ← CHECK IF READY
├── streamlit_app.py             ← MAIN APPLICATION
├── data_preprocessing.py        ← DATA PROCESSING
├── enhanced_model_training_simple.py  ← MODEL TRAINING
└── models/                      ← TRAINED MODELS (auto-generated)
```

---

## ✨ **Ready to Start?**

```bash
python run_pipeline.py
```

**Enjoy your EMI prediction platform!** 🎉

