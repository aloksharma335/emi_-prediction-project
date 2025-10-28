# 🚀 EMIPredict AI - Code Repository

## 📋 Important Note

This repository contains **only the source code** for the EMIPredict AI project. The large files (datasets, trained models, and artifacts) have been excluded to keep the repository size manageable.

## 🎯 What's Included

✅ **All Python source code**
- `streamlit_app.py` - Main application
- `data_preprocessing.py` - Data cleaning and feature engineering
- `comprehensive_eda.py` - Exploratory data analysis
- `enhanced_model_training.py` - Model training scripts
- Configuration files and documentation

❌ **Not Included (Generated Files)**
- `emi_prediction_dataset.csv` - Original dataset (400K records)
- `financial_data_cleaned.csv` - Cleaned dataset
- `models/artifacts/` - Trained model files
- `mlruns/` - MLflow experiment tracking
- `eda_outputs/` - EDA visualizations

## 🛠️ Setup Instructions

### Step 1: Clone Repository
```bash
git clone https://github.com/rranjanr/EMIprediction.git
cd EMIprediction
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Add Dataset
You need to have the `emi_prediction_dataset.csv` file in the repository root. If you don't have it:
- Place your dataset file in the repository root
- Or download it from the original source
- The file should be ~72MB with 400,800 records

### Step 4: Run Data Preprocessing
```bash
python data_preprocessing.py
```
This will generate:
- `financial_data_cleaned.csv` - Cleaned and engineered data

### Step 5: Train Models
```bash
python enhanced_model_training.py
```
This will:
- Train 5 classification models
- Train 5 regression models
- Generate model summaries
- Save models to `models/artifacts/`

### Step 6: Generate EDA (Optional)
```bash
python comprehensive_eda.py
```
This creates visualization files in `eda_outputs/`

### Step 7: Launch Application
```bash
streamlit run streamlit_app.py
```
Access at: `http://localhost:8501`

## 📊 Quick Start (All Steps at Once)

```bash
# Install dependencies
pip install -r requirements.txt

# Run complete pipeline
python run_complete_pipeline.py
```

## 📁 Repository Structure

```
EMIprediction/
├── streamlit_app.py              # Main Streamlit application
├── data_preprocessing.py         # Data preprocessing pipeline
├── comprehensive_eda.py          # EDA analysis
├── enhanced_model_training.py    # Model training
├── run_complete_pipeline.py      # Automation script
├── requirements.txt               # Dependencies
├── .streamlit/
│   └── config.toml              # Streamlit config
├── models/                       # Model scripts (not trained models)
├── README.md                     # Main documentation
├── DEPLOYMENT_GUIDE.md           # Deployment instructions
└── PROJECT_SUMMARY.md            # Project summary
```

## 🎯 What You'll Get After Setup

After running the setup, you'll have:

1. **Cleaned Dataset**: `financial_data_cleaned.csv`
2. **Trained Models**: In `models/artifacts/` directory
3. **EDA Visualizations**: In `eda_outputs/` directory
4. **MLflow Tracking**: Experiment tracking database
5. **Working Application**: Fully functional Streamlit app

## 🔧 Alternative: Download Pre-trained Models

If you want to skip model training, you can:

1. **Download models separately** from a cloud storage location
2. **Place them in** `models/artifacts/` directory
3. **Run only the application**: `streamlit run streamlit_app.py`

## 📝 Notes

- **Dataset Required**: You need the original `emi_prediction_dataset.csv` file
- **Training Time**: Model training takes ~15-30 minutes
- **Storage**: Generated files require ~300MB of disk space
- **MLflow UI**: View experiments at `http://localhost:5000` after training

## 🌐 For Streamlit Cloud Deployment

When deploying to Streamlit Cloud:

1. Upload the dataset file to your repository or external storage
2. Modify the code to download the dataset on startup
3. Or use `sample_data.csv` with fewer records for quick testing

## 💡 Tips

- Use the dataset file from your original training
- Models are regenerated each time you run training
- Keep the `financial_data_cleaned.csv` locally for faster subsequent runs
- Use `git-lfs` if you want to include large files in the repository

## 🆘 Support

If you encounter issues:
1. Check `README.md` for general instructions
2. Check `DEPLOYMENT_GUIDE.md` for deployment help
3. Ensure all dependencies are installed: `pip install -r requirements.txt`
4. Verify the dataset file exists and is in the correct location

---

**Repository Status**: Code-only (excludes large generated files)  
**Required Files**: `emi_prediction_dataset.csv` (must be added separately)  
**Setup Time**: ~30-45 minutes (includes model training)  
**Platform**: Streamlit Cloud ready

