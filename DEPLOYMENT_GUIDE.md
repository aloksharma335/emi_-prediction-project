# 🚀 EMIPredict AI - Deployment Guide

This guide provides step-by-step instructions for deploying the EMIPredict AI application to Streamlit Cloud.

## 📋 Prerequisites

- GitHub account
- Streamlit Cloud account (free at [share.streamlit.io](https://share.streamlit.io))
- Git installed on your local machine
- Project files ready for deployment

## 🔧 Pre-Deployment Checklist

### 1. Prepare Your Repository

Ensure your project has the following structure:
```
emi-predict/
├── streamlit_app.py          # Main application file
├── requirements.txt          # Python dependencies
├── data_preprocessing.py     # Data preprocessing script
├── enhanced_model_training.py # Model training script
├── comprehensive_eda.py      # EDA script
├── README.md                 # Documentation
├── .streamlit/
│   └── config.toml          # Streamlit configuration
├── models/
│   └── artifacts/           # Pre-trained models
└── financial_data_cleaned.csv # Cleaned dataset
```

### 2. Verify Requirements

Check that `requirements.txt` contains all necessary packages:
```text
mlflow==2.8.0
streamlit==1.29.0
scikit-learn==1.3.0
pandas==2.1.0
numpy==1.24.3
xgboost==2.0.0
protobuf>=3.20,<5.0.0
opentelemetry-proto==1.20.0
plotly==5.17.0
matplotlib==3.8.0
seaborn==0.13.0
joblib==1.3.2
```

### 3. Prepare Models

Before deployment, train your models locally:
```bash
python data_preprocessing.py
python enhanced_model_training.py
```

This creates:
- `financial_data_cleaned.csv`
- `models/artifacts/` with trained models
- Model summary CSV files

## 📤 GitHub Setup

### Step 1: Create a GitHub Repository

1. Go to [github.com](https://github.com) and sign in
2. Click "New repository"
3. Name it: `emi-predict-ai` (or your preferred name)
4. Make it **Public** (required for free Streamlit Cloud)
5. Don't initialize with README (you already have one)
6. Click "Create repository"

### Step 2: Push Your Code

```bash
# Navigate to your project directory
cd "path/to/your/project/folder"

# Initialize Git (if not already done)
git init

# Add all files
git add .

# Create .gitignore to exclude large files
echo "__pycache__/" > .gitignore
echo "*.pyc" >> .gitignore
echo "mlflow.db" >> .gitignore
echo "mlruns/" >> .gitignore
echo "eda_outputs/" >> .gitignore

# Commit changes
git commit -m "Initial commit - EMIPredict AI application"

# Add remote repository
git remote add origin https://github.com/YOUR_USERNAME/emi-predict-ai.git

# Push to GitHub
git push -u origin main
```

**Note**: If your default branch is `master` instead of `main`, use:
```bash
git branch -M main
git push -u origin main
```

## 🌐 Streamlit Cloud Deployment

### Step 1: Access Streamlit Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Click "Sign in with GitHub"
3. Authorize Streamlit to access your GitHub account

### Step 2: Create New App

1. Click "New app" button
2. Select your repository: `YOUR_USERNAME/emi-predict-ai`
3. Branch: `main`
4. Main file path: `streamlit_app.py`
5. App URL: Choose a custom URL (e.g., `emi-predict-ai`)

### Step 3: Advanced Settings (Optional)

Click "Advanced settings" to configure:

**Python version**: 3.11

**Secrets** (if needed): Add any API keys or sensitive data here

Example:
```toml
[secrets]
API_KEY = "your_api_key_here"
```

### Step 4: Deploy!

1. Click "Deploy!"
2. Wait for deployment (5-10 minutes)
3. Monitor build logs for any errors

## 📦 Handling Large Files

If your dataset or models are too large for GitHub (>100MB):

### Option 1: Git LFS (Large File Storage)

```bash
# Install Git LFS
git lfs install

# Track large files
git lfs track "*.csv"
git lfs track "*.joblib"
git lfs track "models/**"

# Add .gitattributes
git add .gitattributes

# Commit and push
git add .
git commit -m "Add large files with Git LFS"
git push
```

### Option 2: Use External Storage

1. Upload large files to Google Drive, Dropbox, or AWS S3
2. Modify your code to download files on startup:

```python
import streamlit as st
import requests
from pathlib import Path

@st.cache_data
def download_large_file(url, destination):
    """Download large file from external storage"""
    if not Path(destination).exists():
        response = requests.get(url, stream=True)
        with open(destination, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
    return destination

# In your app
dataset_url = "https://your-storage-url/financial_data_cleaned.csv"
download_large_file(dataset_url, "financial_data_cleaned.csv")
```

### Option 3: Sample Dataset

For deployment, use a smaller sample:

```python
# In data_preprocessing.py
df = pd.read_csv("emi_prediction_dataset.csv", nrows=10000)  # Only 10K rows
```

## 🔍 Troubleshooting

### Common Issues and Solutions

#### 1. Deployment Fails with "Module Not Found"

**Solution**: Ensure all packages are in `requirements.txt` with correct versions

```bash
pip freeze > requirements.txt
```

#### 2. App Exceeds Memory Limit

**Solution**: 
- Use data sampling in production
- Optimize data loading with `@st.cache_data`
- Reduce model ensemble size

```python
@st.cache_data
def load_dataset():
    return pd.read_csv("financial_data_cleaned.csv", nrows=50000)
```

#### 3. Models Not Found

**Solution**: Ensure models are committed to Git

```bash
git add models/
git commit -m "Add trained models"
git push
```

#### 4. Slow Loading Times

**Solution**: Add loading indicators

```python
with st.spinner("Loading models..."):
    models = load_best_models()
st.success("Models loaded!")
```

#### 5. Git Push Fails (File Too Large)

**Solution**: Use Git LFS or reduce file size

```bash
# Remove large file from Git history
git filter-branch --force --index-filter \
  "git rm --cached --ignore-unmatch large_file.csv" \
  --prune-empty --tag-name-filter cat -- --all
```

## 🔧 Configuration for Production

### 1. Optimize Streamlit Config

`.streamlit/config.toml`:
```toml
[theme]
primaryColor = "#1f77b4"
backgroundColor = "#ffffff"
secondaryBackgroundColor = "#f0f2f6"
textColor = "#262730"

[server]
headless = true
maxUploadSize = 200
enableCORS = false
enableXsrfProtection = true

[browser]
gatherUsageStats = false
```

### 2. Add Health Check

Create `health_check.py`:
```python
def check_health():
    """Check if all components are working"""
    checks = {
        "data": Path("financial_data_cleaned.csv").exists(),
        "models": Path("models/artifacts").exists(),
        "config": Path(".streamlit/config.toml").exists()
    }
    return all(checks.values()), checks
```

### 3. Add Error Handling

```python
try:
    df = load_dataset()
except Exception as e:
    st.error(f"Failed to load dataset: {e}")
    st.stop()
```

## 📊 Post-Deployment

### 1. Test Your App

Visit your app URL and verify:
- ✅ All pages load correctly
- ✅ Predictions work
- ✅ Visualizations display
- ✅ No errors in console

### 2. Monitor Performance

Streamlit Cloud provides:
- Usage analytics
- Error logs
- Resource utilization

Access via your app dashboard at share.streamlit.io

### 3. Update Your App

To update after deployment:
```bash
# Make changes to your code
git add .
git commit -m "Update: description of changes"
git push

# Streamlit Cloud automatically rebuilds!
```

### 4. Share Your App

Get your app URL from Streamlit Cloud:
```
https://share.streamlit.io/YOUR_USERNAME/emi-predict-ai/main/streamlit_app.py
```

Or custom URL:
```
https://emi-predict-ai.streamlit.app
```

## 🔐 Security Best Practices

1. **Never commit sensitive data**
   - API keys
   - Database credentials
   - Personal information

2. **Use Streamlit Secrets** for sensitive config
   ```python
   import streamlit as st
   api_key = st.secrets["API_KEY"]
   ```

3. **Validate user inputs**
   ```python
   if age < 18 or age > 100:
       st.error("Invalid age")
       st.stop()
   ```

4. **Implement rate limiting** (if using external APIs)

## 📱 Alternative Deployment Options

### Heroku
```bash
# Create Procfile
echo "web: streamlit run streamlit_app.py --server.port=$PORT" > Procfile

# Deploy
heroku create emi-predict-ai
git push heroku main
```

### AWS EC2
```bash
# On EC2 instance
sudo apt update
sudo apt install python3-pip
pip3 install -r requirements.txt
streamlit run streamlit_app.py --server.port 80
```

### Docker
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "streamlit_app.py"]
```

## 📞 Support & Resources

- **Streamlit Docs**: [docs.streamlit.io](https://docs.streamlit.io)
- **Streamlit Community**: [discuss.streamlit.io](https://discuss.streamlit.io)
- **GitHub Issues**: Create an issue in your repository
- **MLflow Docs**: [mlflow.org/docs](https://mlflow.org/docs)

## ✅ Deployment Checklist

- [ ] Code pushed to GitHub
- [ ] All dependencies in requirements.txt
- [ ] Models trained and saved
- [ ] .gitignore configured
- [ ] README.md updated
- [ ] Streamlit config added
- [ ] App tested locally
- [ ] Streamlit Cloud account created
- [ ] App deployed successfully
- [ ] All features tested on deployed app
- [ ] Performance monitored
- [ ] Documentation updated

---

**Congratulations!** 🎉 Your EMIPredict AI application is now deployed and accessible worldwide!

For questions or issues, refer to the main README.md or create an issue in the repository.

