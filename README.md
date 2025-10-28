# 💰 EMIPredict AI - Intelligent Financial Risk Assessment Platform

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.29.0-red.svg)](https://streamlit.io)
[![MLflow](https://img.shields.io/badge/MLflow-2.8.0-blue.svg)](https://mlflow.org)
[![License](https://img.shields.io/badge/License-Educational-green.svg)]()

## 📋 Project Overview

EMIPredict AI is a comprehensive financial risk assessment platform that integrates machine learning models with MLflow experiment tracking to create an interactive web application for EMI (Equated Monthly Installment) prediction. The platform delivers dual ML problem solving: **Classification** (EMI eligibility) and **Regression** (maximum EMI amount).

### 🎯 Problem Statement

Nowadays, people struggle to pay EMI due to poor financial planning and inadequate risk assessment. This project solves this critical issue by providing data-driven insights for better loan decisions.

## 🌟 Key Features

- **400,000+ Financial Records**: Trained on extensive realistic financial data
- **22 Input Features**: Comprehensive demographic and financial variables
- **10+ ML Models**: Multiple algorithms trained and compared
- **Dual Prediction System**:
  - Classification: EMI Eligibility (Eligible, High_Risk, Not_Eligible)
  - Regression: Maximum Monthly EMI Amount (₹500 - ₹91,000)
- **MLflow Integration**: Complete experiment tracking and model registry
- **Interactive Web App**: Multi-page Streamlit application
- **Real-time Predictions**: Instant EMI assessments
- **Advanced Feature Engineering**: 15+ derived financial ratios

## 📊 Dataset Information

### EMI Scenarios (80,000 records each):
1. **E-commerce Shopping EMI**: ₹10K-200K, 3-24 months
2. **Home Appliances EMI**: ₹20K-300K, 6-36 months
3. **Vehicle EMI**: ₹80K-1500K, 12-84 months
4. **Personal Loan EMI**: ₹50K-1000K, 12-60 months
5. **Education EMI**: ₹50K-500K, 6-48 months

### Input Features (22 variables):
- **Demographics**: age, gender, marital_status, education
- **Employment**: monthly_salary, employment_type, years_of_employment, company_type
- **Housing**: house_type, monthly_rent
- **Family**: family_size, dependents
- **Expenses**: school_fees, college_fees, travel_expenses, groceries_utilities, other_monthly_expenses
- **Financial**: existing_loans, current_emi_amount, credit_score, bank_balance, emergency_fund
- **Loan Details**: requested_amount, requested_tenure

### Target Variables:
1. **emi_eligibility** (Classification): Eligible / High_Risk / Not_Eligible
2. **max_monthly_emi** (Regression): Maximum affordable monthly EMI amount

## 🛠️ Technology Stack

- **Python 3.11**: Core programming language
- **Streamlit**: Interactive web application framework
- **MLflow**: Experiment tracking and model registry
- **Scikit-learn**: Machine learning algorithms
- **XGBoost**: Gradient boosting framework
- **Pandas & NumPy**: Data processing and analysis
- **Plotly**: Interactive visualizations
- **Joblib**: Model persistence

## 📦 Installation

### Prerequisites
- Python 3.11 or higher
- pip package manager

### Setup Instructions

1. **Clone the repository**
```bash
git clone <repository-url>
cd "emi predict"
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Verify installation**
```bash
python verify_setup.py
```

## 🚀 Quick Start Guide

### Step 1: Data Preprocessing
```bash
python data_preprocessing.py
```
This script:
- Loads the raw dataset (400,000 records)
- Handles missing values
- Creates advanced financial features
- Encodes categorical variables
- Saves cleaned data to `financial_data_cleaned.csv`

### Step 2: Exploratory Data Analysis (Optional)
```bash
python comprehensive_eda.py
```
Generates:
- Statistical summaries
- Distribution visualizations
- Correlation analysis
- EMI scenario comparisons
- Output saved to `eda_outputs/` directory

### Step 3: Model Training
```bash
python enhanced_model_training.py
```
Trains and evaluates:
- **5 Classification Models**: Logistic Regression, Random Forest, XGBoost, Gradient Boosting, Decision Tree
- **5 Regression Models**: Linear Regression, Random Forest, XGBoost, Gradient Boosting, Ridge
- Logs all experiments to MLflow
- Saves best models to `models/artifacts/`
- Generates performance summary reports

### Step 4: Launch Streamlit Application
```bash
streamlit run streamlit_app.py
```
Access the application at: `http://localhost:8501`

### Step 5: View MLflow Dashboard (Optional)
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Access MLflow UI at: `http://localhost:5000`

## 📱 Application Features

### 1. 🏠 Home Page
- Project overview and key metrics
- Dataset statistics
- Feature highlights

### 2. 📊 Data Exploration
- Interactive data visualizations
- Target variable analysis
- Financial feature distributions
- Demographic insights

### 3. 🔮 EMI Prediction
- Real-time eligibility prediction
- Maximum EMI amount calculation
- Financial ratio analysis
- Confidence scores
- Interactive input form

### 4. 🏆 Model Performance
- Comparison of all trained models
- Performance metrics visualization
- Best model selection
- Classification and regression results

### 5. ℹ️ About
- Project documentation
- Technology stack details
- Business applications
- Contact information

## 🤖 Machine Learning Models

### Classification Models (EMI Eligibility)
| Model | Key Metrics |
|-------|-------------|
| Logistic Regression | Baseline interpretable model |
| Random Forest | Feature importance analysis |
| XGBoost | High-performance gradient boosting |
| Gradient Boosting | Ensemble learning |
| Decision Tree | Interpretable decision rules |

**Evaluation Metrics**: Accuracy, Precision, Recall, F1-Score, ROC-AUC, Cross-validation scores

### Regression Models (Maximum EMI Amount)
| Model | Key Metrics |
|-------|-------------|
| Linear Regression | Baseline performance |
| Random Forest | Ensemble predictions |
| XGBoost | Advanced gradient boosting |
| Gradient Boosting | Non-linear relationships |
| Ridge Regression | Regularized linear model |

**Evaluation Metrics**: RMSE, MAE, R², MAPE, Cross-validation scores

## 📈 Model Selection Process

1. **Training**: All models trained on the same dataset split
2. **Evaluation**: Comprehensive metrics calculated for each model
3. **Comparison**: Performance compared using MLflow tracking
4. **Selection**: Best performing models saved for deployment
5. **Deployment**: Selected models integrated into Streamlit app

## 💼 Business Applications

### Financial Institutions
- Automate loan approval processes (80% time reduction)
- Implement risk-based pricing strategies
- Real-time eligibility assessment

### FinTech Companies
- Instant EMI eligibility checks
- Mobile app integration
- Automated risk scoring

### Banks & Credit Agencies
- Data-driven loan recommendations
- Portfolio risk management
- Regulatory compliance documentation

### Loan Officers
- AI-powered approval recommendations
- Comprehensive financial analysis
- Historical performance tracking

## 📂 Project Structure

```
emi predict/
├── data_preprocessing.py          # Enhanced data preprocessing pipeline
├── comprehensive_eda.py            # Comprehensive EDA with visualizations
├── enhanced_model_training.py     # Train all ML models with MLflow
├── streamlit_app.py               # Main Streamlit application
├── emi_prediction_dataset.csv     # Raw dataset (400K records)
├── financial_data_cleaned.csv     # Cleaned dataset (generated)
├── requirements.txt               # Python dependencies
├── README.md                      # Project documentation
├── .streamlit/
│   └── config.toml               # Streamlit configuration
├── models/
│   ├── artifacts/                # Saved models and artifacts
│   ├── classification_models_summary.csv
│   ├── regression_models_summary.csv
│   ├── best_classification_model.txt
│   └── best_regression_model.txt
├── eda_outputs/                  # EDA visualizations
└── mlflow.db                     # MLflow tracking database
```

## 🔧 Configuration

### MLflow Configuration
- **Tracking URI**: `sqlite:///mlflow.db`
- **Experiment Name**: `emi_predict_comprehensive`
- **Artifact Location**: `models/artifacts/`

### Model Training Configuration
- **Random State**: 42
- **Test Size**: 20%
- **Validation Size**: 10%
- **Cross-validation Folds**: 3

## 📊 Expected Results

### Technical Performance
- **Classification Accuracy**: >90%
- **Regression RMSE**: <₹2,000
- **Model Training Time**: ~15-30 minutes (50K samples)
- **Prediction Time**: <100ms

### Business Impact
- **Processing Time Reduction**: 80%
- **Automated Decisions**: Standardized criteria
- **Risk Assessment**: Data-driven framework
- **Scalability**: High-volume applications

## 🌐 Deployment

### Streamlit Cloud Deployment

1. **Push code to GitHub**
```bash
git init
git add .
git commit -m "Initial commit"
git remote add origin <your-repo-url>
git push -u origin main
```

2. **Deploy on Streamlit Cloud**
- Go to [share.streamlit.io](https://share.streamlit.io)
- Connect your GitHub repository
- Select `streamlit_app.py` as main file
- Click Deploy!

3. **Configuration**
- Ensure all dependencies in `requirements.txt`
- Add secrets if needed in Streamlit Cloud settings
- Monitor deployment logs for errors

### Local Production Deployment
```bash
# Run with production settings
streamlit run streamlit_app.py --server.port 8501 --server.headless true
```

## 🧪 Testing

### Verify Setup
```bash
python verify_setup.py
```

### Test Individual Components
```bash
# Test data preprocessing
python data_preprocessing.py

# Test model training
python enhanced_model_training.py

# Test Streamlit app
streamlit run streamlit_app.py
```

## 📝 Usage Examples

### Making Predictions via Python
```python
import joblib
import numpy as np

# Load models
clf_model = joblib.load('models/artifacts/classification_XGBoost/model.joblib')
reg_model = joblib.load('models/artifacts/regression_XGBoost/model.joblib')
scaler = joblib.load('models/artifacts/classification_XGBoost/scaler.joblib')

# Prepare features
features = np.array([[...]])  # Your feature values
features_scaled = scaler.transform(features)

# Predict
eligibility = clf_model.predict(features_scaled)[0]
max_emi = reg_model.predict(features_scaled)[0]

print(f"Eligibility: {eligibility}")
print(f"Max EMI: ₹{max_emi:,.2f}")
```

## 🤝 Contributing

This is an educational project. For improvements or bug fixes:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

This project is for educational purposes only.

## 📧 Contact & Support

For questions, feedback, or support:
- Create an issue in the repository
- Contact the development team
- Check documentation in the `/docs` folder

## 🙏 Acknowledgments

- Dataset: Custom generated financial records
- ML Libraries: Scikit-learn, XGBoost
- Visualization: Plotly, Seaborn, Matplotlib
- Web Framework: Streamlit
- Experiment Tracking: MLflow

## 📚 Documentation

For detailed documentation, see:
- `data_preprocessing.py` - Data preprocessing pipeline
- `comprehensive_eda.py` - EDA analysis
- `enhanced_model_training.py` - Model training guide
- `streamlit_app.py` - Application features

## 🚀 Future Enhancements

- [ ] Add more ML models (Neural Networks, SVM)
- [ ] Implement model retraining pipeline
- [ ] Add A/B testing framework
- [ ] Create REST API for predictions
- [ ] Add user authentication
- [ ] Implement CRUD operations
- [ ] Add batch prediction capability
- [ ] Create mobile application

---

**Version**: 1.0.0  
**Last Updated**: 2024  
**Status**: Production Ready

🌟 **Star this repository if you find it helpful!**

