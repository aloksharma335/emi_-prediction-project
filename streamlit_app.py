"""
EMIPredict AI - Comprehensive Multi-Page Streamlit Application
Intelligent Financial Risk Assessment Platform
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
from pathlib import Path
import sys

# Try to import MLflow, but don't fail if it's not available
try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    st.warning("MLflow not available - some features will be limited")

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

# Page configuration
st.set_page_config(
    page_title="EMIPredict AI",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 20px;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #666;
        text-align: center;
        padding: 10px;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        padding: 10px;
        border-radius: 5px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'page' not in st.session_state:
    st.session_state.page = 'Home'

# Load models function
@st.cache_resource
def load_best_models():
    """Load the best performing models"""
    models_dir = Path("models/artifacts")
    
    try:
        # Try to load best classification model
        with open("models/best_classification_model.txt", 'r') as f:
            best_clf_name = f.readline().split(": ")[1].strip()
        clf_dir = models_dir / f"classification_{best_clf_name}"
        clf_model = joblib.load(clf_dir / "model.joblib")
        clf_scaler = joblib.load(clf_dir / "scaler.joblib")
        clf_encoder = joblib.load(clf_dir / "label_encoder.joblib")
    except:
        clf_model, clf_scaler, clf_encoder = None, None, None
    
    try:
        # Try to load best regression model
        with open("models/best_regression_model.txt", 'r') as f:
            best_reg_name = f.readline().split(": ")[1].strip()
        reg_dir = models_dir / f"regression_{best_reg_name}"
        reg_model = joblib.load(reg_dir / "model.joblib")
        reg_scaler = joblib.load(reg_dir / "scaler.joblib")
    except:
        reg_model, reg_scaler = None, None
    
    return clf_model, clf_scaler, clf_encoder, reg_model, reg_scaler

# Load data function
@st.cache_data
def load_dataset():
    """Load the cleaned dataset"""
    try:
        df = pd.read_csv("financial_data_cleaned.csv", low_memory=False)
        return df
    except:
        return None

# ==================== PAGE 1: HOME ====================
def page_home():
    """Home page with project overview"""
    st.markdown('<div class="main-header">💰 EMIPredict AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Intelligent Financial Risk Assessment Platform</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### 🎯 Classification")
        st.info("Predict EMI eligibility status: Eligible, Not Eligible, or High Risk")
        st.metric("Target Classes", "3")
    
    with col2:
        st.markdown("### 📊 Regression")
        st.info("Calculate maximum monthly EMI amount based on financial capacity")
        st.metric("Prediction Range", "₹500 - ₹91,000")
    
    with col3:
        st.markdown("### 🤖 ML Models")
        st.info("Multiple algorithms trained and compared for best performance")
        st.metric("Models Trained", "10+")
    
    st.markdown("---")
    
    # Key Features
    st.markdown("## 🌟 Key Features")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 📈 Advanced Analytics
        - Real-time EMI eligibility assessment
        - Maximum EMI amount prediction
        - Financial ratio analysis
        - Risk scoring and profiling
        
        ### 🔬 ML-Powered Insights
        - Multiple model comparison
        - Feature importance analysis
        - Cross-validation scores
        - Performance metrics tracking
        """)
    
    with col2:
        st.markdown("""
        ### 💼 Business Applications
        - Automated loan approval
        - Risk-based pricing
        - Portfolio management
        - Regulatory compliance
        
        ### 📊 Data Processing
        - 400,000+ financial records
        - 22 input features
        - Advanced feature engineering
        - Comprehensive data validation
        """)
    
    st.markdown("---")
    
    # Dataset Overview
    st.markdown("## 📊 Dataset Overview")
    df = load_dataset()
    if df is not None:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Records", f"{len(df):,}")
        col2.metric("Total Features", len(df.columns))
        col3.metric("EMI Scenarios", df['emi_scenario'].nunique() if 'emi_scenario' in df.columns else "N/A")
        
        if 'emi_eligibility' in df.columns:
            eligible_pct = (df['emi_eligibility'] == 'Eligible').sum() / len(df) * 100
            col4.metric("Eligible Rate", f"{eligible_pct:.1f}%")
    
    st.markdown("---")
    st.info("👈 Use the sidebar to navigate to different sections of the application")

# ==================== PAGE 2: DATA EXPLORATION ====================
def page_data_exploration():
    """Data exploration and visualization page"""
    st.markdown("# 📊 Data Exploration & Analysis")
    st.markdown("Explore the financial dataset with interactive visualizations")
    
    df = load_dataset()
    if df is None:
        st.error("Dataset not found. Please run data preprocessing first.")
        return
    
    tab1, tab2, tab3, tab4 = st.tabs(["📈 Overview", "🎯 Target Analysis", "💰 Financial Features", "👥 Demographics"])
    
    with tab1:
        st.markdown("### Dataset Overview")
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Records", f"{len(df):,}")
        col2.metric("Total Features", len(df.columns))
        col3.metric("Memory Usage", f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        st.markdown("### Sample Data")
        st.dataframe(df.head(100), use_container_width=True, height=400)
        
        st.markdown("### Statistical Summary")
        st.dataframe(df.describe(), use_container_width=True)
    
    with tab2:
        st.markdown("### Target Variable Analysis")
        
        if 'emi_eligibility' in df.columns:
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### EMI Eligibility Distribution")
                eligibility_counts = df['emi_eligibility'].value_counts()
                fig = px.pie(values=eligibility_counts.values, names=eligibility_counts.index,
                           title="EMI Eligibility Distribution", hole=0.4,
                           color_discrete_sequence=px.colors.qualitative.Set3)
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.markdown("#### Eligibility Statistics")
                st.dataframe(eligibility_counts.to_frame('Count'), use_container_width=True)
                
        if 'max_monthly_emi' in df.columns:
            st.markdown("#### Max Monthly EMI Distribution")
            fig = px.histogram(df, x='max_monthly_emi', nbins=50,
                             title="Distribution of Maximum Monthly EMI",
                             labels={'max_monthly_emi': 'Max Monthly EMI (₹)'},
                             color_discrete_sequence=['#1f77b4'])
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
            
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Mean EMI", f"₹{df['max_monthly_emi'].mean():,.0f}")
            col2.metric("Median EMI", f"₹{df['max_monthly_emi'].median():,.0f}")
            col3.metric("Min EMI", f"₹{df['max_monthly_emi'].min():,.0f}")
            col4.metric("Max EMI", f"₹{df['max_monthly_emi'].max():,.0f}")
    
    with tab3:
        st.markdown("### Financial Features Analysis")
        
        financial_features = ['monthly_salary', 'credit_score', 'bank_balance', 
                             'current_emi_amount', 'requested_amount']
        
        selected_feature = st.selectbox("Select Feature to Analyze", financial_features)
        
        if selected_feature in df.columns:
            col1, col2 = st.columns(2)
            
            with col1:
                fig = px.histogram(df, x=selected_feature, nbins=50,
                                 title=f"Distribution of {selected_feature.replace('_', ' ').title()}",
                                 color_discrete_sequence=['#2ca02c'])
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                fig = px.box(df, y=selected_feature,
                           title=f"Box Plot - {selected_feature.replace('_', ' ').title()}",
                           color_discrete_sequence=['#ff7f0e'])
                st.plotly_chart(fig, use_container_width=True)
            
            # Statistics
            col1, col2, col3, col4 = st.columns(4)
            data = pd.to_numeric(df[selected_feature], errors='coerce')
            col1.metric("Mean", f"₹{data.mean():,.0f}")
            col2.metric("Median", f"₹{data.median():,.0f}")
            col3.metric("Std Dev", f"₹{data.std():,.0f}")
            col4.metric("Range", f"₹{data.max() - data.min():,.0f}")
    
    with tab4:
        st.markdown("### Demographic Analysis")
        
        demographic_features = ['gender', 'marital_status', 'education', 
                               'employment_type', 'house_type']
        
        for feature in demographic_features:
            if feature in df.columns:
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    counts = df[feature].value_counts()
                    fig = px.bar(x=counts.index, y=counts.values,
                               title=f"{feature.replace('_', ' ').title()} Distribution",
                               labels={'x': feature.replace('_', ' ').title(), 'y': 'Count'},
                               color=counts.values,
                               color_continuous_scale='viridis')
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    st.markdown(f"#### {feature.replace('_', ' ').title()} Counts")
                    st.dataframe(counts.to_frame('Count'), use_container_width=True, height=300)

# ==================== PAGE 3: EMI PREDICTION ====================
def page_prediction():
    """EMI prediction page"""
    st.markdown("# 🔮 EMI Prediction")
    st.markdown("Get real-time EMI eligibility and amount predictions")
    
    # Load models
    clf_model, clf_scaler, clf_encoder, reg_model, reg_scaler = load_best_models()
    
    if clf_model is None or reg_model is None:
        st.error("⚠️ Models not found. Please train models first using enhanced_model_training.py")
        return
    
    st.success("✅ Models loaded successfully!")
    
    st.markdown("---")
    st.markdown("### Enter Customer Financial Information")
    
    # Create input form
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("#### Personal Information")
        age = st.number_input("Age", min_value=18, max_value=100, value=35, step=1)
        monthly_salary = st.number_input("Monthly Salary (₹)", min_value=0, max_value=1000000, value=50000, step=1000)
        years_of_employment = st.number_input("Years of Employment", min_value=0.0, max_value=50.0, value=5.0, step=0.5)
        family_size = st.number_input("Family Size", min_value=1, max_value=20, value=4, step=1)
        dependents = st.number_input("Number of Dependents", min_value=0, max_value=10, value=2, step=1)
    
    with col2:
        st.markdown("#### Financial Information")
        credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=700, step=10)
        bank_balance = st.number_input("Bank Balance (₹)", min_value=0, max_value=10000000, value=100000, step=10000)
        emergency_fund = st.number_input("Emergency Fund (₹)", min_value=0, max_value=5000000, value=50000, step=5000)
        current_emi_amount = st.number_input("Current EMI Amount (₹)", min_value=0, max_value=100000, value=0, step=500)
    
    with col3:
        st.markdown("#### Monthly Expenses")
        monthly_rent = st.number_input("Monthly Rent (₹)", min_value=0, max_value=100000, value=15000, step=1000)
        school_fees = st.number_input("School Fees (₹)", min_value=0, max_value=50000, value=5000, step=500)
        college_fees = st.number_input("College Fees (₹)", min_value=0, max_value=100000, value=0, step=1000)
        travel_expenses = st.number_input("Travel Expenses (₹)", min_value=0, max_value=50000, value=3000, step=500)
        groceries_utilities = st.number_input("Groceries & Utilities (₹)", min_value=0, max_value=50000, value=10000, step=500)
        other_monthly_expenses = st.number_input("Other Expenses (₹)", min_value=0, max_value=50000, value=5000, step=500)
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Loan Details")
        requested_amount = st.number_input("Requested Loan Amount (₹)", min_value=10000, max_value=5000000, value=500000, step=10000)
    with col2:
        requested_tenure = st.number_input("Requested Tenure (months)", min_value=3, max_value=120, value=24, step=3)
    
    st.markdown("---")
    
    # Prediction button
    if st.button("🚀 Predict EMI Eligibility & Amount", type="primary"):
        # Calculate derived features
        total_monthly_expenses = (monthly_rent + school_fees + college_fees + travel_expenses + 
                                 groceries_utilities + other_monthly_expenses + current_emi_amount)
        disposable_income = max(0, monthly_salary - total_monthly_expenses)
        debt_to_income_ratio = current_emi_amount / (monthly_salary + 1)
        expense_to_income_ratio = total_monthly_expenses / (monthly_salary + 1)
        savings_rate = disposable_income / (monthly_salary + 1)
        emi_to_salary_ratio = requested_amount / (monthly_salary * requested_tenure + 1)
        emergency_fund_ratio = emergency_fund / (monthly_salary + 1)
        bank_balance_ratio = bank_balance / (requested_amount + 1)
        credit_score_normalized = (credit_score - 300) / 550
        dependents_ratio = dependents / (family_size + 1)
        per_capita_income = monthly_salary / (family_size + 1)
        monthly_emi_estimate = requested_amount / (requested_tenure + 1)
        loan_affordability = disposable_income / (monthly_emi_estimate + 1)
        employment_stability_score = years_of_employment * credit_score_normalized
        high_expense_flag = int(expense_to_income_ratio > 0.7)
        low_savings_flag = int(savings_rate < 0.1)
        existing_loan_flag = int(current_emi_amount > 0)
        
        # Create feature array (ensure it matches training features)
        # Note: This is a simplified version - in production, ensure feature order matches exactly
        features = np.array([[
            age, monthly_salary, years_of_employment, family_size, dependents,
            monthly_rent, school_fees, college_fees, travel_expenses, groceries_utilities,
            other_monthly_expenses, current_emi_amount, credit_score, bank_balance,
            emergency_fund, requested_amount, requested_tenure,
            total_monthly_expenses, disposable_income, debt_to_income_ratio,
            expense_to_income_ratio, savings_rate, emi_to_salary_ratio,
            emergency_fund_ratio, bank_balance_ratio, credit_score_normalized,
            dependents_ratio, per_capita_income, monthly_emi_estimate,
            loan_affordability, employment_stability_score,
            high_expense_flag, low_savings_flag, existing_loan_flag
        ]])
        
        # Pad or trim features to match model expectations
        expected_features = clf_scaler.n_features_in_
        if features.shape[1] < expected_features:
            features = np.pad(features, ((0, 0), (0, expected_features - features.shape[1])), 'constant')
        elif features.shape[1] > expected_features:
            features = features[:, :expected_features]
        
        try:
            # Classification prediction
            features_scaled_clf = clf_scaler.transform(features)
            eligibility_pred = clf_model.predict(features_scaled_clf)[0]
            eligibility_proba = clf_model.predict_proba(features_scaled_clf)[0] if hasattr(clf_model, 'predict_proba') else None
            eligibility_label = clf_encoder.inverse_transform([eligibility_pred])[0]
            
            # Regression prediction
            features_scaled_reg = reg_scaler.transform(features)
            emi_amount_pred = reg_model.predict(features_scaled_reg)[0]
            
            # Display results
            st.markdown("---")
            st.markdown("## 🎯 Prediction Results")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("### EMI Eligibility")
                if eligibility_label == "Eligible":
                    st.success(f"✅ **{eligibility_label}**")
                elif eligibility_label == "High_Risk":
                    st.warning(f"⚠️ **{eligibility_label.replace('_', ' ')}**")
                else:
                    st.error(f"❌ **{eligibility_label.replace('_', ' ')}**")
                
                if eligibility_proba is not None:
                    st.markdown("**Confidence Scores:**")
                    for idx, prob in enumerate(eligibility_proba):
                        label = clf_encoder.inverse_transform([idx])[0]
                        st.write(f"{label}: {prob*100:.1f}%")
            
            with col2:
                st.markdown("### Predicted Max EMI")
                st.metric("Maximum Monthly EMI", f"₹{emi_amount_pred:,.2f}")
                st.metric("Total Loan Repayment", f"₹{emi_amount_pred * requested_tenure:,.2f}")
            
            with col3:
                st.markdown("### Financial Health")
                st.metric("Disposable Income", f"₹{disposable_income:,.2f}")
                st.metric("Debt-to-Income Ratio", f"{debt_to_income_ratio*100:.1f}%")
                st.metric("Savings Rate", f"{savings_rate*100:.1f}%")
            
            # Financial ratios visualization
            st.markdown("### 📊 Financial Ratios Analysis")
            ratios_df = pd.DataFrame({
                'Metric': ['Debt-to-Income', 'Expense-to-Income', 'Savings Rate', 
                          'EMI Affordability', 'Emergency Fund Coverage'],
                'Value': [debt_to_income_ratio*100, expense_to_income_ratio*100, savings_rate*100,
                         loan_affordability*100, emergency_fund_ratio]
            })
            
            fig = px.bar(ratios_df, x='Metric', y='Value', 
                        title='Key Financial Ratios',
                        labels={'Value': 'Percentage (%)'},
                        color='Value',
                        color_continuous_scale='RdYlGn_r')
            st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"❌ Prediction failed: {str(e)}")
            st.info("Please ensure the models are trained properly and feature dimensions match.")

# ==================== PAGE 4: MODEL PERFORMANCE ====================
def page_model_performance():
    """Model performance and comparison page"""
    st.markdown("# 🏆 Model Performance & Comparison")
    st.markdown("Compare performance metrics across all trained models")
    
    models_dir = Path("models")
    
    # Classification models
    st.markdown("## 📊 Classification Models")
    clf_summary_path = models_dir / "classification_models_summary.csv"
    if clf_summary_path.exists():
        clf_df = pd.read_csv(clf_summary_path)
        
        # Display table
        st.dataframe(clf_df.style.highlight_max(axis=0, subset=['Accuracy', 'Precision', 'Recall', 'F1_Score',]),
                    use_container_width=True)
        
        # Visualization
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.bar(clf_df, x='Model', y='Accuracy',
                        title='Classification Model Accuracy Comparison',
                        color='Accuracy',
                        color_continuous_scale='Viridis')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.bar(clf_df, x='Model', y='F1_Score',
                        title='Classification Model F1-Score Comparison',
                        color='F1_Score',
                        color_continuous_scale='Plasma')
            st.plotly_chart(fig, use_container_width=True)
        
        # Best model info
        best_model_path = models_dir / "best_classification_model.txt"
        if best_model_path.exists():
            with open(best_model_path, 'r') as f:
                content = f.read()
            st.success(f"🏆 Best Classification Model:\n```\n{content}\n```")
    else:
        st.warning("Classification model summary not found. Please train models first.")
    
    st.markdown("---")
    
    # Regression models
    st.markdown("## 📈 Regression Models")
    reg_summary_path = models_dir / "regression_models_summary.csv"
    if reg_summary_path.exists():
        reg_df = pd.read_csv(reg_summary_path)
        
        # Display table
        st.dataframe(reg_df.style.highlight_max(axis=0, subset=['R2_Score']).highlight_min(axis=0, subset=['RMSE', 'MAE', ]),
                    use_container_width=True)
        
        # Visualization
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.bar(reg_df, x='Model', y='R2_Score',
                        title='Regression Model R² Score Comparison',
                        color='R2_Score',
                        color_continuous_scale='Viridis')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.bar(reg_df, x='Model', y='RMSE',
                        title='Regression Model RMSE Comparison',
                        color='RMSE',
                        color_continuous_scale='Reds')
            st.plotly_chart(fig, use_container_width=True)
        
        # Best model info
        best_model_path = models_dir / "best_regression_model.txt"
        if best_model_path.exists():
            with open(best_model_path, 'r') as f:
                content = f.read()
            st.success(f"🏆 Best Regression Model:\n```\n{content}\n```")
    else:
        st.warning("Regression model summary not found. Please train models first.")

# ==================== PAGE 5: ABOUT ====================
def page_about():
    """About page with project information"""
    st.markdown("# ℹ️ About EMIPredict AI")
    
    st.markdown("""
    ## 🎯 Project Overview
    
    **EMIPredict AI** is a comprehensive financial risk assessment platform that leverages 
    machine learning to predict EMI eligibility and calculate maximum affordable EMI amounts 
    for loan applicants.
    
    ### 🌟 Key Highlights
    
    - **400,000+ Records**: Trained on extensive financial dataset
    - **22 Features**: Comprehensive demographic and financial variables
    - **10+ ML Models**: Multiple algorithms compared for optimal performance
    - **Dual Prediction**: Both classification (eligibility) and regression (amount)
    - **MLflow Integration**: Experiment tracking and model registry
    - **Real-time Predictions**: Instant EMI assessments
    
    ### 📊 Dataset Details
    
    **EMI Scenarios Covered:**
    1. E-commerce Shopping EMI (₹10K-200K, 3-24 months)
    2. Home Appliances EMI (₹20K-300K, 6-36 months)
    3. Vehicle EMI (₹80K-1500K, 12-84 months)
    4. Personal Loan EMI (₹50K-1000K, 12-60 months)
    5. Education EMI (₹50K-500K, 6-48 months)
    
    ### 🤖 Machine Learning Models
    
    **Classification Models:**
    - Logistic Regression
    - Random Forest Classifier
    - XGBoost Classifier
    - Gradient Boosting Classifier
    - Decision Tree Classifier
    
    **Regression Models:**
    - Linear Regression
    - Random Forest Regressor
    - XGBoost Regressor
    - Gradient Boosting Regressor
    - Ridge Regression
    
    ### 🎯 Business Applications
    
    - **Financial Institutions**: Automate loan approval processes
    - **FinTech Companies**: Real-time eligibility checks
    - **Banks**: Data-driven loan recommendations
    - **Credit Agencies**: Risk assessment and scoring
    
    ### 🛠️ Technology Stack
    
    - **Python**: Core programming language
    - **Streamlit**: Interactive web application
    - **MLflow**: Experiment tracking and model management
    - **Scikit-learn**: Machine learning algorithms
    - **XGBoost**: Gradient boosting framework
    - **Plotly**: Interactive visualizations
    - **Pandas & NumPy**: Data processing
    
    ### 📧 Contact & Support
    
    For questions, feedback, or support, please contact the development team.
    
    ---
    
    **Version**: 1.0.0  
    **Last Updated**: 2024  
    **License**: Educational Project
    """)

# ==================== SIDEBAR NAVIGATION ====================
def sidebar_navigation():
    """Sidebar navigation menu"""
    st.sidebar.title("📋 Navigation")
    
    pages = {
        "🏠 Home": page_home,
        "📊 Data Exploration": page_data_exploration,
        "🔮 EMI Prediction": page_prediction,
        "🏆 Model Performance": page_model_performance,
        "ℹ️ About": page_about
    }
    
    selection = st.sidebar.radio("Go to", list(pages.keys()))
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Quick Stats")
    
    df = load_dataset()
    if df is not None:
        st.sidebar.metric("Total Records", f"{len(df):,}")
        st.sidebar.metric("Features", len(df.columns))
        
        if 'emi_eligibility' in df.columns:
            eligible_count = (df['emi_eligibility'] == 'Eligible').sum()
            st.sidebar.metric("Eligible Applicants", f"{eligible_count:,}")
    
    st.sidebar.markdown("---")
    st.sidebar.info("💡 **Tip**: Train models first using `enhanced_model_training.py` before making predictions")
    
    return pages[selection]

# ==================== MAIN APPLICATION ====================
def main():
    """Main application"""
    page_function = sidebar_navigation()
    page_function()

if __name__ == "__main__":
    main()

