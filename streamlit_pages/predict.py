import streamlit as st
import pandas as pd
import joblib

# ----------------------------------------------------------------
# Load mock models (faster testing before real MLflow models)
# ----------------------------------------------------------------
def load_mock_models():
    model_cls = joblib.load("models/mock_classification_model.pkl")
    model_reg = joblib.load("models/mock_regression_model.pkl")
    return model_cls, model_reg


# ----------------------------------------------------------------
# Streamlit Page: Real-time EMI Prediction
# ----------------------------------------------------------------
def render_prediction_page():
    st.title("🏦 EMI Prediction : Real-time Demo")
    st.write("This demo uses mock models for instant prediction testing.")

    # Input fields
    age = st.number_input("Age", 18, 100, 30)
    monthly_salary = st.number_input("Monthly Salary", 0.0, 100000.0, 30000.0)
    credit_score = st.number_input("Credit Score", 300, 900, 650)
    current_emi = st.number_input("Current EMI (₹)", 0.0, 100000.0, 0.0)
    requested_amount = st.number_input("Requested Loan Amount (₹)", 0.0, 1000000.0, 500000.0)
    requested_tenure = st.number_input("Requested Tenure (months)", 1, 120, 12)

    if st.button("🔮 Predict"):
        # Convert input to dataframe
        X = pd.DataFrame([{
            "age": age,
            "monthly_salary": monthly_salary,
            "credit_score": credit_score,
            "current_emi_amount": current_emi,
            "requested_amount": requested_amount,
            "requested_tenure": requested_tenure
        }])

        try:
            # Load mock models
            clf, reg = load_mock_models()

            # Predict eligibility and EMI amount
            pred_cls = clf.predict(X)[0]
            pred_reg = reg.predict(X)[0]

            # Show results
            st.success("✅ Prediction Successful!")
            st.metric("EMI Eligibility", "Eligible" if pred_cls == 1 else "Not Eligible")
            st.metric("Predicted EMI Amount", f"₹{pred_reg:,.2f}")

        except Exception as e:
            st.error(f"❌ Error during prediction: {e}")


# ----------------------------------------------------------------
# Run directly (if file is executed)
# ----------------------------------------------------------------
if __name__ == "__main__":
    render_prediction_page()