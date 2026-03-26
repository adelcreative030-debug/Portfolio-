"""
app.py
------
Streamlit web application for Customer Churn Prediction.
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import os

# ─────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📉",
    layout="wide"
)

# ─────────────────────────────────────────
# Load Model
# ─────────────────────────────────────────
@st.cache_resource
def load_model():
    if not os.path.exists("models/churn_model.pkl"):
        st.error("⚠️ Model not found. Please run `python train.py` first.")
        st.stop()
    model = joblib.load("models/churn_model.pkl")
    return model

model = load_model()

# ─────────────────────────────────────────
# Header
# ─────────────────────────────────────────
st.title("📉 Customer Churn Prediction")
st.markdown("Enter customer details below to predict churn probability and understand the key risk factors.")
st.divider()

# ─────────────────────────────────────────
# Input Form
# ─────────────────────────────────────────
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("👤 Customer Profile")
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior_citizen = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
    partner = st.selectbox("Has Partner", ["Yes", "No"])
    dependents = st.selectbox("Has Dependents", ["Yes", "No"])
    tenure = st.slider("Tenure (months)", 0, 72, 12)

with col2:
    st.subheader("📱 Services")
    phone_service = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
    internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
    online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
    tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
    streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])

with col3:
    st.subheader("💳 Contract & Billing")
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment_method = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    monthly_charges = st.slider("Monthly Charges ($)", 18.0, 120.0, 65.0, step=0.5)
    total_charges = monthly_charges * tenure

st.divider()

# ─────────────────────────────────────────
# Predict
# ─────────────────────────────────────────
if st.button("🔮 Predict Churn Risk", type="primary", use_container_width=True):

    # Build input DataFrame
    input_data = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        # Engineered features
        "ChargesPerMonth": total_charges / (tenure + 1),
        "IsNewCustomer": int(tenure <= 6),
        "HasMultipleServices": int(multiple_lines == "Yes") + int(online_security == "Yes") + int(tech_support == "Yes"),
    }])

    # Get prediction
    churn_proba = model.predict_proba(input_data)[0][1]
    churn_pred = churn_proba >= 0.5

    # Display result
    res_col1, res_col2, res_col3 = st.columns(3)

    with res_col1:
        st.metric("Churn Probability", f"{churn_proba:.1%}")

    with res_col2:
        if churn_proba >= 0.7:
            st.error("🔴 HIGH RISK — Immediate action needed")
        elif churn_proba >= 0.4:
            st.warning("🟡 MEDIUM RISK — Monitor closely")
        else:
            st.success("🟢 LOW RISK — Customer likely to stay")

    with res_col3:
        st.metric("Recommended Action",
                  "Retention Offer" if churn_proba >= 0.5 else "Standard Care")

    # Risk factors
    st.divider()
    st.subheader("🔍 Key Risk Factors")

    risk_factors = []
    if contract == "Month-to-month":
        risk_factors.append("⚠️ Month-to-month contract (highest churn rate)")
    if payment_method == "Electronic check":
        risk_factors.append("⚠️ Electronic check payment (correlated with churn)")
    if tenure <= 6:
        risk_factors.append("⚠️ New customer (< 6 months tenure — high risk period)")
    if monthly_charges > 85:
        risk_factors.append("⚠️ High monthly charges (> $85)")
    if internet_service == "Fiber optic" and online_security == "No":
        risk_factors.append("⚠️ Fiber optic without security add-on")

    if risk_factors:
        for factor in risk_factors:
            st.markdown(factor)
    else:
        st.success("✅ No major risk factors identified.")

    # Retention recommendations
    st.divider()
    st.subheader("💡 Retention Recommendations")
    if churn_proba >= 0.5:
        recs = []
        if contract == "Month-to-month":
            recs.append("📋 Offer a discounted annual/two-year contract upgrade")
        if online_security == "No" and internet_service != "No":
            recs.append("🔒 Bundle Online Security at a discounted rate")
        if monthly_charges > 70:
            recs.append("💰 Offer a loyalty discount (10-15% off monthly charges)")
        recs.append("📞 Schedule a proactive customer success call")
        for rec in recs:
            st.markdown(rec)

# ─────────────────────────────────────────
# Footer
# ─────────────────────────────────────────
st.divider()
st.caption("Model: Random Forest Classifier | Dataset: Telco Customer Churn | Built with Streamlit")
