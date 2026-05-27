from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.joblib"


st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉", layout="centered")
st.title("Customer Churn Prediction")

if not MODEL_PATH.exists():
    st.warning("Train the model first with: python src/train.py")
    st.stop()

model = joblib.load(MODEL_PATH)

with st.form("customer_form"):
    tenure_months = st.slider("Tenure months", 1, 72, 12)
    senior_citizen = st.selectbox("Senior citizen", [0, 1])
    partner = st.selectbox("Partner", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["No", "Yes"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    internet_service = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
    online_security = st.selectbox("Online security", ["No", "Yes"])
    tech_support = st.selectbox("Tech support", ["No", "Yes"])
    streaming_tv = st.selectbox("Streaming TV", ["No", "Yes"])
    paperless_billing = st.selectbox("Paperless billing", ["Yes", "No"])
    payment_method = st.selectbox(
        "Payment method",
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
    )
    monthly_charges = st.number_input("Monthly charges", min_value=18.0, max_value=125.0, value=85.0)
    total_charges = st.number_input("Total charges", min_value=18.0, max_value=9000.0, value=1020.0)
    support_tickets = st.slider("Support tickets", 0, 10, 2)

    submitted = st.form_submit_button("Predict churn risk")

if submitted:
    customer = pd.DataFrame(
        [
            {
                "tenure_months": tenure_months,
                "senior_citizen": senior_citizen,
                "partner": partner,
                "dependents": dependents,
                "contract": contract,
                "internet_service": internet_service,
                "online_security": online_security,
                "tech_support": tech_support,
                "streaming_tv": streaming_tv,
                "paperless_billing": paperless_billing,
                "payment_method": payment_method,
                "monthly_charges": monthly_charges,
                "total_charges": total_charges,
                "support_tickets": support_tickets,
            }
        ]
    )

    probability = model.predict_proba(customer)[0, 1]
    st.metric("Predicted churn probability", f"{probability:.1%}")
    if probability >= 0.5:
        st.error("High churn risk. This customer should be prioritized for retention outreach.")
    else:
        st.success("Low churn risk. No urgent retention action is needed.")

