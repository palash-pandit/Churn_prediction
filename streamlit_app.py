import pandas as pd
import streamlit as st

from src.predict import load_artifacts, predict_churn

st.set_page_config(page_title="Churn Predictor", page_icon="📉")
st.title("Customer Churn Predictor")
st.write("Enter a customer's details to estimate their risk of leaving.")


@st.cache_resource
def get_artifacts():
    return load_artifacts("models")


model, scaler, columns = get_artifacts()

col1, col2 = st.columns(2)

with col1:
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
    payment = st.selectbox(
        "Payment method",
        ["Electronic check", "Mailed check",
         "Bank transfer (automatic)", "Credit card (automatic)"],
    )
    tenure = st.slider("Tenure (months)", 1, 72, 12)
    monthly = st.number_input("Monthly charges ($)", 18.0, 119.0, 70.0)

with col2:
    senior = st.selectbox("Senior citizen", [0, 1])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    tech = st.selectbox("Tech support", ["Yes", "No", "No internet service"])
    security = st.selectbox("Online security", ["Yes", "No", "No internet service"])

if st.button("Predict churn risk"):
    customer = {
        "SeniorCitizen": senior, "tenure": tenure,
        "MonthlyCharges": monthly, "TotalCharges": tenure * monthly,
        "gender": "Male", "Partner": partner, "Dependents": dependents,
        "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": internet, "OnlineSecurity": security,
        "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": tech,
        "StreamingTV": "No", "StreamingMovies": "No", "Contract": contract,
        "PaperlessBilling": "Yes", "PaymentMethod": payment,
    }
    prob = predict_churn(pd.DataFrame([customer]), model, scaler, columns)[0]

    st.metric("Churn probability", f"{prob:.1%}")
    if prob >= 0.6:
        st.error("High risk: consider a retention offer.")
    elif prob >= 0.3:
        st.warning("Medium risk: worth monitoring.")
    else:
        st.success("Low risk.")