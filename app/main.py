import pandas as pd
from fastapi import FastAPI
from src.predict import load_artifacts,predict_churn
from pydantic import BaseModel
from typing import Literal

app=FastAPI(title="Churn Prediction API")
model,scaler,columns=load_artifacts("models")

@app.get("/")
def Home():
    return {"message":"Churn API is running"}

class Customer(BaseModel):
    SeniorCitizen: Literal[0, 1]
    tenure: int
    MonthlyCharges: float
    TotalCharges: float
    gender: Literal["Male", "Female"]
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)",
    ]

@app.post("/predict")
def predict(customer:Customer):
    raw=pd.DataFrame([customer.model_dump()])
    prob=predict_churn(raw,model,scaler,columns)[0]
    return {"churn_probability":round(float(prob),4)}

