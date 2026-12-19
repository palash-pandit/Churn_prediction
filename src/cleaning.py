import pandas as pd


def clean_telco(df):
    """Return a cleaned copy of the Telco churn DataFrame."""
    df = df.copy()
    # 1. convert TotalCharges to numeric
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # 2. drop rows where TotalCharges is missing (all have tenure 0)
    df = df.dropna(subset=["TotalCharges"])
    # 3. convert Churn from "Yes"/"No" to 1/0
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    return df