import joblib
import pandas as pd


def load_artifacts(model_dir="models"):
    """Load the saved model, scaler and column list."""
    model = joblib.load(f"{model_dir}/churn_model.joblib")
    scaler = joblib.load(f"{model_dir}/scaler.joblib")
    columns = joblib.load(f"{model_dir}/columns.joblib")
    return model, scaler, columns


def predict_churn(raw_df, model, scaler, columns):
    """Return churn probabilities for a DataFrame of raw customers."""
    encoded=pd.get_dummies(raw_df)
    encoded=encoded.reindex(columns=columns,fill_value=0)
    scaled=scaler.transform(encoded)
    return model.predict_proba(scaled)[:,1]