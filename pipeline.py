"""
Automated Pipeline - Telecom Churn Prediction
Reads raw customer data, applies the same preprocessing used in
training, loads the trained model and generates predictions + risk alerts
for customer churn.

Usage:
    python pipeline.py
(adjust INPUT_PATH below if the data is in a different location)
"""

import pandas as pd
import joblib
import logging
from pathlib import Path
from datetime import datetime

# ----------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------
INPUT_PATH = "data/raw/telco_customer_churn.csv"      # new data to predict
MODEL_PATH = "models/logistic_regression_balanced.pkl"
SCALER_PATH = "models/scaler.pkl"
FEATURE_COLUMNS_PATH = "models/feature_columns.pkl"
OUTPUT_PATH = "data/predictions/predictions.csv"      # output predictions

# Classification thresholds for risk levels
HIGH_RISK_THRESHOLD = 0.8
MEDIUM_RISK_THRESHOLD = 0.5

LOG_PATH = "logs/pipeline.log"

Path(LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH),
        logging.StreamHandler(),  # also prints to console
    ],
)
logger = logging.getLogger(__name__)


def load_data(path):
    logger.info(f"Reading data from: {path}")
    df = pd.read_csv(path)
    logger.info(f"Records read: {len(df)}")
    return df


def clean_and_transform(df):
    # Save the ID for the final report before dropping it
    ids = df["customerID"].copy() if "customerID" in df.columns else pd.Series(
        range(len(df)), name="customerID"
    )

    df = df.copy()

    # Drop columns not used in the model (same as in training)
    df = df.drop(columns=["customerID", "TotalCharges"], errors="ignore")

    # Drop the target column if it is present in the new data
    df = df.drop(columns=["Churn"], errors="ignore")

    # One-hot encoding of categorical variables (same as in training)
    df = pd.get_dummies(df, drop_first=True)

    # Align columns with what the model expects (training features)
    feature_columns = joblib.load(FEATURE_COLUMNS_PATH)
    df = df.reindex(columns=feature_columns, fill_value=0)

    return df, ids


def scale_data(df):
    # The scaler was fitted on all X_train columns (not just
    # numerical ones), so it is applied here to the complete dataframe,
    # already aligned and in the same order as in training.
    scaler = joblib.load(SCALER_PATH)
    columns = df.columns
    index = df.index
    df_scaled = scaler.transform(df)
    return pd.DataFrame(df_scaled, columns=columns, index=index)


def predict(df):
    model = joblib.load(MODEL_PATH)
    prob_churn = model.predict_proba(df)[:, 1]
    return prob_churn


def classify_risk(prob):
    if prob > HIGH_RISK_THRESHOLD:
        return "HIGH"
    elif prob > MEDIUM_RISK_THRESHOLD:
        return "MEDIUM"
    return "LOW"


def main():
    start = datetime.now()
    logger.info(f"--- Pipeline run started: {start} ---")

    df_raw = load_data(INPUT_PATH)
    df_processed, ids = clean_and_transform(df_raw)
    df_processed = scale_data(df_processed)

    prob_churn = predict(df_processed)

    result = pd.DataFrame({
        "customerID": ids,
        "prob_churn": prob_churn.round(4),
    })
    result["risk_level"] = result["prob_churn"].apply(classify_risk)

    Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_PATH, index=False)

    n_high = (result["risk_level"] == "HIGH").sum()
    logger.info(f"Predictions generated: {len(result)}")
    logger.info(f"HIGH risk customers detected: {n_high}")
    logger.info(f"File exported to: {OUTPUT_PATH}")
    logger.info(f"--- Pipeline run finished: {datetime.now()} (duration: {datetime.now() - start}) ---")


if __name__ == "__main__":
    main()