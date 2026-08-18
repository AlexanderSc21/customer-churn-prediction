"""
Automated Pipeline - Telecom Churn Prediction
Reads raw customer data, applies the same preprocessing used in
training, loads the trained model and generates predictions + risk alerts
for customer churn.

Usage:
    python pipeline.py
(adjust INPUT_PATH below if the data is in a different location)
"""

import numpy as np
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
        logging.StreamHandler(),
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


def main():
    start = datetime.now()
    logger.info(f"--- Pipeline run started: {start} ---")

    # Extract
    df_raw = load_data(INPUT_PATH)

    # Transform
    df_processed, ids = clean_and_transform(df_raw)
    df_processed = scale_data(df_processed)

    # Predict
    prob_churn = predict(df_processed)

    # Build results
    result = pd.DataFrame({
        "customerID": ids,
        "prob_churn": prob_churn.round(4),
    })
    result["risk_level"] = np.select(
        [
            result["prob_churn"] > HIGH_RISK_THRESHOLD,
            result["prob_churn"] > MEDIUM_RISK_THRESHOLD,
        ],
        ["HIGH", "MEDIUM"],
        default="LOW",
    )

    # Export
    Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_PATH, index=False)

    # Risk distribution report
    n_high = (result["risk_level"] == "HIGH").sum()
    n_medium = (result["risk_level"] == "MEDIUM").sum()
    n_low = (result["risk_level"] == "LOW").sum()

    logger.info(f"Predictions generated: {len(result)}")
    logger.info(f"Risk Distribution -> HIGH: {n_high} ({n_high/len(result)*100:.1f}%) | MEDIUM: {n_medium} ({n_medium/len(result)*100:.1f}%) | LOW: {n_low} ({n_low/len(result)*100:.1f}%)")
    logger.info(f"File exported to: {OUTPUT_PATH}")
    logger.info(f"--- Pipeline run finished: {datetime.now()} (duration: {datetime.now() - start}) ---")


if __name__ == "__main__":
    main()