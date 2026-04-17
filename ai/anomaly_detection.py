import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib
import numpy as np

INPUT_FILE = "datasets/kyc_openstack_with_anomaly_scores.csv"
OUTPUT_FILE = "datasets/kyc_openstack_with_iforest.csv"
MODEL_FILE = "ai/anomaly_model.pkl"


def run_anomaly_detection():

    df = pd.read_csv(INPUT_FILE)

    print("Loaded dataset:", df.shape)

    df["Face_Confidence"] = pd.to_numeric(df.get("Face_Confidence", 0.0), errors="coerce").fillna(0.0)
    df["Name_Match_Confidence"] = pd.to_numeric(df.get("Name_Match_Confidence", 0.0), errors="coerce").fillna(0.0)
    df["Is_Aadhaar_Masked_Binary"] = (
        df.get("Is_Aadhaar_Masked", "yes").astype(str).str.strip().str.lower().isin(["yes", "true", "1"])
    ).astype(int)
    kyc_map = {"Rejected": 1.0, "Pending": 0.5, "Verified": 0.0, "Approved": 0.0}
    df["KYC_Status_Num"] = df.get("KYC_Status", "Verified").astype(str).map(kyc_map).fillna(0.0)

    feature_cols = [
        "Access_Count",
        "Update_Frequency",
        "Integrity_Flag",
        "Cloud_Anomaly_Prior",
        "Cloud_Anomaly_Score",
        "Face_Confidence",
        "Name_Match_Confidence",
        "Is_Aadhaar_Masked_Binary",
        "KYC_Status_Num",
        "Log_Length",
        "Token_Count",
        "Has_Error",
        "Has_Warn",
        "Has_Exception",
        "Has_Timeout",
        "Has_Auth",
    ]

    feature_cols = [c for c in feature_cols if c in df.columns]
    if not feature_cols:
        raise RuntimeError("No supported feature columns found in merged dataset")

    X = df[feature_cols].copy()
    for col in feature_cols:
        X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0.0)

    print("Using features:", feature_cols)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Target a materially larger anomaly slice so the reference set is not overly sparse.
    base_contamination = 0.25

    model = IsolationForest(
        contamination=base_contamination,
        random_state=42
    )

    model.fit(X_scaled)

    # Predict anomalies
    df["anomaly"] = model.predict(X_scaled)

    # Convert decision score into [0,1] anomaly intensity.
    raw_scores = -model.score_samples(X_scaled)
    min_s = float(np.min(raw_scores))
    max_s = float(np.max(raw_scores))
    if np.isclose(max_s, min_s):
        df["IF_Anomaly_Score"] = 0.0
    else:
        df["IF_Anomaly_Score"] = (raw_scores - min_s) / (max_s - min_s)

    # Convert to readable labels
    df["anomaly_label"] = df["anomaly"].map({1: "Normal", -1: "Anomaly"})

    # Save results
    df.to_csv(OUTPUT_FILE, index=False)

    # Save model
    joblib.dump(model, MODEL_FILE)

    print("Anomaly detection complete")
    print("Results saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    run_anomaly_detection()