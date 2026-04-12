import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib

INPUT_FILE = "datasets/cloud_logs_clean.csv"
OUTPUT_FILE = "datasets/cloud_logs_with_anomaly.csv"
MODEL_FILE = "ai/anomaly_model.pkl"


def run_anomaly_detection():

    df = pd.read_csv(INPUT_FILE)

    print("Loaded dataset:", df.shape)

    
    feature_cols = [
        "CPU_Usage",
        "Memory_Usage",
        "Request_Latency",
        "Transaction_Amount",
        "Modification_Frequency",
        "Block_Size_KB",
        "File_Size_MB",
        "Total_Blocks",
        "Hash_Mismatch",
        "Timestamp_Anomaly",
        "Role_Mismatch",
        "Duplicate_Log"
    ]

    feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols]

    print("Using features:", feature_cols)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        contamination=0.03,
        random_state=42
    )

    model.fit(X_scaled)

    # Predict anomalies
    df["anomaly"] = model.predict(X_scaled)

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