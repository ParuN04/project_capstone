import os

import pandas as pd


KYC_PATH = os.path.join("datasets", "kyc_records.csv")
CLOUD_SCORED_PATH = os.path.join("datasets", "openstack_logs_10k_scored.csv")
OUTPUT_PATH = os.path.join("datasets", "kyc_openstack_with_anomaly_scores.csv")
COMPAT_OUTPUT_PATH = os.path.join("datasets", "kyc_with_anomaly_scores.csv")


def build_merged_dataset() -> pd.DataFrame:
    kyc_df = pd.read_csv(KYC_PATH)
    cloud_df = pd.read_csv(CLOUD_SCORED_PATH)

    kyc_df.columns = kyc_df.columns.str.strip()
    cloud_df.columns = cloud_df.columns.str.strip()
    kyc_df["User_ID"] = kyc_df["User_ID"].astype(str).str.strip()

    if "Entity_ID" not in cloud_df.columns:
        raise RuntimeError("Entity_ID missing from openstack_logs_10k_scored.csv")

    cloud_df["Entity_ID"] = cloud_df["Entity_ID"].astype(str).str.strip()
    cloud_df = cloud_df[cloud_df["Entity_ID"] != ""].copy()

    for col in [
        "Cloud_Anomaly_Score",
        "Cloud_Anomaly_Prior",
        "Cloud_Reconstruction_Error",
        "Log_Length",
        "Token_Count",
        "Has_Error",
        "Has_Warn",
        "Has_Exception",
        "Has_Timeout",
        "Has_Auth",
    ]:
        if col in cloud_df.columns:
            cloud_df[col] = pd.to_numeric(cloud_df[col], errors="coerce").fillna(0.0)

    agg_map = {
        "Cloud_Anomaly_Score": "mean",
        "Cloud_Anomaly_Prior": "mean",
        "Cloud_Reconstruction_Error": "max",
        "Log_Length": "mean",
        "Token_Count": "mean",
        "Has_Error": "mean",
        "Has_Warn": "mean",
        "Has_Exception": "mean",
        "Has_Timeout": "mean",
        "Has_Auth": "mean",
        "Log_Source": "first",
        "Dataset_DOI": "first",
        "Label": "mean",
    }
    agg_map = {k: v for k, v in agg_map.items() if k in cloud_df.columns}

    aggregated = cloud_df.groupby("Entity_ID", as_index=False).agg(agg_map)

    if "Cloud_Anomaly_Score" not in aggregated.columns:
        raise RuntimeError("Cloud_Anomaly_Score missing from autoencoder output")

    aggregated["avg_anomaly_score"] = aggregated["Cloud_Anomaly_Score"]
    if "Cloud_Reconstruction_Error" in aggregated.columns:
        aggregated["max_anomaly_score"] = aggregated["Cloud_Reconstruction_Error"]
    else:
        aggregated["max_anomaly_score"] = aggregated["Cloud_Anomaly_Score"]
    log_counts = cloud_df.groupby("Entity_ID").size().rename("log_count").reset_index()
    aggregated = aggregated.merge(log_counts, on="Entity_ID", how="left")
    if "Cloud_Anomaly_Prior" not in aggregated.columns:
        aggregated["Cloud_Anomaly_Prior"] = aggregated["Cloud_Anomaly_Score"].rank(method="average", pct=True)

    aggregated = aggregated.rename(columns={"Entity_ID": "User_ID"})

    merged = kyc_df.merge(aggregated, on="User_ID", how="inner")

    # Keep a compatibility alias because existing modules read Anomaly_Score.
    merged["Anomaly_Score"] = merged["Cloud_Anomaly_Score"]

    merged.to_csv(OUTPUT_PATH, index=False)
    merged.to_csv(COMPAT_OUTPUT_PATH, index=False)
    return merged


if __name__ == "__main__":
    out = build_merged_dataset()
    print("Created:", OUTPUT_PATH)
    print("Compatibility copy:", COMPAT_OUTPUT_PATH)
    print("Rows:", len(out))
