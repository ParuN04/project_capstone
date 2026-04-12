import pandas as pd

INPUT_FILE = "datasets/cloud_logs_raw.csv"
OUTPUT_FILE = "datasets/cloud_logs_clean.csv"


def clean_logs():

    df = pd.read_csv(INPUT_FILE)

    print("Columns in dataset:")
    print(df.columns)

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Fill missing values
    df = df.fillna("Unknown")

    # Convert timestamp
    if "Timestamp" in df.columns:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")

    # Encode categorical columns automatically
    categorical_cols = [
        "Action_Type",
        "Account_Category",
        "Approval_Status",
        "Device_ID",
        "IP_Address",
        "Cloud_Node",
        "Integrity_Status",
        "Access_Token_Validity"
    ]

    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].astype("category").cat.codes

    # Convert numeric columns safely
    numeric_cols = [
        "Transaction_Amount",
        "CPU_Usage",
        "Memory_Usage",
        "Request_Latency",
        "Modification_Frequency",
        "Block_Size_KB",
        "File_Size_MB",
        "Total_Blocks"
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # Convert boolean flags
    flag_cols = [
        "Encryption_Flag",
        "Hash_Mismatch",
        "Timestamp_Anomaly",
        "Role_Mismatch",
        "Duplicate_Log"
    ]

    for col in flag_cols:
        if col in df.columns:
            df[col] = df[col].astype("category").cat.codes

    df.to_csv(OUTPUT_FILE, index=False)

    print("Clean dataset saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    clean_logs()