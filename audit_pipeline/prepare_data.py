import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_and_prepare():

    df = pd.read_csv("datasets/kyc_records.csv")

    status_map = {
        "Verified":0,
        "Pending":1,
        "Rejected":2
    }

    df["KYC_Status_Num"] = df["KYC_Status"].map(status_map)

    features = [
        "KYC_Status_Num",
        "Last_Modified_By",
        "Update_Frequency",
        "Integrity_Flag",
        "Access_Count"
    ]

    X = df[features]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, df, scaler