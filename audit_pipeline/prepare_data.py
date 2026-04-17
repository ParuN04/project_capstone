import pandas as pd
from sklearn.preprocessing import StandardScaler


def load_and_prepare():
    df = pd.read_csv("datasets/openstack_logs_10k.csv")

    # Cloud features engineered from official LogHub OpenStack log lines.
    features = [
        "Log_Length",
        "Token_Count",
        "Digit_Ratio",
        "Upper_Ratio",
        "Punctuation_Ratio",
        "Hour",
        "Has_Error",
        "Has_Warn",
        "Has_Exception",
        "Has_Timeout",
        "Has_Auth",
    ]

    for col in features:
        if col not in df.columns:
            df[col] = 0.0

    X = df[features]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, df, scaler