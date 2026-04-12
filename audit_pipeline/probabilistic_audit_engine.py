import pandas as pd
import numpy as np

logs = pd.read_csv("datasets/cloud_logs_with_anomaly.csv")
kyc = pd.read_csv("datasets/kyc_records.csv")

# combine signals
users = pd.merge(logs, kyc, on="User_ID", how="inner")

def compute_tampering_score(row):

    score = 0

    # ML anomaly signal
    if row["anomaly"] == -1:
        score += 0.4

    # symbolic signals
    if row["Hash_Mismatch"] == 1:
        score += 0.3

    if row["Integrity_Flag"] == 1:
        score += 0.2

    if row["Role_Mismatch"] == 1:
        score += 0.2

    if row["Update_Frequency"] > 5:
        score += 0.15

    if row["Access_Count"] > 25:
        score += 0.1

    return min(score,1.0)


users["tampering_probability"] = users.apply(compute_tampering_score,axis=1)

suspicious = users[users["tampering_probability"] > 0.6]

print("High risk KYC records")

print(suspicious[["User_ID","tampering_probability"]])

suspicious.to_csv("datasets/probabilistic_audit_results.csv",index=False)