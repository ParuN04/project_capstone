import pandas as pd

users = pd.read_csv("datasets/kyc_openstack_with_anomaly_scores.csv")

def compute_tampering_score(row):

    score = 0

    # ML anomaly signal
    if float(row.get("Cloud_Anomaly_Score", row.get("Anomaly_Score", 0.0))) > 0.5:
        score += 0.4

    # symbolic signals
    if int(row.get("Has_Exception", 0)) == 1:
        score += 0.3

    if row["Integrity_Flag"] == 1:
        score += 0.2

    if int(row.get("Has_Auth", 0)) == 1:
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