import pandas as pd

high_access_users = set()
frequent_update_users = set()
integrity_users = set()
rejected_users = set()
ml_anomaly_users = set()

user_reasons = {}
user_explanations = {}


def add_reason(user, reason, weight):
    if user not in user_reasons:
        user_reasons[user] = []
    if user not in user_explanations:
        user_explanations[user] = []

    user_reasons[user].append(reason)
    user_explanations[user].append((reason, weight))


def _safe_num(row, keys, default=0.0):
    for key in keys:
        if key in row and pd.notna(row[key]):
            try:
                return float(row[key])
            except (TypeError, ValueError):
                continue
    return float(default)


def load_facts(df):
    for _, row in df.iterrows():

        user = int(row["User_ID"])
        anomaly = _safe_num(row, ["Anomaly_Score", "anomaly_score", "anomalyScore"], 0.0)

        if row["Access_Count"] > 40:
            high_access_users.add(user)

        if row["Update_Frequency"] > 7:
            frequent_update_users.add(user)

        if row["Integrity_Flag"] == 1:
            integrity_users.add(user)

        if row["KYC_Status"] == "Rejected":
            rejected_users.add(user)

        if anomaly > 0.02:
            ml_anomaly_users.add(user)


def detect_suspicious():
    suspicious = set()

    suspicious |= high_access_users & frequent_update_users
    suspicious |= ml_anomaly_users & integrity_users
    suspicious |= rejected_users & ml_anomaly_users

    return suspicious


def compute_risk_scores():

    weights = {
        "ML Anomaly": 2,
        "Integrity Violation": 2.5,
        "Rejected KYC": 3,
        "High Access": 1,
        "Frequent Updates": 1
    }

    users = set().union(
        high_access_users,
        frequent_update_users,
        integrity_users,
        rejected_users,
        ml_anomaly_users
    )

    risk_scores = {}

    for user in users:

        score = 0

        if user in ml_anomaly_users:
            score += weights["ML Anomaly"]
            add_reason(user, "ML Anomaly", weights["ML Anomaly"])

        if user in integrity_users:
            score += weights["Integrity Violation"]
            add_reason(user, "Integrity Violation", weights["Integrity Violation"])

        if user in rejected_users:
            score += weights["Rejected KYC"]
            add_reason(user, "Rejected KYC", weights["Rejected KYC"])

        if user in high_access_users:
            score += weights["High Access"]
            add_reason(user, "High Access", weights["High Access"])

        if user in frequent_update_users:
            score += weights["Frequent Updates"]
            add_reason(user, "Frequent Updates", weights["Frequent Updates"])

        risk_scores[user] = score

    return risk_scores