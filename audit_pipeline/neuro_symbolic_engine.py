def evaluate_record(row):

    risk = 0
    flags = []

    if row["Anomaly_Score"] > 0.05:
        risk += 2
        flags.append("ML anomaly detected")

    if row["Integrity_Flag"] == 1:
        risk += 3
        flags.append("Integrity flag raised")

    if row["Update_Frequency"] > 7:
        risk += 1
        flags.append("High modification frequency")

    if row["Access_Count"] > 40:
        risk += 1
        flags.append("Excessive access")

    if row["KYC_Status"] == "Rejected":
        risk += 2
        flags.append("Rejected KYC record")

    return risk, flags