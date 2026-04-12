from pyDatalog import pyDatalog
import pandas as pd

logs = pd.read_csv("datasets/cloud_logs_with_anomaly.csv")
kyc = pd.read_csv("datasets/kyc_records.csv")

pyDatalog.clear()

# Declare all predicates
pyDatalog.create_terms('User')
pyDatalog.create_terms('anomaly, hash_mismatch, role_mismatch, integrity_issue')
pyDatalog.create_terms('high_updates, frequent_access')
pyDatalog.create_terms('tampering_risk, unauthorized_access, suspicious')

# Load cloud log facts
for _, row in logs.iterrows():

    uid = int(row["User_ID"])

    if row["anomaly"] == -1:
        + anomaly(uid)

    if row["Hash_Mismatch"] == 1:
        + hash_mismatch(uid)

    if row["Role_Mismatch"] == 1:
        + role_mismatch(uid)

    if str(row["Access_Token_Validity"]) == "Expired":
        + unauthorized_access(uid)


# Load KYC facts
for _, row in kyc.iterrows():

    uid = int(row["User_ID"])

    if row["Integrity_Flag"] == 1:
        + integrity_issue(uid)

    if row["Update_Frequency"] > 5:
        + high_updates(uid)

    if row["Access_Count"] > 25:
        + frequent_access(uid)


# -------- Symbolic rules -------- #

tampering_risk(User) <= hash_mismatch(User) & integrity_issue(User)

tampering_risk(User) <= high_updates(User) & anomaly(User)

unauthorized_access(User) <= role_mismatch(User)

unauthorized_access(User) <= frequent_access(User) & anomaly(User)

suspicious(User) <= tampering_risk(User)

suspicious(User) <= unauthorized_access(User)


# Query results
result = suspicious(User)

print("Suspicious entities:")
print(result)


print("\nExplanation for suspicious users:")

for r in result:
    uid = r[0]

    if (uid,) in tampering_risk(User):
        print(uid, "→ Possible record tampering")

    if (uid,) in unauthorized_access(User):
        print(uid, "→ Unauthorized access pattern")