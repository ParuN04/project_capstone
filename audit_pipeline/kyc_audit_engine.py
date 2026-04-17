from pyDatalog import pyDatalog
import pandas as pd

users = pd.read_csv("datasets/kyc_openstack_with_anomaly_scores.csv")

pyDatalog.clear()

# Declare all predicates
pyDatalog.create_terms('User')
pyDatalog.create_terms('anomaly, hash_mismatch, role_mismatch, integrity_issue')
pyDatalog.create_terms('high_updates, frequent_access')
pyDatalog.create_terms('tampering_risk, unauthorized_access, suspicious')

# Load merged facts
for _, row in users.iterrows():

    uid = int(row["User_ID"])
    anomaly = float(row.get("Cloud_Anomaly_Score", row.get("Anomaly_Score", 0.0)))

    if anomaly > 0.5:
        + anomaly(uid)

    if int(row.get("Has_Exception", 0)) == 1:
        + hash_mismatch(uid)

    if int(row.get("Has_Auth", 0)) == 1:
        + role_mismatch(uid)

    if int(row.get("Has_Timeout", 0)) == 1:
        + unauthorized_access(uid)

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