from faker import Faker
import pandas as pd
import random
import uuid

fake = Faker("en_IN")

records = []

for i in range(10000):

    records.append({
        "User_ID": i,
        "Name": fake.name(),
        "Aadhaar_Number": str(fake.random_number(digits=12)),
        "PAN_Number": fake.bothify("?????####?"),
        "DOB": fake.date_of_birth(minimum_age=18, maximum_age=70),
        "Address": fake.address(),

        # KYC status
        "KYC_Status": random.choice(["Verified","Pending","Rejected"]),

        # auditing metadata
        "Record_Hash": uuid.uuid4().hex,
        "Last_Modified_By": random.randint(0,500),
        "Update_Frequency": random.randint(0,10),
        "Integrity_Flag": random.choice([0,0,0,1]),   # 1 means potential issue
        "Access_Count": random.randint(0,50)
    })

df = pd.DataFrame(records)

df.to_csv("datasets/kyc_records.csv",index=False)

print("KYC records generated")