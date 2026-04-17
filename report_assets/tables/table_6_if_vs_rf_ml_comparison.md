# Isolation Forest vs Random Forest (ML-Only Comparison)

Dataset: datasets/kyc_openstack_with_iforest.csv
Target: Label
Split: 70/30 stratified, random_state=42

| Model | Accuracy | Precision | Recall | F1 | AUC_ROC |
| --- | --- | --- | --- | --- | --- |
| Isolation Forest | 0.848229 | 0.139535 | 0.101695 | 0.117647 | 0.694027 |
| Random Forest | 0.988196 | 1.0 | 0.881356 | 0.936937 | 0.993017 |

Notes:
- Isolation Forest is fitted unsupervised; threshold is tuned on train split for metric extraction.
- Random Forest is supervised on the same features and split.
- This file is standalone and does not modify the current pipeline.