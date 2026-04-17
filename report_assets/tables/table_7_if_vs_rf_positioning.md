# IF vs RF Positioning Table (Use-Case Oriented)

Dataset: datasets/kyc_openstack_with_iforest.csv
Target: Label
Split: 70/30 stratified, random_state=42

| Scenario | Preferred_Model | IF_F1 | RF_F1 | IF_AUC | RF_AUC | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| Fully supervised benchmark | Random Forest | 0.117647 | 0.936937 | 0.694027 | 0.99389 | With full labels, supervised RF dominates pure unsupervised IF. |
| Low-label operation (10% labels) | Isolation Forest | 0.117647 | 0.033333 | 0.694027 | 0.992192 | At low labels and default decision threshold, RF recall collapses while IF stays usable. |
| Very low-label operation (5% labels) | Isolation Forest | 0.117647 | 0.0 | 0.694027 | 0.988732 | IF requires no labels; RF produces near-zero positive predictions here. |
| Training cost | Isolation Forest | 0.627875 | 1.322915 | nan | nan | IF is materially faster to fit on this dataset. |

Interpretation:
- If you want the highest accuracy on this labeled benchmark, RF is better.
- If your story is unsupervised/label-scarce auditing (closer to anomaly-detection deployment), IF is easier to justify.
- This report is standalone and does not modify the current pipeline.