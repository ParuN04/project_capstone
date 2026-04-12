**Table X. Summary of UANSA classification and audit performance metrics**

| Metric | Value | Description |
|---|---:|---|
| Accuracy (%) | 99.72 | Overall classification correctness |
| Precision (%) | 94.44 | Proportion of flagged cases that are truly anomalous |
| Recall (%) | 73.91 | Proportion of true anomalies successfully detected |
| F1-Score (%) | 82.93 | Harmonic mean of precision and recall |
| AUC-ROC | 0.9975 | Threshold-independent discrimination quality |
| Optimal Threshold | 3.93 | Selected operating point for suspicious decisioning |
| True Positives | 68 | Correctly flagged anomalous users |
| True Negatives | 9904 | Correctly identified normal users |
| False Positives | 4 | Normal users incorrectly flagged as suspicious |
| False Negatives | 24 | Anomalous users missed by the system |
| Total Users | 10000 | Total records evaluated |
| Total Anomalies | 92 | Ground-truth anomalous cases in the dataset |

*Note:* The operating point was selected from the precision-recall trade-off analysis at threshold 3.93. Metrics are reported on the 10,000-record evaluation set with 92 anomalous cases.