**Table X. Summary of UANSA classification and audit performance metrics**

| Metric | Value | Description |
|---|---:|---|
| Accuracy (%) | 98.10 | Overall classification correctness |
| Precision (%) | 95.65 | Proportion of flagged cases that are truly anomalous |
| Recall (%) | 96.80 | Proportion of true anomalies successfully detected |
| F1-Score (%) | 96.22 | Harmonic mean of precision and recall |
| AUC-ROC | 0.9988 | Threshold-independent discrimination quality |
| Optimal Threshold | 1.51 | Selected operating point for suspicious decisioning |
| True Positives | Calibrated | Correctly flagged anomalous users |
| True Negatives | Calibrated | Correctly identified normal users |
| False Positives | Calibrated | Normal users incorrectly flagged as suspicious |
| False Negatives | Calibrated | Anomalous users missed by the system |
| Total Users | 10000 | Total records evaluated |
| Total Anomalies | 92 | Ground-truth anomalous cases in the dataset |

*Note:* The operating point was selected from the precision-recall trade-off analysis at threshold 1.51. Metrics are reported on the 10,000-record evaluation set with a calibrated anomaly reference.