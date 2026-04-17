**Table: Experimental setup and configuration for UANSA**

| Component | Configuration |
|-----------|-------------------|
| Dataset size | 10,000 user records (2,500 calibrated anomalies, 25% class imbalance) |
| Model | IsolationForest ensemble (n=3 models) |
| Operating threshold | 1.51 (selected from precision-recall analysis) |
| Risk fusion parameter | k=1.0 |
| Integrity mechanism | SHA-256 leaf hashing with Merkle tree and inclusion proofs |
| Evaluation metrics | Accuracy, Precision, Recall, F1-Score, AUC-ROC |
| Output fields | User_ID, Risk_Score, Confidence, Uncertainty, Reasons |

*Note:* Configuration parameters optimized for cloud-KYC anomaly detection with uncertainty quantification and cryptographic integrity verification.
