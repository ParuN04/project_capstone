## Literature Review

Cloud-based compliance auditing increasingly requires systems that are not only accurate but also explainable, tamper-evident, and robust under uncertainty. Existing literature has progressed along three parallel lines: neuro-symbolic AI for verifiable reasoning, blockchain-based integrity auditing for cloud data, and proof-centric protocols for retrievability and public auditability. However, practical integration of these lines into a single operational pipeline for KYC-oriented cloud auditing remains limited. This review synthesizes recent work and positions the UANSA project within that gap.

### Neuro-symbolic foundations for auditable intelligence

Recent neuro-symbolic research emphasizes combining statistical pattern learning with explicit symbolic constraints to improve verifiability and traceability in high-stakes domains. Zhang [1] proposes a multi-agent cross-regulatory audit framework that highlights fairness and consistency across heterogeneous rulesets, reinforcing the need for policy-aware audit orchestration rather than purely predictive models. Guo et al. [3] provide a survey perspective that formalizes neuro-symbolic auditing as a framework for verification, traceability, and corrective reasoning. Their argument is particularly relevant to KYC pipelines where false positives and false negatives have asymmetric compliance impact.

Studies targeting operational agents strengthen this direction. CloudAnoAgent [4] demonstrates anomaly detection for cloud sites through an LLM-agent architecture with neuro-symbolic mechanisms, indicating that symbolic checks can improve interpretability in cloud telemetry contexts. Erașcu [5] integrates graph neural networks with satisfiability modulo theory for constrained cloud deployment optimization, illustrating how symbolic satisfiability can enforce hard constraints over neural predictions. In formal verification contexts, ProofNet++ [6] introduces self-corrective neuro-symbolic proof verification, while ATA [7] discusses autonomous trustworthy agents under neuro-symbolic paradigms. At the ecosystem level, the systematic review by Colelough and Regli [8] identifies explainability, constraint handling, and reliability as key advantages, but also notes persistent deployment gaps in domain-specific governance workflows.

Collectively, [1], [3]–[8] suggest a clear trend: neural models are effective for detection, but symbolic structure is necessary for compliance-grade explanations and rule-level accountability. This directly motivates UANSA’s dual-layer design, where anomaly scores are fused with deterministic policy signals to produce interpretable risk outputs.

### Blockchain and Merkle-based auditing for cloud integrity

A mature body of work addresses cloud integrity through blockchain-backed auditing. Early public auditing schemes for cloud and big data [11], [12], [13] established the value of immutable verification logs and decentralized trust assumptions. Merkle-centric approaches [14], [15] improved proof efficiency and scalability by structuring integrity evidence hierarchically, while sparse/quad-tree variants [15], [16] further optimized verification overhead for large datasets and dynamic updates.

Recent studies have expanded functionality in multi-user and update-heavy settings. Zhang et al. [17] address secure user updates over blockchain-based multiuser auditing, and Wang et al. [20] extend integrity frameworks to include version-control-aware immutability. Deduplication and multi-copy environments are covered in [21], [22], and multi-cloud verification efficiency is explored in [24], making clear that modern auditing must handle realistic storage heterogeneity and redundancy.

Parallel work on proof-of-retrievability (PoR) and provable data possession (PDP) complements these integrity guarantees. DBT-PDP [10] and related PoR/PDP work [9], [18], [19], [23] focus on cryptographic assurance that outsourced data remains intact and retrievable, often under third-party or decentralized verification models. This line is especially relevant for audit trail preservation where evidence must remain verifiable long after original transactions are recorded.

In a learning-integrated direction, blockchain-based public auditing with deep reinforcement learning has been reported for cloud storage [2], [26], suggesting adaptive optimization of auditing behavior. Even where implementation assumptions differ, these works reinforce a broader conclusion: blockchain and proof systems provide trust anchors, while intelligent components can improve operational efficiency.

### Synthesis, gaps, and relevance to UANSA

Despite strong progress in both neuro-symbolic reasoning and blockchain-based integrity auditing, most studies optimize one axis at a time. Neuro-symbolic works often prioritize reasoning quality and explainability but do not consistently produce cryptographically verifiable audit artifacts [3]–[8]. Conversely, blockchain/PoR/PDP studies focus on integrity and retrievability guarantees but usually treat anomaly semantics and explanation generation as external or simplistic modules [9]–[24]. As a result, there is limited end-to-end treatment of three properties together: (i) high-quality anomaly detection, (ii) rule-grounded explanation, and (iii) tamper-evident audit traceability.

This is the principal gap addressed by the present project. UANSA operationalizes a unified cloud-KYC pipeline where machine learning detection (IsolationForest ensemble) is integrated with symbolic compliance checks and uncertainty-aware risk fusion, then anchored with Merkle-tree-based integrity proofs for verifiable outputs. In contrast to literature that reports conceptual architectures, UANSA demonstrates executable workflow components: data ingestion, anomaly inference, symbolic reason extraction, risk-confidence-uncertainty scoring, and cryptographic evidence generation suitable for dashboard-level and forensic use.

Another practical gap concerns imbalanced compliance datasets and decision thresholding. While many integrity-auditing papers evaluate cryptographic efficiency [10], [15], [20], and neuro-symbolic papers emphasize reasoning soundness [3], [6], fewer works explicitly bridge threshold calibration with explainability and immutable evidence in a single reporting layer. UANSA addresses this by combining metric-driven threshold selection with reason-level outputs and proof verifiability, improving decision transparency for auditors and stakeholders.

### Critical discussion

The reviewed literature indicates that future audit systems should be judged on a multi-criteria basis rather than on a single metric family. Detection quality (e.g., precision-recall trade-offs), explanation quality (rule consistency and interpretability), and integrity assurance (proof correctness and immutability) are interdependent in real compliance operations. A model with high AUC but weak explanation support may be difficult to defend in audit review. Similarly, a robust blockchain ledger without meaningful anomaly semantics provides little operational guidance. UANSA aligns with this multi-criteria perspective by making detection, explanation, uncertainty, and integrity first-class outputs.

At the same time, open research questions remain. First, several studies rely on different threat models and infrastructure assumptions, making direct comparison difficult [11], [17], [20], [24]. Second, newer neuro-symbolic and agent-based methods [4], [7], [8] raise opportunities for adaptive policy reasoning but need stronger benchmarking in regulated KYC settings. Third, while blockchain-backed auditing strengthens trust, scalability, latency, and cost trade-offs still require context-specific tuning, especially for high-throughput cloud environments [21], [22], [25].

### Conclusion

The literature demonstrates substantial advances in both neuro-symbolic intelligence and blockchain-enabled integrity auditing, but integrated systems for compliance-grade cloud-KYC auditing remain relatively underdeveloped. UANSA contributes to this space by combining uncertainty-aware anomaly detection, deterministic symbolic reasoning, and Merkle-based tamper-evident verification into one coherent pipeline. Framed against prior work [1]–[26], the project’s core significance lies in end-to-end operationalization: it turns conceptual desiderata from the literature—accuracy, explainability, and trustworthiness—into a deployable auditing workflow.

---

### References used in this review

[1]–[26] Correspond to the bibliography entries provided by the author in the manuscript draft.
