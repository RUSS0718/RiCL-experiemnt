# PACT Documentation & Result Index

All documentation in this repository reflects the single active **PACT v3** mainline (*Escalate When Necessary, Prune When Futile: Risk-Controlled Adaptive Test-Time Scaling for LLM Reasoning*).

---

## 1. Core Paper & Method Specifications (Single Source of Truth)

| Document | Scope |
| :--- | :--- |
| **[PAPER_STORY_PACT.md](PAPER_STORY_PACT.md)** | Full ACL paper narrative, problem framing after RISC, claim–evidence ledger, E1–E3 mechanism findings, and honest boundary/limitation notes. |
| **[METHOD_ALIGNMENT_PACT.md](METHOD_ALIGNMENT_PACT.md)** | Formal statements and proofs/derivations for Lemma 1 + Theorem 1 (Universal Exact Futility Pruning & Corollaries 1a–1c), Theorem 2 ($\text{Beta}(0,m)$ shrinkage & DoF–Power trade-off), Remark 3 (Selective-Risk FST Cold-Start Trap & `Split_FST_Fixed40`), upper concave hull specification, and data-independent `Fixed40` LTT protocol. |

---

## 2. Verified PACT v3 Experiment Reports

| Suite | Report | Summary |
| :--- | :--- | :--- |
| **Mechanism Suite (E1–E3)** | [results/pact_mechanism_suite/PACT_MECHANISM_SUITE_REPORT.md](../results/pact_mechanism_suite/PACT_MECHANISM_SUITE_REPORT.md) | 1-DoF vs. 3-DoF DoF–Power (`+11.7pp ~ +85.5pp`), top-tail contamination (`73%–100% → 0%`), stopping-time risk stratification, and B3 v2 live matched-coverage / retry-billing / outlier audit. |
| **P0 Frontier** | [results/pact_p0_frontier/PACT_P0_FRONTIER_REPORT.md](../results/pact_p0_frontier/PACT_P0_FRONTIER_REPORT.md) | Core datasets (`Hard-201`, `Track2-Frozen200`, `GPQA`, `BeyondAIME`) under corrected upper concave hull and `Bonf_Fixed40`. |
| **P1 BlindOmniCert-120** | [results/pact_p1_blind120/PACT_P1_BLIND120_REPORT.md](../results/pact_p1_blind120/PACT_P1_BLIND120_REPORT.md) | Zero-shot frozen blind evaluation on `BlindOmniCert-120`. |
| **B1 BlindOmniCert-260** | [results/pact_b1_blind260/PACT_B1_BLIND260_REPORT.md](../results/pact_b1_blind260/PACT_B1_BLIND260_REPORT.md) | Expanded `BlindOmniCert-260` and newly collected `140-New` split (including assumption-free `Strict` pruning). |
| **Tier-A Stress Suite** | [results/pact_tierA_stress/PACT_TIERA_STRESS_REPORT.md](../results/pact_tierA_stress/PACT_TIERA_STRESS_REPORT.md) | Cross-verifier (`Raw Qwen Math PRM`, `Adapted LoRA-PRM`, `ReasonFlux`, `Llama`), score-agnostic (`TPCS`, `RISC-Add`, `Strict`), and `BlindMath-220` stress test. |
| **A/B Refinement Suite** | [results/pact_ab_refinement/PACT_AB_REFINEMENT_REPORT.md](../results/pact_ab_refinement/PACT_AB_REFINEMENT_REPORT.md) | A1 (`Bonf_Fixed40` / `FST_Naive_NoSkip` / `Split_FST_Fixed40`), A2 (score-agnostic & joint selection), B2 (homogeneous `1→2→4` scaling on DS-only & Q38-only), B3 ($\delta$-sensitivity & concurrency sim). |
| **B3 v2 Online Throughput** | [results/pact_b3_v2_batch_throughput/PACT_B3_V2_REPORT.md](../results/pact_b3_v2_batch_throughput/PACT_B3_V2_REPORT.md) | Live 3-arm concurrent online evaluation (`Fixed-K4` / `CertPACT` / `Fixed-K8`, 30 blind Omni-MATH problems, 8 concurrent slots). |
| **Read-Only Baseline** | [results/track2-frozen200/](../results/track2-frozen200/) | Protected frozen 200-problem dual-model baseline archive (do not modify). |
