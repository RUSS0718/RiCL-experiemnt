# PACT Documentation & Result Index

PACT v3 · *Who Wins, and Should We Answer? Exact Stopping for Selective LLM Reasoning* · [PR #80 audit](PR80_AUDIT_PACT.md)

---

## 1. Core Paper & Method Specifications (Single Source of Truth)

| Document | Scope |
| :--- | :--- |
| **[PAPER_STORY_PACT.md](PAPER_STORY_PACT.md)** | ACL paper narrative, winner stability, selective stopping, matched comparisons and limits of the evidence. |
| **[METHOD_ALIGNMENT_PACT.md](METHOD_ALIGNMENT_PACT.md)** | Reachable bounds, pathwise cost and risk decompositions, calibration assumptions, fixed grids and split FST. |
| **[PR80_AUDIT_PACT.md](PR80_AUDIT_PACT.md)** | Full-table comparisons, operating point replay, attribution, power and follow-up design. |

---

## 2. PACT v3 experiment reports

| Suite | Report | Summary |
| :--- | :--- | :--- |
| **Mechanism Suite (E1–E3)** | [results/pact_mechanism_suite/PACT_MECHANISM_SUITE_REPORT.md](../results/pact_mechanism_suite/PACT_MECHANISM_SUITE_REPORT.md) | Candidate grids, tail diagnostics, stopping depth and post-hoc live cost comparisons. |
| **P0 Frontier** | [results/pact_p0_frontier/PACT_P0_FRONTIER_REPORT.md](../results/pact_p0_frontier/PACT_P0_FRONTIER_REPORT.md) | Core datasets (`Hard-201`, `Track2-Frozen200`, `GPQA`, `BeyondAIME`) under corrected upper concave hull and `Bonf_Fixed40`. |
| **P1 BlindOmniCert-120** | [results/pact_p1_blind120/PACT_P1_BLIND120_REPORT.md](../results/pact_p1_blind120/PACT_P1_BLIND120_REPORT.md) | Grouped 60/60 calibration and evaluation, separate threshold transfer and online results. |
| **B1 BlindOmniCert-260** | [results/pact_b1_blind260/PACT_B1_BLIND260_REPORT.md](../results/pact_b1_blind260/PACT_B1_BLIND260_REPORT.md) | Expanded `BlindOmniCert-260` and newly collected `140-New` split (including `Strict` pruning with fixed bounded weights). |
| **Tier-A Stress Suite** | [results/pact_tierA_stress/PACT_TIERA_STRESS_REPORT.md](../results/pact_tierA_stress/PACT_TIERA_STRESS_REPORT.md) | Cross-verifier (`Raw Qwen Math PRM`, `Adapted LoRA-PRM`, `ReasonFlux`, `Llama`), score-agnostic (`TPCS`, `RISC-Add`, `Strict`), and `BlindMath-220` stress test. |
| **A/B Refinement Suite** | [results/pact_ab_refinement/PACT_AB_REFINEMENT_REPORT.md](../results/pact_ab_refinement/PACT_AB_REFINEMENT_REPORT.md) | A1 (`Bonf_Fixed40` / `FST_Naive_NoSkip` / `Split_FST_Fixed40`), A2 (score-agnostic & joint selection), B2 (homogeneous `1→2→4` scaling on DS-only & Q38-only), B3 ($\delta$-sensitivity & concurrency sim). |
| **B3 v2 Online Throughput** | [results/pact_b3_v2_batch_throughput/PACT_B3_V2_REPORT.md](../results/pact_b3_v2_batch_throughput/PACT_B3_V2_REPORT.md) | Live 3-arm concurrent online evaluation (`Fixed-K4` / `CertPACT` / `Fixed-K8`, 30 Omni-MATH questions reused from P1, 8 concurrent slots). |
| **Read-Only Baseline** | [results/track2-frozen200/](../results/track2-frozen200/) | Protected frozen 200-problem dual-model baseline archive (do not modify). |
