# PACT Documentation & Result Index

`PACT v5 (WP-16 & WP-17 Closeout)` · *Who Wins, and Should We Answer? Exact Stopping and Risk-Controlled Adaptive Sampling for LLM Reasoning*

---

## 1. Core Paper & Method Specifications (Single Source of Truth)

| Document | Scope |
| :--- | :--- |
| **[WP17_CLOSEOUT_PACT.md](WP17_CLOSEOUT_PACT.md)** | **WP-17 Final Closeout Ledger (#83 / PR #82)**: audit fixes (`F1–F7`), Directions `A–E` + live `B3/D3` & `Dir E` crossover, Stage 2 `Batch 1–6` confirmatory matrix (`1,300` problems + `K=32`), negative results & counterexamples, and hypothesis verdicts. |
| **[PAPER_STORY_PACT.md](PAPER_STORY_PACT.md)** | Main paper thesis (winner lock vs. selective acceptance decoupling), abstract, WP-16 empirical ledger, literature boundaries & 3-step deployment rule. |
| **[METHOD_ALIGNMENT_PACT.md](METHOD_ALIGNMENT_PACT.md)** | Formal theorems (`Lemma 1`, `Theorem 1`, `Corollaries 1a–1d`, `Propositions 2–4`), `WP-16-v1` symmetric protocol, `Split_FST_Fixed40`, upper concave hull & `P2-A/B` predictors. |
| **[PR80_AUDIT_PACT.md](PR80_AUDIT_PACT.md)** | Complete Issue #81 → WP-16 audit closure, provenance & portable cache manifest, historical table counts, pathwise replays & confirmatory design summary. |

---

## 2. Experiment Suites & Results

| Suite | Report | Summary |
| :--- | :--- | :--- |
| **WP-17 Closeout & Stage 2 Confirmatory** | [results/pact_wp17/stage2_confirmatory/STAGE2_CONFIRMATORY_REPORT.md](../results/pact_wp17/stage2_confirmatory/STAGE2_CONFIRMATORY_REPORT.md) | Independent 5-cohort Stage 2 (`Batch 1–5`, `N=1,300`), `K=2→32` (`Batch 6`), pooled meta-eval (`+15.08 C100`), plus Directions `A–E` ([WP17_CLOSEOUT_PACT.md](WP17_CLOSEOUT_PACT.md)). |
| **WP-16 Confirmatory Suite (Primary)** | [results/pact_wp16/PACT_WP16_REPORT.md](../results/pact_wp16/PACT_WP16_REPORT.md) | Full `P0-A` (1,109 dedup + lock), `P0-B` (110,240 checks `0` mismatch + net GPU cost), `P0-C` (joint `M=80` symmetric + 3-axis orthogonal), `P1` (modern `ESC/ASC/ReASC/DualThr` LTT), `P2` (LODO predictors & 378-scenario selector). |
| **WP-16 Budget & Queue Ablation** | [results/pact_wp16/PACT_WP16_MODERN_BUDGET_QUEUE_REPORT.md](../results/pact_wp16/PACT_WP16_MODERN_BUDGET_QUEUE_REPORT.md) | 6-arm unified LTT comparison under `0.55x–0.85x` token caps + discrete-event synchronization-barrier ablation over 36 live `K=8` traces. |
| **B3 v3 5-Arm Live Concurrency** | [results/pact_b3_v3_randomized_live/PACT_B3_V3_5ARM_REPORT.md](../results/pact_b3_v3_randomized_live/PACT_B3_V3_5ARM_REPORT.md) | Completed 36-problem Double-Latin-Square live run across `C ∈ {4,8}` (`Full-PACT`, `Exact-Stop`, `ReASC_LTT`, `DualThr_LTT`, `Fixed-K8`, `180` evaluations, `0` errors). |
| **Mechanism Suite (E1–E3)** | [results/pact_mechanism_suite/PACT_MECHANISM_SUITE_REPORT.md](../results/pact_mechanism_suite/PACT_MECHANISM_SUITE_REPORT.md) | Candidate grid degrees of freedom, tail diagnostics, stopping depth & post-hoc live reconciliation. |
| **P0 Frontier** | [results/pact_p0_frontier/PACT_P0_FRONTIER_REPORT.md](../results/pact_p0_frontier/PACT_P0_FRONTIER_REPORT.md) | Core datasets under monotone upper concave hull & `Bonf_Fixed40` (with `--overwrite-lock` protection). |
| **P1 BlindOmniCert-120** | [results/pact_p1_blind120/PACT_P1_BLIND120_REPORT.md](../results/pact_p1_blind120/PACT_P1_BLIND120_REPORT.md) | Grouped 60/60 evaluation & zero-cost uncertified fallback baseline. |
| **B1 BlindOmniCert-260** | [results/pact_b1_blind260/PACT_B1_BLIND260_REPORT.md](../results/pact_b1_blind260/PACT_B1_BLIND260_REPORT.md) | Expanded `BlindOmniCert-260` & `B1_New140` evaluation with `Strict` bounds. |
| **Tier-A Stress Suite** | [results/pact_tierA_stress/PACT_TIERA_STRESS_REPORT.md](../results/pact_tierA_stress/PACT_TIERA_STRESS_REPORT.md) | Cross-verifier (`Raw Qwen Math PRM`, `LoRA-PRM`, `ReasonFlux`, `Llama`), score-agnostic & `BlindMath-220` stress evaluation. |
| **A/B Refinement Suite** | [results/pact_ab_refinement/PACT_AB_REFINEMENT_REPORT.md](../results/pact_ab_refinement/PACT_AB_REFINEMENT_REPORT.md) | `Split_FST_Fixed40`, score-agnostic extensions, homogeneous `1→2→4` scaling & $\delta$ sensitivity. |
| **B3 v2 Online Throughput** | [results/pact_b3_v2_batch_throughput/PACT_B3_V2_REPORT.md](../results/pact_b3_v2_batch_throughput/PACT_B3_V2_REPORT.md) | Live 30-problem 8-slot 3-arm execution (`Fixed-K4` / `CertPACT` / `Fixed-K8`). |
| **Read-Only Baseline** | [results/track2-frozen200/](../results/track2-frozen200/) | Protected frozen 200-problem baseline archive (immutable). |
