# PACT — Exact Stopping & Risk-Controlled Adaptive Test-Time Scaling for LLM Reasoning

**Working Paper Title** · *Who Wins, and Should We Answer? Exact Stopping and Risk-Controlled Adaptive Sampling for LLM Reasoning*

[Paper Narrative (`PAPER_STORY_PACT.md`)](docs/PAPER_STORY_PACT.md) · [Method & Formal Proofs (`METHOD_ALIGNMENT_PACT.md`)](docs/METHOD_ALIGNMENT_PACT.md) · [PR #80 → WP-16 Audit & Evidence Ledger (`PR80_AUDIT_PACT.md`)](docs/PR80_AUDIT_PACT.md) · [WP-16 Comprehensive Report](results/pact_wp16/PACT_WP16_REPORT.md) · [Documentation Index](docs/README.md)

---

## 1. Core Thesis: Winner Lock vs. Selective Acceptance Decoupling

In selective LLM test-time scaling, **determining which candidate wins a vote** ($D_t$) and **determining whether the system should answer at all** ($J_t$) decouple along the sampling trajectory:
- Before a plurality winner even locks, bounded reachable support bounds ($W_1(K_t)+H-K_t < T$) can prove that **no completion will clear the selective threshold**, permitting zero-loss early abstention ($J_t=1, \neg D_t$).
- Conversely, a winner may lock early while still lacking verified support to pass the selective threshold, forcing additional sampling before answering ($\neg J_t, D_t=1$).

We turn this decoupling into deterministic stopping theorems (`Theorem 1`, `Corollaries 1a–1d`, `Propositions 2–3`), a symmetric finite-sample risk-budget phase diagram (`WP-16-v1`), and leave-one-domain-out deployment predictors (`P2-A / P2-B`).

---

## 2. WP-16 Verification Highlights (`0` API / `0` GPU Reproducible)

| Stage / Suite | Scope & Protocol | Verified Empirical Result |
| :--- | :--- | :--- |
| **`P0-A` Integrity & Lock** | 8 disjoint source pools (`Hard-201`, `frozen200`, `GPQA-Diamond`, `fresh2025`, `BlindDeepMath-100`, `Blind2026-90`, `P1_Blind120`, `B1_New140`) | **`1,109` unique GIDs & SHA-256 prompt fingerprints audited -> `0` GID overlaps, `0` exact duplicates, `0` `>=0.97` near-duplicates**; immutable [`wp16_protocol_lock.json`](results/pact_wp16/wp16_protocol_lock.json) + portable [`hard201_oof_cache`](results/pact_wp16/hard201_oof_cache/SHA256SUMS.json) |
| **`P0-B` Exact-Stop & Net Cost** | 10 Het + 11 Homo + 200 multi-order permutations; RTX 4080S GPU PRM timing (`187.5 ms/trace`) | **`110,240` path-threshold checks -> `0` mismatches (`0.0000%`)**; `m=1.0` additivity violations = `0` (`m=0.5` overlap confirmed); `Exact-Stop (2→4→6→8)` saves **`24.93%`** tokens on `Pooled-Math-911` and **`43.74%`** on `GPQA-Diamond` (**`22.57%–43.61%`** net savings after verifier latency at $c_v/c_g=0.002$) |
| **`P0-C` Symmetric Head-to-Head (`M=80`)** | `Pooled-Math-911` (455 cal / 456 eval), `Bonf_Fixed40`, zero-cost uncertified fallback, orthogonal shape/level/protocol | **Unconstrained ($\alpha=0.10$)**: `Exact-Stop` reaches `77.63` vs `Full-PACT` `70.18` C100 (`4.58%` vs `5.04%` risk). **Budget-capped (`0.65x Full`)**: `Full-PACT` stays feasible and gains **`+18.64 / +27.41 / +30.70` C100 ($p<0.001$)** over `Exact-Stop` at $\alpha=0.10/0.12/0.15$; `Split_FST_Fixed40` recovers $\alpha=0.08$ C100 to `70.18` (`Full-PACT`) / `78.73` (`Exact-Stop`) |
| **`P1` Modern Baselines (`Unified LTT @ M=40` & Budgets)** | Head-to-head against `ESC_LTT`, `ASC_LTT`, `ReASC_LTT`, `DualThr_LTT` across Science, GLM5.3, Llama-PRM, ReasonFlux PRM, Homo `1→2→4`, and `0.55x–0.85x` caps | On **`GPQA-Diamond` ($\alpha=0.10/0.15$)**, `Full-PACT` (`72.73 / 89.90` C100) and `Exact-Stop` (`71.72 / 84.85`) lead `ESC_LTT` (`0.00 / 70.71`), `ASC_LTT` (`56.57 / 82.83`), `ReASC_LTT` (`71.72 / 84.85`), and `DualThr_LTT` (`0.00 / 77.78`); under **`0.55x–0.85x` budget caps & shift** (`GPQA @ 0.15`, `RF_7B @ 0.10`, `Homo DS @ 0.65x`), `Full-PACT` is the sole policy that remains certified and dominant |
| **`P2` LODO Cost & 3-Way Selection** | Unseen `2→4→6→8` `(C_V-C_S)/C_full` from $K\le4$ prefixes (`P2-A`); `378` LODO 3-way scenarios (`P2-B`) | **`Decomp_LODO_Calib`** achieves lowest MAE (**`7.85 pp`** vs `Agreement_Only` `9.52`, `Source_Domain_Mean` `9.83`, `Direct_Pilot_248Mean` `10.47`), tracking extreme opposite signs (`GPQA +32.01%` vs `+32.50%`, `fresh2025 -0.68%` vs `-13.31%`). **`PACT_StructuredSelector`** slashes regret from `44.04–46.95 pp` (static defaults) to **`0.71 pp`** (`69.59` C100, `0.00%` risk violation; **`0.49 pp`** with `Direct_Pilot_Winner`) |
| **`B3 v2 / v3` Live 5-Arm Concurrency** | Live 30-problem `B3 v2` + **36-problem Double-Latin-Square 5-arm `B3 v3`** (`C ∈ {4,8}`, Colab L4 BF16 LoRA-PRM, `180` live runs, `0` errors) | On `B3 v3` (`τ=0.6368`), `Full-PACT` matches `Exact-Stop` & `Fixed-K8 (Selective)` accuracy (**`80.6%` cov, `89.66%` accepted acc, `72.22` C100** vs `80.56%` unselective `K8` raw acc) while cutting billed tokens by **`51.30%`**, requests by **`57.64%`**, makespan by **`18.4%`** (`+22.6%` throughput overall / `1.60×` at `C=4`), and `P50` by **`65.8%`** (`DualThr_LTT` hits `13.33%` excess risk; `ReASC_LTT` reaches `75.00` C100 in-domain math). Queue barrier ablation dissects `C ∈ {2,4,8,16}` |

---

## 3. Repository Structure

```text
RiCL-woDAG-v2/
├── src/ricl_experiment/
│   ├── pact/                                  # Core PACT package (router, verifier, support, calibration, baselines)
│   ├── wodag_v2/                              # Compatibility layer (18-dim trace features, LoRA-PRM bridge)
│   ├── evaluation/                            # Deterministic closed-answer grading & risk-coverage metrics
│   └── datasets/                              # Frozen snapshot manifests, normalization & group-disjoint splits
├── scripts/
│   ├── wp16_evaluators.py                     # Exact-Stop, Corollary 1c/1d, Prop 2/3 & unified LTT modern baselines
│   ├── wp16_experiments.py                    # Stage P0-B, P0-C, P1, P2-A (causal LODO) & P2-B (3-way selector)
│   ├── run_pact_wp16_suite.py                 # WP-16 CLI runner (--stage p0a..p2, render, all; --self-test)
│   ├── run_pact_wp16_modern_budget_and_queue.py # 6-arm modern budget caps + discrete-event barrier queue ablation
│   ├── run_pact_b3_v3_randomized_live.py      # Double-Latin-Square live runner (Exact-Stop / Full-PACT / Fixed-K8)
│   ├── run_pact_b3_v3_modern_arms.py          # Live ReASC_LTT & DualThr_LTT concurrent runner + 5-arm report
│   ├── pact_terminal_audit.py                 # Exact weighted winner & terminal selective stopping verifier
│   ├── audit_pact_pr80.py                     # Fixed-threshold replay & portable Hard-201 audit
│   ├── run_pact_p0_frontier.py                # P0 frontier & immutable lock guard (--overwrite-lock)
│   ├── eval_pact_p1_blind120.py               # BlindOmniCert-120 evaluation & dynamic header
│   ├── eval_pact_b1_blind260.py               # BlindOmniCert-260 & B1_New140 suite
│   ├── run_pact_tierA_stress_suite.py         # Cross-verifier, score-agnostic & BlindMath-220 suite
│   ├── run_pact_ab_refinement_suite.py        # A1/A2/B2/B3 FST, homogeneous & delta sensitivity suite
│   └── run_pact_mechanism_suite.py            # E1 (DoF–Power), E2 (Tail & Depth), E3 (B3 v2 log audit)
├── results/
│   ├── pact_wp16/                             # Confirmatory WP-16 reports, 6-arm budget/barrier report, lock & dedup manifest
│   ├── pact_b3_v3_randomized_live/            # Completed 5-arm Double-Latin-Square live logs, traces & unified report
│   ├── pact_p0_frontier/ .. pact_b3_v2_batch_throughput/
│   └── track2-frozen200/                      # READ-ONLY frozen 200-problem baseline archive
├── docs/                                      # PACT v4 (WP-16 + B3 v3) paper story, theorems, audit & index
└── tests/                                     # 9 offline unit test suites (74 tests, zero external API/data deps)
```

---

## 4. Offline Reproduction & Verification (`0` API / `0` GPU)

```powershell
# 1. Install environment & run all 74 offline unit tests + lint
uv sync --frozen
$env:OPENBLAS_NUM_THREADS = "1"; $env:OMP_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -B -m pytest -q
.\.venv\Scripts\ruff.exe check scripts/wp16_evaluators.py scripts/wp16_experiments.py scripts/run_pact_wp16_suite.py scripts/run_pact_b3_v3_randomized_live.py scripts/run_pact_b3_v3_modern_arms.py scripts/run_pact_wp16_modern_budget_and_queue.py tests/test_pact_wp16.py

# 2. Run built-in WP-16 & B3 v3 mock parity self-tests + replay audits (uses portable Hard-201 cache)
.\.venv\Scripts\python.exe -B scripts\run_pact_wp16_suite.py --self-test
.\.venv\Scripts\python.exe -B scripts\run_pact_b3_v3_randomized_live.py --dry-run-mock
.\.venv\Scripts\python.exe -B scripts\run_pact_b3_v3_modern_arms.py --dry-run-mock
.\.venv\Scripts\python.exe -B scripts\audit_pact_pr80.py
.\.venv\Scripts\python.exe -B -W ignore::SyntaxWarning scripts\audit_pact_pr80.py --hard201

# 3. Regenerate the complete WP-16 confirmatory suite + 6-arm budget/queue report + 5-arm B3 v3 summary
.\.venv\Scripts\python.exe -B scripts\run_pact_wp16_suite.py --stage all
.\.venv\Scripts\python.exe -B -W ignore::SyntaxWarning scripts\run_pact_wp16_modern_budget_and_queue.py
.\.venv\Scripts\python.exe -B scripts\run_pact_b3_v3_modern_arms.py --summarize-only
```

Live API runs (`run_pact_b3_v3_randomized_live.py`, `run_pact_b3_v3_modern_arms.py`) load provider credentials strictly from environment variables (`API_KEY_GUO`, `SO_1`..`SO_4`, `PRM_AUTH_TOKEN`) and never store secrets in this repository.
