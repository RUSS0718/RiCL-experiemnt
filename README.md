# PACT — Risk-Controlled Adaptive Test-Time Scaling for LLM Reasoning

**Working paper title** · *Who Wins, and Should We Answer? Exact Stopping for Selective LLM Reasoning*

[Paper narrative](docs/PAPER_STORY_PACT.md) · [Method and proofs](docs/METHOD_ALIGNMENT_PACT.md) · [PR #80 evidence audit and experiment design](docs/PR80_AUDIT_PACT.md) · [Reports](docs/README.md)

## 1. What can a selective reasoning system skip?

An upper bound on attainable support lets a system abstain as soon as no remaining continuation can satisfy its acceptance rule. For prefix-stable TPCS with bounded individual scores, the bound at sample count $j$ is $(W_1(j)+H-j)/(H+m)$, where $H$ is the maximum sample count. This applies to a fixed terminal decision as well as to an adaptive policy. A locked winner can still fall short of the terminal acceptance threshold. Conversely, all reachable winners may fall short even if the winner is unknown. The [exact terminal replay](scripts/pact_terminal_audit.py) checks both conditions. Adaptive early answers can change coverage and error rates.

At a common threshold with `2→4→8` and $m\ge1$, early-answer and early-abstention savings are disjoint on each path. The [proof and counterexample](docs/METHOD_ALIGNMENT_PACT.md) give the scope of this statement. A population risk certificate requires a separately validated policy, independent calibration groups and matching deployment conditions.

## 2. Evidence through PR #80

| Comparison | Observation | Interpretation |
| --- | --- | --- |
| [Fixed operating point replay](scripts/audit_pact_pr80.py) | Early abstention alone saved 24.45% and 15.51% of tokens on P1 and 140-New. Combining both actions saved 49.23% and 51.96%. | Same stored paths, original sample indices, B3 threshold 0.6368. Five of six additional answers were incorrect. |
| [Decision-preserving replay](scripts/pact_terminal_audit.py) | With a sixth-sample checkpoint the exact terminal policy saved 30.79% and 22.74%, with identical answers and abstentions. | At 2/4/6/8 with the same B3 cutoff, the adaptive policy saved 51.69% and 54.46%. Eight of its ten extra answers were wrong. The row above uses 2/4/8. |
| [Hard-201 development audit](docs/PR80_AUDIT_PACT.md) | At α=0.10, the TPCS coverage gap changed from +4.91 to +1.26 pp after free fallback and enabling early abstention for the reference. | Rebuilding the envelope gave a conditional bootstrap interval of [−0.12, +2.93] pp. |
| [P1](results/pact_p1_blind120/PACT_P1_BLIND120_REPORT.md) | The selected `Tri2468_m0.5` had zero coverage at α=0.05, 0.10, 0.15. | Subsequent `Tri248_m1.0` results use a different configuration. |
| [E1](results/pact_mechanism_suite/PACT_MECHANISM_SUITE_REPORT.md) | Across 21 cells, the shrinkage coverage gap to Mono10 ranged from −5.09 to +85.46 pp, median +3.48 pp. | Grid size, threshold shape and testing level all matter. |
| [B3 v2](results/pact_b3_v2_batch_throughput/PACT_B3_V2_REPORT.md) | In a single 30-question batch the adaptive arm used 48.75% fewer tokens than K8 and 6.95% more than K4. | The fixed arms were ranked after generation for a matched-coverage diagnostic. Retry cost is estimated. |

The offline comparison uses a descriptive upper concave envelope with the free `ABSTAIN_0` anchor. The [audit](docs/PR80_AUDIT_PACT.md) identifies shared questions, protocol changes, empty-acceptance cases and follow-up comparisons.

---

## 3. Repository Structure

```text
RiCL-woDAG-v2/
├── src/ricl_experiment/
│   ├── pact/                              # Core PACT package (router, verifier, support, post-hoc calibration, baselines, evaluation)
│   ├── wodag_v2/                          # Compatibility layer (18-dim trace features, LoRA-PRM bridge, Track 2 replay)
│   ├── evaluation/                        # Deterministic closed-answer grading & trustworthy risk-coverage metrics
│   ├── datasets/                          # Frozen snapshot manifests & group-disjoint splits
│   └── ...                                # Shared runtime, config & utilities
├── scripts/
│   ├── pact_terminal_audit.py            # Weighted winner and selective stopping checks
│   ├── audit_pact_pr80.py                 # Fixed-policy replay and optional Track 1 cost audit
│   ├── run_pact_p0_frontier.py            # P0 Iso-cost frontier (upper concave hull, Fixed40 LTT, pruning exactness)
│   ├── eval_pact_p1_blind120.py           # P1 BlindOmniCert-120 evaluation
│   ├── eval_pact_b1_blind260.py           # B1 BlindOmniCert-260 / 140-New evaluation
│   ├── run_pact_tierA_stress_suite.py     # Tier-A cross-verifier, score-agnostic & BlindMath-220 stress suite
│   ├── run_pact_ab_refinement_suite.py    # A1/A2/B2/B3 calibration, score-agnostic, homogeneous & delta sensitivity
│   ├── run_pact_mechanism_suite.py        # E1 (DoF–Power), E2a (Tail), E2b (Stopping-Time), E3 (B3 v2 live audit)
│   ├── run_pact_b3_v2_batch_throughput.py # Live 3-arm concurrent online benchmark (Fixed-K4 / CertPACT / Fixed-K8)
│   └── ...                                # Data prep, PRM service & earlier phase suites
├── results/
│   ├── pact_p0_frontier/                  # P0 frontier reports & JSONs
│   ├── pact_p1_blind120/                  # P1 blind 120 reports & JSONs
│   ├── pact_b1_blind260/                  # B1 blind 260 reports & JSONs
│   ├── pact_tierA_stress/                 # Tier-A stress suite reports & JSONs
│   ├── pact_ab_refinement/                # A1/A2/B2/B3 refinement reports & JSONs
│   ├── pact_mechanism_suite/              # E1–E3 mechanism suite reports & JSONs
│   ├── pact_b3_v2_batch_throughput/       # Live 3-arm online logs & reports
│   └── track2-frozen200/                  # READ-ONLY frozen 200-problem baseline archive
├── docs/
│   ├── PR80_AUDIT_PACT.md                # Review, replay tables and proposed replication
│   ├── PAPER_STORY_PACT.md                # Paper narrative, claims & verified evidence ledger (v3)
│   ├── METHOD_ALIGNMENT_PACT.md           # Formal theorems, statistical specs & calibration contracts (v3)
│   └── README.md                          # Documentation & report index
└── tests/                                 # 7 offline unit test suites (64 tests, zero external data/API dependencies)
```

---

## 4. Offline Reproduction & Verification (0 API / 0 GPU)

```powershell
# 1. Install dependencies & run full offline unit tests (64 tests)
uv sync --frozen
$env:OPENBLAS_NUM_THREADS = "1"; $env:OMP_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -m pytest -q

# 2. Run built-in adversarial & statistical self-tests
.\.venv\Scripts\python.exe scripts\run_pact_tierA_stress_suite.py --self-test
.\.venv\Scripts\python.exe scripts\eval_pact_b1_blind260.py --self-test
.\.venv\Scripts\python.exe scripts\run_pact_ab_refinement_suite.py --self-test

# 3. Replay stored offline paths at the original B3 v2 threshold
.\.venv\Scripts\python.exe -B scripts\audit_pact_pr80.py
.\.venv\Scripts\python.exe -B -W ignore::SyntaxWarning scripts\audit_pact_pr80.py --permutations

# Optional Track 1 diagnostic. Supply local gate0a metadata and OOF scores via --meta and --scores.
.\.venv\Scripts\python.exe -B -W ignore::SyntaxWarning scripts\audit_pact_pr80.py --hard201

# 4. Regeneration requires local score caches and writes reports, including the P0 lock.
# Use an isolated copy with the appropriate experiment gates satisfied.
.\.venv\Scripts\python.exe scripts\run_pact_p0_frontier.py
.\.venv\Scripts\python.exe scripts\eval_pact_p1_blind120.py
.\.venv\Scripts\python.exe scripts\eval_pact_b1_blind260.py
.\.venv\Scripts\python.exe scripts\run_pact_tierA_stress_suite.py
.\.venv\Scripts\python.exe scripts\run_pact_ab_refinement_suite.py
.\.venv\Scripts\python.exe scripts\run_pact_mechanism_suite.py
```

For live online runs (e.g. `run_pact_b3_v2_batch_throughput.py`), API credentials are loaded exclusively from environment variables (`API_KEY_GUO`, `BASE_URL`) and are never stored in this repository.
