# PACT — Risk-Controlled Adaptive Test-Time Scaling for LLM Reasoning

> **Paper Title:** *Escalate When Necessary, Prune When Futile: Risk-Controlled Adaptive Test-Time Scaling for LLM Reasoning*  
> **Active Branch:** `feat/pact-architecture` (Repository: `RUSS0718/RiCL-experiemnt`)  
> **Single Source of Truth:** [docs/PAPER_STORY_PACT.md](docs/PAPER_STORY_PACT.md) · [docs/METHOD_ALIGNMENT_PACT.md](docs/METHOD_ALIGNMENT_PACT.md) · [docs/README.md](docs/README.md)

**PACT** (*Prefix-Causal Adaptive Test-Time Scaling*, with certified instantiation **CertPACT**) addresses the core question after fixed-budget selective reasoning (e.g., RISC): **when generating reasoning candidates is itself computationally expensive, how can we adaptively decide how many samples to draw while maintaining finite-sample selective-risk control and zero accuracy loss from early abstention?**

---

## 1. Core Mechanisms & Theoretical Results

1. **Cross-Scale Confidence Mismatch & Sample-Count-Aware Shrinkage (Theorem 2 — $\text{Beta}(0, m)$ & DoF–Power Trade-off)**
   - Unshrunk prefix confidence ($m=0$) suffers severe small-sample tail contamination: `73%–100%` of top-tail errors arise from the shallowest tier ($K=2$ heterogeneous / $K=1$ homogeneous, up to $2.5\times$ higher high-score error rate than $K=4$).
   - Applying 1-DoF sample-count-aware shrinkage $S_k = \frac{W_k}{k+m}$ ($m=1$) cuts shallow-tier top-tail error share to **`0%`**, acts as a structural cross-tier threshold schedule $\tau(1 + m/k)$, and preserves finite-sample LTT statistical power against 3-DoF monotone grids (`Mono_Grid10`, **`+11.7pp ~ +85.5pp`**, $p < 0.001$) and split calibration (`SplitCal_Off`, **`+8.7pp ~ +86.4pp`**).
   - Generalizes directly to **single-model homogeneous adaptive scaling** (`1→2→4`, DeepSeek-only & Qwen3-8B-only): `m=1` improves coverage by up to **`+78.88pp`** over `m=0`, and apples-to-apples `CertRISCAdd_Homo` outperforms the fixed-budget upper concave hull (`Homo_RISC_Add_Hull`) by **`+1.29pp ~ +16.43pp`** while saving **`5%–57%`** tokens at matched coverage.

2. **Universal Exact Futility Pruning (Lemma 1 & Theorem 1 + Corollaries 1a–1c)**
   - Rather than guessing whether future samples will help, PACT proves algebraically at tier $t$ whether the maximum attainable final score $\mathrm{UB}_t$ can ever reach the calibrated acceptance threshold $\tau^*$. Whenever $\mathrm{UB}_t < \tau^*$, PACT immediately halts expansion and abstains with **provably zero change** to the final accepted set.
   - Applies to any bounded prefix-weighted score family (TPCS, RISC-Add, PRM-Weighted, CISC), with both an assumption-free `Strict` upper bound and a cluster-level bound. Audited across **172/172 formal configurations**: **`0` acceptance mismatches, `0` correctness mismatches (`0.0000%` violation rate)**, saving **`17%–87%`** wasted expansion tokens.

3. **Selective-Risk FST Cold-Start Trap & Valid Split-FST (Remark 3)**
   - Under selective risk ($\hat{R}(\tau) = 0/0$), strictly valid no-skip Fixed-Sequence Testing (`FST_Naive_NoSkip`) fails at the zero-coverage boundary and collapses to **`0.0%` coverage on `40/40` cells**.
   - `Split_FST_Fixed40` uses a disjoint `25%` group-level pilot to choose a valid warm-start testing order and certifies on the remaining `75%` without skipping or data-peeking, unlocking tight-$\alpha$ coverage (`BeyondAIME@0.10/0.12`: **`77.2% / 78.9%`**, `frozen200@0.08`: **`96.1%`**, `BlindOmniCert-260@0.12/0.15`: **`53.8% / 70.5%`**) at `99%–100%` empirical risk-control satisfaction.

---

## 2. Verified Headline Results (PACT v3 Audit-Clean)

All primary offline numbers use the corrected **upper concave hull** (`cross >= -1e-12` with always-feasible `("ABSTAIN_0", 0.0, 0.0)` anchor), strictly **data-independent fixed candidate grid** (`Bonf_Fixed40`, $U_{\max} = K_L / (K_L + m)$), and arrival-order interleaved prefixes matching online execution.

| Evaluation Suite | Key Metric / Comparison | Verified Result | Report |
| :--- | :--- | :--- | :--- |
| **E1 · DoF–Power Mechanism** | 1-DoF `Shrink_m1` vs. 3-DoF `Mono_Grid10` (`Bonf_Fixed40`) | **`+11.7pp ~ +85.5pp`** (`p < 0.001` across Het & Homo) | [PACT_MECHANISM_SUITE_REPORT.md](results/pact_mechanism_suite/PACT_MECHANISM_SUITE_REPORT.md) |
| **E2a · Tail Contamination** | Top-tail (`85%·U_max`) shallow-tier error share (`m=0` → `m=1`) | **`73%–100%` → `0%`** | [PACT_MECHANISM_SUITE_REPORT.md](results/pact_mechanism_suite/PACT_MECHANISM_SUITE_REPORT.md) |
| **B2 · Homogeneous Scaling (`1→2→4`)** | `CertRISCAdd_Homo` vs. `Homo_RISC_Add_Hull` (apples-to-apples) | **`+1.29pp ~ +16.43pp`**, **`5%–57%`** matched-cov token saving | [PACT_AB_REFINEMENT_REPORT.md](results/pact_ab_refinement/PACT_AB_REFINEMENT_REPORT.md) |
| **A1 · Tight-$\alpha$ Calibration** | `FST_Naive_NoSkip` vs. valid `Split_FST_Fixed40` | `0.0%` on `40/40` → **`53.8%–96.1%`** (`99%–100%` control) | [PACT_AB_REFINEMENT_REPORT.md](results/pact_ab_refinement/PACT_AB_REFINEMENT_REPORT.md) |
| **P0 / Tier-A / B1 · Exact Pruning** | Formal decision-invariance audit across all suites | **`172/172` configs, `0/0` mismatches (`0.0000%`)** | [PACT_TIERA_STRESS_REPORT.md](results/pact_tierA_stress/PACT_TIERA_STRESS_REPORT.md) |
| **B3 v2 · Live 3-Arm Concurrency** | `30` blind Omni-MATH, `8` slots, matched `70%` cov & `19.05%` risk | **`-48.75%`** tokens vs. `Fixed-K8` (`-47.21%` worst-case retry); 29-prob makespan `2453.6s ≈ Fixed-K4 (2480.2s)` | [PACT_B3_V2_REPORT.md](results/pact_b3_v2_batch_throughput/PACT_B3_V2_REPORT.md) |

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

# 3. Reproduce all PACT v3 primary & mechanism reports offline (seed=42)
.\.venv\Scripts\python.exe scripts\run_pact_p0_frontier.py
.\.venv\Scripts\python.exe scripts\eval_pact_p1_blind120.py
.\.venv\Scripts\python.exe scripts\eval_pact_b1_blind260.py
.\.venv\Scripts\python.exe scripts\run_pact_tierA_stress_suite.py
.\.venv\Scripts\python.exe scripts\run_pact_ab_refinement_suite.py
.\.venv\Scripts\python.exe scripts\run_pact_mechanism_suite.py
```

For live online runs (e.g. `run_pact_b3_v2_batch_throughput.py`), API credentials are loaded exclusively from environment variables (`API_KEY_GUO`, `BASE_URL`) and are never stored in this repository.
