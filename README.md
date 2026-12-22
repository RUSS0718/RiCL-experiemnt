[English](README.md) | [简体中文](README_zh.md)

# SharpPar: Parallelism Without Overshoot for Selective LLM Reasoning

> **We derive a sharp bound on how many reasoning trajectories can be sampled in parallel without overshooting the serial stopping point. We introduce SharpPar, a prefix-adaptive scheduler that attains this bound at every active prefix.**

LLM test-time scaling cuts compute by stopping early once enough trajectories agree (e.g., `VoteLock`, `ASC`, `ESC`, `ReASC`, `CISC`) or once a selective abstention gate is decided (`Exact-Select`, `Seq-Select`, `Dyadic-Select`). Running these rules in production exposes a sharp dilemma:

- **`Serial-Exact` (`B=1`):** Zero wasted calls, but prohibitive wall-clock latency (over **1 hour** per 60 problems on white-box `AIME 2024–2025`).
- **`Naive-Batch` (fixed `B`):** Fast, but irrevocable parallel waves keep running past the serial stopping point—causing **70%–95%** of problems to overshoot and distorting up to **88.7%** of batch-level stopping decisions.

**`SharpPar`** closes this gap. Without changing any stopping rule's criterion, it computes the exact **Maximum Safe Batch Size** $b^*(h_k)$ at each active prefix $h_k$ in **`0.04–0.26 ms`** on CPU, guaranteeing:
- **0 overshoot calls** and **0 decision mismatches** relative to `Serial-Exact`;
- **Tightness:** issuing $b^*(h_k) + 1$ calls admits an explicit valid continuation that overshoots;
- **DP-optimal synchronization rounds** among all overshoot-free online schedulers.

---

## Why SharpPar? (30-Second Intuition)

Suppose you sample up to `H = 8` trajectories (max concurrency `B = 4`) under a selective majority rule **`Exact-Select`**: accept only if the leading answer reaches **`T = 5`** votes, and reject early once no answer can reach `5`.

| Observed Prefix (`k` traces) | `Serial-Exact` (`B=1`) | `Naive-Batch` (`B=4`) | **`SharpPar`** (`b* = min(B, d*)`) | Why this batch size is sharp |
| :--- | :---: | :---: | :---: | :--- |
| Empty (`k=0`) | Send `1` | Send `4` | **Send `4`** (`t_min=4, d*=4`) | Even 4 invalid traces only trigger early rejection at `k=4`. |
| `A, A, A, A` (`k=4`) | Send `1` | Send `4` (**+3 overshoot** if next is `A`) | **Send `1`** (`t_min=5, d*=1`) | One more `A` hits `T=5` and accepts at `k=5`. |
| `A, A, B, B` (`k=4`) | Send `1` | Send `4` (**+2 overshoot** if next 2 fail) | **Send `2`** (`t_min=6, d*=2`) | Even 2 invalid traces force early rejection at `k=6` (before any accept at `k=7`). |

> Notice why **waiting cost** differs from **safe parallelism**: after `A, A, A, A`, bad continuations may force 3 extra waiting rounds, yet the next valid `A` stops immediately—so `SharpPar` safely dispatches `b* = 1`, not `4`.

---

## Core Method & Ablation Hierarchy

At any active prefix $h_k$, the **Sharp Bound on Overshoot-Free Parallelism** is governed by the **Safe Lookahead Radius** $d^*(h_k)$ and the **Maximum Safe Batch Size** $b^*(h_k)$:

$$d^*(h_k) := \min_{z \in \mathcal Z_{H-k}} \big[T_D(h_k \oplus z) - k\big], \qquad b^*(h_k) := \min\!\big(B,\; d^*(h_k)\big).$$

Instead of enumerating an exponential suffix tree, `SharpPar` scans checkpoints $t \in D \cap (k, H]$ with two $O(1)$ extremal probes per depth ($O(|D|)$ total):
1. **Extremal-reject probe $R_{\text{rej}}$:** append $t - k$ zero-weight invalid traces $(\text{None}, 0.0)$ to test earliest early-abstention;
2. **Extremal-accept probe $R_{\text{acc}}$:** append $t - k$ unit-weight leader traces $(c^*, 1.0)$ to test earliest accept/winner lock.

Within the cumulative-support selective policy family, winner lock ($D_t$) and selective determination ($J_t$) decouple in time—inducing a signed waiting cost $C_V - C_S$ and shifting the minimal one-step readout state from 1D vote margin $(k, W_1 - W_2)$ to the irreducible 2D state $(k, W_1, W_2)$ (while multi-step recursive updates break under any fixed Top-$L$ truncation via latent-cluster ambush). This induces a natural three-level causal readout hierarchy and ablation ladder:

$$\underbrace{\text{Static-Safe}}_{\text{Depth}} \;\leq\; \underbrace{\text{Leader-Safe}}_{\text{Depth + Leader}} \;\leq\; \underbrace{\mathbf{SharpPar}}_{\text{Sharp Bound}}.$$

---

## Headline Results

### 1. Live Frontier Blind Evaluation (`AIME-Frontier-80`, `H=32, B=8`, `Seq-Select τ=0.45`)

| Scheduler | Avg. Calls (Overshoot) | Overshoot / Mismatch | Sync Rounds ↓ | Wall-Clock Wait Mean / P50 / P95 (s) ↓ | Billed Tokens | Cost (USD) ↓ | Cov / Risk / C100 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Full-Horizon (8×4)` | 32.00 (0.00) | 0 / 0 | 4.00 | 1218.6 / 1147.3 / 2572.4 | 27.54M | \$40.30 | 87.5% / 11.43% / 77.5 |
| `Naive-Batch (B=8)` | 11.80 (**+5.31**) | **71 problems** / **88.7% batch mismatch** | 1.48 | 542.3 / 314.0 / 2129.3 | 13.79M | \$21.04 | 87.5% / 11.43% / 77.5 |
| `Static-Safe` ($\mathcal L_0$) | 7.49 (0.00) | 0 / 0 | 5.51 | 1426.5 / 139.0 / 6965.8 | 10.79M | \$17.17 | 88.8% / 11.27% / 78.8 |
| **`SharpPar` ($\mathcal L_2$, Ours)** | **6.53 (0.00)** | **0 / 0** | **2.55** | **900.3 / 128.7 / 3851.6** | **9.82M** | **\$15.24** | 88.8% / 12.68% / 77.5 |

`SharpPar` cuts synchronization rounds by **53.7%** (`-2.96`, `p=1.3e-5`) and wall-clock wait by **526.2s (-36.9%, `p=0.0026`)** over `Static-Safe`, while saving **28.8%** billed tokens (**27.6%** actual USD) over `Naive-Batch` (and **62.2%** USD vs `Full-Horizon`). Replicated on `AIME-Frontier-60` (`-1.95` rounds, `-512.8s` / `-41.0%`, `-29.9%` tokens vs `Naive-Batch`).

### 2. Plug-and-Play Compilation of External Stopping Rules

`SharpPar` wraps existing stopping rules without modifying their stopping criterion:

| External Stopping Rule | Benchmark (`H, B`) | `Naive-Batch` Overshoot (extra) | `Static-Safe` Rounds | **`SharpPar` Rounds** | Wait Saved | Overshoot / Mismatch |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `VoteLock` (Li & Li, 2026, `Qwen2.5-PRM-7B`) | `AIME-Frontier-80` (`32, 8`) | 92.5% (+4.19) | 7.313 | **4.100** | **-436.3s** | **0 / 0** |
| `ASC` (Aggarwal et al., EMNLP'23, `p=0.95`) | `Omni-Horizon-60` (`32, 8`) | — | 2.183 | **2.000** | **-49.1s** | **0 / 0** |
| `ESC-Sliding` (Li et al., ICLR'24, `w=3`) | `AIME-Frontier-80` (`32, 8`) | 85.0% (+3.93) | 6.675 | **3.400** | **-491.0s** | **0 / 0** |
| `ESC-Sliding` (Li et al., ICLR'24, `w=4`) | `AIME-Frontier-80` (`32, 8`) | 70.0% (+2.86) | 9.638 | **3.438** | **-1037.1s** | **0 / 0** |
| `ReASC` (Kim et al., ACL'26 Findings, `PRM-7B`) | `AIME-Frontier-80` (`32, 8`) | 70.0% (+3.70) | 11.300 | **3.938** | **-925.7s** | **0 / 0** |
| `CISC` (Taubenfeld et al., ACL'25 Findings, Causal) | `Olympiad-100` (`32, 8`) | — | 1.440 | **1.370** | — | **0 / 0** |

### 3. Orthogonal White-Box Composition (`Qwen3-8B-FP8 × DeepConf`, `B=8`)

Intra-trace pruning (`DeepConf`) shortens bad traces; inter-trace scheduling (`SharpPar`) removes redundant waves and overshoot:

| Benchmark & Intra-Trace Mode | Parent Policy | `Naive-Batch` Overshoot (Token Waste) | `Serial-Exact` Rounds / Time | **`SharpPar` Rounds / Time (Speedup)** | Total Token Savings vs `Full-H` | Overshoot / Mismatch |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `MATH-500 L5` (`H=16`, `DeepConf η=0.9`) | `Seq-Select(0.45)` | 91.7% (+80.6%) | 4.20 / 1263.6s | **1.62 / 497.3s (`2.54×`)** | **65.25%** | **0 / 0** |
| `MATH-500 L5` (`H=16`, `DeepConf η=0.9`) | `Seq-Select(0.35)` | 95.0% (+92.2%) | 3.63 / 1093.4s | **1.48 / 447.0s (`2.45×`)** | **69.93%** | **0 / 0** |
| `MATH-500 L5` (`H=16`, `DeepConf η=0.9`) | `Exact-Select(0.35)` | 60.0% (+31.2%) | 9.90 / 2262.8s | **2.22 / 591.2s (`3.83×`)** | **37.77%** | **0 / 0** |
| `AIME 2024–2025` (`H=32`, Unpruned) | `Seq-Select(0.45)` | 83.3% (+29.4%) | 15.90 / 3654.4s | **3.62 / 831.6s (`4.40×`)** | **48.20%** | **0 / 0** |
| `AIME 2024–2025` (`H=32`, Unpruned) | `Exact-Select(0.35)` | 88.3% (+14.2%) | 20.78 / 4615.1s | **3.17 / 721.7s (`6.40×`)** | **34.59%** | **0 / 0** |

See [docs/PAPER_STORY_SHARPPAR.md](docs/PAPER_STORY_SHARPPAR.md) for full tables including the `Static-Safe ≤ Leader-Safe ≤ SharpPar` phase-transition ablation, signed waiting-cost decomposition, and cross-domain generalization (`840,280` cells, `0` mismatches).

---

## Quickstart

```python
from sharppar import DecisionConfig, PolicySpec, compute_max_safe_batch_size

# Selective majority rule: H=8, m=1, tau=5/9 => terminal threshold T = (8+1)*(5/9) = 5 votes.
policy = PolicySpec("Exact_Stop", checkpoints=(8,), horizon=8, het_tier1_agree=False, shrink_m=1.0)
config = DecisionConfig(tau=5.0 / 9.0, prune_eps=0.0, gap_eps=0.0, denom_eps=0.0)

for label, answers in [
    ("empty (k=0)", []),
    ("4-0 lead (k=4)", ["A", "A", "A", "A"]),
    ("2-2 tie (k=4)", ["A", "A", "B", "B"]),
]:
    traces = [{"extracted_answer": a, "is_length_truncated": False} for a in answers]
    out = compute_max_safe_batch_size(
        traces, [1.0] * len(answers),
        horizon=8, parent_policy=policy, config=config,
        checkable_depths=tuple(range(1, 9)), max_batch_size=4,
        slot2_distinct_family=False, exact_tie_aware=True,
    )
    print(f"{label:16s} -> b*={out['b_star']}, t_min={out['t_min']}, d*={out['t_min'] - len(answers)}")
# empty (k=0)      -> b*=4, t_min=4, d*=4
# 4-0 lead (k=4)   -> b*=1, t_min=5, d*=1
# 2-2 tie (k=4)    -> b*=2, t_min=6, d*=2
```

---

## Offline Reproduction & Verification (`0` API / `0` GPU)

```powershell
# 1. Install locked environment and run offline tests + lint
uv sync --frozen
$env:OPENBLAS_NUM_THREADS = "1"; $env:OMP_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -B -m pytest -q
.\.venv\Scripts\python.exe -B -m ruff check src/sharppar/__init__.py src/sharppar/parallel/__init__.py src/sharppar/parallel/sharp_parallel.py src/sharppar/parallel/external_parallel.py src/sharppar/parallel/wp21_theory_unification.py tests/test_repo_guardrails.py

# 2. Reproduce main-line tables and audits offline
.\.venv\Scripts\python.exe -B scripts\run_wp17_dir_a.py
.\.venv\Scripts\python.exe -B scripts\run_wp21_theory_unification.py
.\.venv\Scripts\python.exe -B scripts\run_wp21_stage4_5_suite.py
.\.venv\Scripts\python.exe -B scripts\run_wp21_stage4_reserve80.py --dry-run-mock
.\.venv\Scripts\python.exe -B scripts\run_wp21_whitebox_deepconf_eval.py
```

---

## Repository Structure & Documentation

```text
SharpPar/
├── src/sharppar/parallel/        # Core SharpPar algorithms, external compilers & lattice theory
│   ├── sharp_parallel.py         # Closed-form b*(h_k), tightness witnesses & DP round optimality
│   ├── external_parallel.py      # VoteLock, ESC-Sliding, F2R, ReASC safe-parallel compilers
│   ├── formal_theory_wp21.py     # ASC, CISC, RASC, DeepConf & analytical phase-transition helpers
│   ├── information_lattice.py    # Static-Safe (L0), Leader-Safe (L1), SharpPar (L2) hierarchy
│   └── wp21_theory_unification.py# Readout minimality & Myhill-Nerode right-congruence audits
├── scripts/                      # Offline reproduction, live evaluation & PRM service scripts
├── tests/                        # Unit, exhaustive-oracle, theory & repo guardrail suites
├── results/                      # Frozen benchmark outputs & SHA-256 locks (read-only track2-frozen200/)
└── docs/
    ├── PAPER_STORY_SHARPPAR.md   # ACL narrative, publication tables & Limitations boundary
    ├── METHOD_ALIGNMENT_SHARPPAR.md # Formal theorems & paper-to-code crosswalk (§5)
    └── ACL_REVIEW_SHARPPAR.md    # ARR review rubric & writing discipline
```

- **Headline Artifacts:** [`AIME-Frontier-80` Live](results/pact_wp21/stage4_reserve80/wp21_stage4_master_summary.json) · [Readout Minimality & Phase Transition](results/pact_wp21/stage4_8_theory_unification/wp21_theory_unification_summary.json) · [External Stopping Rules](results/pact_wp21/stage4_5_offline/wp21_stage4_5_summary.json) · [White-Box `DeepConf × SharpPar`](results/pact_wp21/whitebox_aime/qwen3_8b_fp8/wp21_whitebox_deepconf_summary.json) · [`AIME-Frontier-60` Replication](results/pact_wp20/wp20_phase3_master_summary.json) · [Signed Waiting-Cost Decomposition](results/pact_wp17/dir_a/DIR_A_REPORT.md).
- **Hygiene:** Live API scripts read credentials strictly from environment variables (`API_KEY_GUO`, `SO_1`..`SO_11`, `JIYUAN_1..2`, `PRM_AUTH_TOKEN`). `results/track2-frozen200/` is strictly read-only and enforced in CI and pre-commit.
