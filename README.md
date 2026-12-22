[English](README.md) | [简体中文](README_zh.md)

# SharpPar: Parallelism Without Overshoot for Selective LLM Reasoning

*How much parallelism does early stopping actually allow?*

> **We derive a sharp bound on how many reasoning trajectories can be sampled in parallel without overshooting the serial stopping point. We introduce SharpPar, a prefix-adaptive scheduler that attains this bound at every active prefix.**

Adaptive and selective test-time scaling cuts compute by stopping early once enough trajectories agree (`VoteLock`, `ASC`, `ESC`, `ReASC`, `CISC`) or once a selective abstention gate is decided (`Exact-Select`, `Seq-Select`, `Dyadic-Select`). Running these rules in practice exposes a sharp gap:

- **`Serial-Exact` (`B=1`):** Zero wasted calls, but prohibitive wall-clock latency (over **1 hour** per 60 problems on white-box `AIME 2024–2025` under throughput modeling).
- **`Naive-Batch` (fixed `B=8`):** Fast, but irrevocable parallel waves keep running past the serial stopping point—overshooting on **78/80 (97.5%)** problems on `AIME-Frontier-80` (**+425** extra calls) and **57/60 (95.0%)** on `AIME-Frontier-60` (**+312** extra calls).

**`SharpPar`** computes the exact **Maximum Safe Batch Size** $b^*(h_k)$ at every active prefix $h_k$ in **`0.057–0.143 ms`** median CPU time (`H=8..128`), guaranteeing:
- **0 overshoot calls** and **0 decision mismatches** relative to `Serial-Exact`;
- **Tightness:** whenever $b^*(h_k) < \min(B, H-k)$, issuing $b^*(h_k) + 1$ calls admits an explicit valid continuation that overshoots;
- **DP-optimal synchronization rounds** among all overshoot-free online schedulers.

---

## Why SharpPar? (30-Second Intuition)

Suppose you sample up to `H = 8` trajectories (max concurrency `B = 4`) under a selective majority rule **`Exact-Select`**: accept only if the leading answer reaches **`T = 5`** votes, and reject early once no answer can reach `5`.

| Observed Prefix (`k` traces) | `Serial-Exact` (`B=1`) | `Naive-Batch` (`B=4`) | **`SharpPar`** (`b* = min(B, d*)`) | Why this batch size is sharp |
| :--- | :---: | :---: | :---: | :--- |
| Empty (`k=0`) | Send `1` | Send `4` | **Send `4`** (`t_min=4, d*=4`) | Even 4 invalid traces only trigger early rejection at `k=4`. |
| `A, A, A, A` (`k=4`) | Send `1` | Send `4` (**+3 overshoot** if next is `A`) | **Send `1`** (`t_min=5, d*=1`) | One more `A` hits `T=5` and accepts at `k=5`. |
| `A, A, B, B` (`k=4`) | Send `1` | Send `4` (**+2 overshoot** if next 2 fail) | **Send `2`** (`t_min=6, d*=2`) | Even 2 invalid traces force early rejection at `k=6` (before any accept at `k=7`). |

---

## Core Idea: Extremal-Suffix Coverage & Ablation Hierarchy

At any active prefix $h_k$, the **Safe Lookahead Radius** $d^*(h_k)$ and **Maximum Safe Batch Size** $b^*(h_k)$ are:

$$d^*(h_k) := \min_{z \in \mathcal Z_{H-k}} \big[T_D(h_k \oplus z) - k\big], \qquad b^*(h_k) := \min\!\big(B,\; d^*(h_k)\big).$$

The non-trivial core of the **Sharp Bound on Overshoot-Free Parallelism** is **Extremal-Suffix Coverage**: **SharpPar provides a shared reduction from exact parallel scheduling to extremal stopping queries**, collapsing an exponential continuation tree to scanning checkpoints $t \in D \cap (k, H]$ with a uniformly constant number $O(1)$ of extremal probes per checkpoint ($O(|D|)$ total; sharing the same two closed-form probes across the cumulative-support $(W_1, W_2)$ family)—and identifying where this breaks:
1. **Extremal-reject probe $R_{\text{rej}}$:** append $t - k$ zero-weight invalid traces $(\text{None}, 0.0)$ to test earliest early-abstention.
2. **Extremal-accept probe $R_{\text{acc}}$:** append $t - k$ unit-weight leader traces $(c^*, 1.0)$ to test earliest accept/winner lock.
3. **Failure / zero-headroom boundaries:** runner-up-triggered rules (single-cluster monotonicity does not imply extremal coverage), non-causal global `min-max` rescaling (breaks prefix monotonicity), and block-aligned rules (`ESC-Block` yields `0.0` adaptive round savings vs `6.20` on `ESC-Sliding`).

Within the cumulative-support selective family, winner lock ($D_t$) and selective determination ($J_t$) decouple in time—lifting minimal one-step readout from 1D vote margin $(k, W_1 - W_2)$ to the irreducible 2D state $(k, W_1, W_2)$. Yet *the information sufficient for exact one-step parallelism can be insufficient for exact recursive state maintenance*: an arbitrary-$L$ labeled ambush construction proves that fixed Top-$L$ truncation and anonymous sorted histograms are insufficient, while the full labeled candidate-weight map $\{c \mapsto S_c\}$ (with arrival order when tie-breaking is order-sensitive) gives a sufficient right-congruent realization (without ruling out equivalent lossless compressions):

$$\underbrace{\text{Static-Safe}}_{\text{Depth}} \;\leq\; \underbrace{\text{Leader-Safe}}_{\text{Depth + Leader}} \;\leq\; \underbrace{\mathbf{SharpPar}}_{\text{Sharp Bound}}.$$

---

## Headline Results

### 1. Live Frontier Blind Evaluation (`AIME-Frontier-80`, `H=32, B=8`, `Seq-Select τ=0.45`)

| Scheduler | Avg. Calls (Extra) | Overshoot / Mismatch | Sync Rounds ↓ | Live Wall-Clock Wait Mean / P50 / P95 (s) ↓ | Billed Tokens | Cost (USD) ↓ | Cov / Risk / C100 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Full-Horizon (8×4)` | 32.00 (0.00) | 0/80 / 0 | 4.00 | 1218.6 / 1147.3 / 2572.4 | 27.54M | \$40.30 | 87.5% / 11.43% / 77.5 |
| `Naive-Batch (B=8)` | 11.80 (**+5.31**) | **78/80 (97.5%, +425)** / — | 1.48 | 542.3 / 314.0 / 2129.3 | 13.79M | \$21.04 | 87.5% / 11.43% / 77.5 |
| `Static-Safe` ($\mathcal L_0$) | 7.49 (0.00) | 0/80 / 0 | 5.51 | 1426.5 / 139.0 / 6965.8 | 10.79M | \$17.17 | 88.8% / 11.27% / 78.8 |
| **`SharpPar` ($\mathcal L_2$, Ours)** | **6.53 (0.00)** | **0/80 / 0** | **2.55** | **900.3 / 128.7 / 3851.6** | **9.82M** | **\$15.24** | 88.8% / 12.68% / 77.5 |

`SharpPar` cuts synchronization rounds by **53.7%** (`-2.96`, `p=1.3e-5`) and live wall-clock wait by **526.2s (-36.9%, `p=0.0026`)** over `Static-Safe`, while saving **28.8%** billed tokens (**27.6%** actual USD) over `Naive-Batch` (and **62.2%** USD vs `Full-Horizon`). On this unilateral-truncation flagship regime (`Seq-Select τ=0.45`), `Leader-Safe` matches `SharpPar` on both **live execution (`0/204` batch differences, `2.55` rounds, `900.3s`)** and **complete-trajectory replay (`0/199` differences, `2.488` rounds, `796.9s`)**, while a separate naive binary-counting heuristic (`Naive-Count`) disagrees with `SharpPar`'s batch size on `181/204 (88.7%)` batches. Replicated on `AIME-Frontier-60` (`Naive-Batch`: `57/60 = 95.0%`, `+312` calls; `SharpPar`: `-1.95` rounds, `-512.8s` / `-41.0%`, `-29.9%` tokens vs `Naive-Batch`).

### 2. External Stopping Rules (Native Originals vs Causal/Monotone Adaptations)

| External Stopping Rule | Fidelity | Benchmark (`H, B`) | `Naive-Batch` Overshoot (extra) | `Static-Safe` | `Leader-Safe` | **`SharpPar`** | Wait Saved vs $\mathcal L_0$ | Overshoot / Mismatch |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `VoteLock` (Li & Li, 2026, `PRM-7B`) | `Native` | `AIME-Frontier-80` (`32, 8`) | 92.5% (+4.19) | 7.313 | 4.313 | **4.100** | **-436.3s** | **0 / 0** |
| `ASC` (`Beta(1,1), D=1..H, p=0.95`, EMNLP'23) | `Native` | `Omni-Horizon-60` (`32, 8`) | — | 7.183 | 4.717 | **3.083** | **-594.5s** (`-1.633` rds vs $\mathcal L_1$) | **0 / 0** |
| `ASC` (`Beta(1,1), D=1..H, p=0.95`, EMNLP'23) | `Native` | `MathMix-300` (`8, 4`) | — | 1.983 | 1.597 | **1.343** | **-49.9s** (`-0.253` rds vs $\mathcal L_1$) | **0 / 0** |
| `ESC-Block` (`w=4`, Li et al., ICLR'24, Alg. 1) | `Native` | `AIME-Frontier-80` (`32, 8`) | 62.5% (+2.50) | 3.475 | — | **3.475** | `0.0s` (block-aligned) | **0 / 0** |
| `ESC-Sliding` (`w=4`, Li et al., ICLR'24 variant) | `Adapted` | `AIME-Frontier-80` (`32, 8`) | 70.0% (+2.86) | 9.638 | — | **3.438** | **-1037.1s** (`-6.200` rds) | **0 / 0** |
| `ReASC-Monotone` (`LTT`, `B=4`, `PRM-7B`) | `Adapted` | `AIME-Frontier-80` (`32, 4`) | **67.5% (+1.30)** | 11.300 | 7.525 | **4.538** | **-746.7s** (`-2.988` via `W_tot, n_valid`) | **0 / 0** |
| `ReASC-Monotone` (`LTT`, `B=8`, `PRM-7B`) | `Adapted` | `AIME-Frontier-80` (`32, 8`) | 70.0% (+3.70) | 11.300 | 7.250 | **3.938** | **-925.7s** (`-3.313` via `W_tot, n_valid`) | **0 / 0** |
| `Causal-CISC` (`τ=0.75, D=2..32`, pad-free) | `Adapted` | `AIME-Frontier-80` (`32, 8`) | **96.3% (+5.43)** | 2.475 | — | **1.763** | **-29.3s** (`-0.713` rds) | **0 / 0** |

### 3. White-Box Orthogonal Composition (`Qwen3-8B-FP8 × DeepConf`, Unified `H=32, B=8`)

> *Note:* Wall-clock times below are **throughput-modeled estimates** (`effective_output_tokens / stream_tok_s` on L4), distinct from the live API wall-clock wait reported in Table 1.

| Benchmark & Intra-Trace Mode (`H=32, B=8`) | Parent Policy | `Naive-Batch` Overshoot (Token Waste) | `Serial-Exact` Rounds / Est. Time | **`SharpPar` Rounds / Est. Time (Speedup)** | Total Token Savings vs `Full-32` | Overshoot / Mismatch |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `MATH-500 L5` (Unpruned) | `Seq-Select(0.45)` | 88.3% (+47.5%) | 6.13 / 2156.8s | **1.82 / 608.6s (`3.54×`)** | **70.71%** (`DeepConf`: `0.0%`) | **0 / 0** |
| `MATH-500 L5` (`DeepConf w8, η=0.9`) | `Seq-Select(0.45)` | 88.3% (+49.6%) | 6.00 / 2061.9s | **1.80 / 600.6s (`3.43×`)** | **72.00%** (`DeepConf`: `3.68%`) | **0 / 0** |
| `MATH-500 L5` (`DeepConf w8, η=0.9`) | `Seq-Select(0.35)` | 93.3% (+68.7%) | 4.60 / 1529.6s | **1.58 / 503.8s (`3.04×`)** | **79.23%** (`DeepConf`: `3.68%`) | **0 / 0** |
| `MATH-500 L5` (`DeepConf w8, η=0.9`) | `Exact-Select(0.35)` | 80.0% (+18.2%) | 19.20 / 4564.5s | **3.38 / 961.9s (`4.75×`)** | **38.01%** | **0 / 0** |
| `AIME 2024–2025` (Unpruned) | `Seq-Select(0.45)` | 83.3% (+29.4%) | 15.90 / 3654.4s | **3.62 / 831.6s (`4.40×`)** | **48.20%** | **0 / 0** |
| `AIME 2024–2025` (`DeepConf w8, η=0.9`) | `Seq-Select(0.45)` | 83.3% (+29.5%) | 15.77 / 3459.6s | **3.60 / 827.7s (`4.18×`)** | **50.97%** (`DeepConf`: `5.16%`) | **0 / 0** |
| `AIME 2024–2025` (Unpruned) | `Exact-Select(0.35)` | 88.3% (+14.2%) | 20.78 / 4615.1s | **3.17 / 721.7s (`6.40×`)** | **34.59%** | **0 / 0** |

See [docs/PAPER_STORY_SHARPPAR.md](docs/PAPER_STORY_SHARPPAR.md) for the full phase-transition ablation, signed waiting-cost decomposition, Related Work positioning against Li & Li (2026) and ReASC, and cross-domain generalization (`840,280` cells, `0` mismatches).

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
├── src/sharppar/parallel/        # Core SharpPar algorithms, external-rule reductions & lattice theory
│   ├── sharp_parallel.py         # Closed-form b*(h_k), tightness witnesses & DP round optimality
│   ├── external_parallel.py      # VoteLock, ESC-Block/Sliding, F2R, ReASC extremal-stopping reductions
│   ├── formal_theory_wp21.py     # ASC (incl. Beta(1,1)), CISC, RASC, DeepConf & phase transitions
│   ├── information_lattice.py    # Static-Safe (L0), Leader-Safe (L1), SharpPar (L2) hierarchy
│   └── wp21_theory_unification.py# Readout minimality & Myhill-Nerode right-congruence audits
├── scripts/                      # Offline reproduction, live evaluation & PRM service scripts
├── tests/                        # Unit, exhaustive-oracle, theory & repo guardrail suites
├── results/                      # Frozen benchmark outputs & SHA-256 locks (read-only track2-frozen200/)
└── docs/
    ├── PAPER_STORY_SHARPPAR.md   # ACL narrative, publication tables & Limitations boundary
    ├── METHOD_ALIGNMENT_SHARPPAR.md # Formal theorems & paper-to-code crosswalk (§5)
    └── ACL_REVIEW_SHARPPAR.md    # ARR review rubric & Related Work defense
```

- **Headline Artifacts:** [`AIME-Frontier-80` Live](results/pact_wp21/stage4_reserve80/wp21_stage4_master_summary.json) · [Readout Minimality & Phase Transition](results/pact_wp21/stage4_8_theory_unification/wp21_theory_unification_summary.json) · [External Rules (incl. Native `ASC Beta(1,1)`)](results/pact_wp21/stage4_5_offline/wp21_stage4_5_baselines.tsv) · [White-Box `MATH-500 L5` (`H=32`)](results/pact_wp21/whitebox_aime/qwen3_8b_fp8_math500_l5_16k/wp21_whitebox_deepconf_summary.json) · [White-Box `AIME 2024–2025` (`H=32`)](results/pact_wp21/whitebox_aime/qwen3_8b_fp8/wp21_whitebox_deepconf_summary.json) · [`AIME-Frontier-60` Replication](results/pact_wp20/wp20_phase3_master_summary.json) · [Signed Waiting-Cost Decomposition](results/pact_wp17/dir_a/DIR_A_REPORT.md).
- **Hygiene:** Live API scripts read credentials strictly from environment variables (`API_KEY_GUO`, `SO_1`..`SO_11`, `JIYUAN_1..2`, `PRM_AUTH_TOKEN`). `results/track2-frozen200/` is strictly read-only and enforced in CI and pre-commit.
