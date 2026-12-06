# RiCL v1.0 Motivation Study (Issue #55 · MS1–MS4)

> **Status:** Stage 1 (`BIRD Mini-Dev SQLite` `Dev-Stream-120`) completed under **Falsification-First** governance.  
> **Verdict:** **NO-GO for un-refactored standalone solution prototype (Pivot / Refactor MS3 & MS4 before unlocking Stage 2)**.  
> **Authorization Lock:** Per Issue #55 Section 7.2, `InfiAgent-DABench` (Stage 2), the held-out `380` BIRD Mini-Dev tasks (`heldout_track2_380.json`), and full RiCL v1.0 system development remain locked pending Research Lead review.

---

## 1. Implementation Overview (`src/ricl_v1/`)

- `src/ricl_v1/providers.py`: Thread-safe OpenAI-compatible HTTP/SSE client supporting `tokenrhythm.studio`, `eo.aigcpro.org`, `api.siliconflow.cn`, and local/Colab vLLM, with key-pool rotation, exhausted-key persistence, `BudgetGuard` fail-closed caps (`--max-requests`, `--max-cost-usd`), and redacted JSONL call ledgers.
- `src/ricl_v1/benchmarks.py`: Stratified extraction of `Dev-Stream-120` (`6` independent DBs × `20` tasks, `seed=42` + alternative permutation `seed=2026`) from `birdsql/bird_mini_dev` (`mini_dev_sqlite`), physical isolation + SHA-256 verification of the remaining `380` held-out tasks, and read-only SQLite schema rendering (zero gold leakage in `PublicTask`).
- `src/ricl_v1/sql_sandbox.py`: Read-only SQLite execution sandbox (`5.0s` timeout via `set_progress_handler`), write-statement blocking (preserving scalar `REPLACE(...)` string expressions), one-sided `V_exec` feedback, and official unordered multiset execution accuracy (`Y_true`).
- `src/ricl_v1/skill_bank.py` & `src/ricl_v1/evolution.py`: Unified modular implementation of **Q-Utility** (`MemRL / Skill-V` style with TF-IDF retrieval, Q-updates, pruning, and pre-commit verification) and **Playbook** (`ACE / Dynamic-Cheatsheet` style incremental delta curation), plus MS2 paired $do(S_k=1)$ vs $do(S_k=0)$ causal interventions and MS3 `Same-Family LLM-Judge` / `SC (K=3)` baseline collectors.
- `src/ricl_v1/metamorphic_probes.py`: Deterministic, zero-gold, in-memory SQLite metamorphic perturbation suite (`P1` join fan-out & granularity, `P2` NULL/`''` boundary & `NOT IN` traps, `P3` predicate causal sensitivity, `P4` integer-division/cardinality/all-NULL invariants).
- `src/ricl_v1/guards.py`: Leave-one-task-out synthesis of isomorphic applicability boundaries comparing `Arm A (Raw Skill)`, `Arm B (BASM Soft-Prose Boundary)`, and `Arm C (Pre-Prompt Executable Guard)`.
- `src/ricl_v1/stats_and_report.py` & `scripts/run_v1_motivation.py`: Offline statistical analysis (paired Bootstrap 95% CI, exact McNemar test, Spearman $\rho$, DeLong AUROC test), Matplotlib figures, and decision report generation.

---

## 2. Empirical Results Summary (Stage 1 · `Dev-Stream-120`)

| Study | Preset Go Gate | Empirical Result | Gate Status |
| :---: | :--- | :--- | :---: |
| **MS1** | `Oracle > ZS >= +3.0 pp` & proxy Mirage/lag or `R->W >= 6.0%` | `glm-5.3-flash` Playbook Oracle `+15.8 pp` (`Q4=83.3%`, vs Proxy-Judge `59.2%`, `Judge FPR on V=1 = 75.0%`); `Q-Utility` `R->W = 12.1%–41.2%`; Blind Curator true Q-pruning collapses to `0%–2.1%` (`glm`/`qwen3.8`) vs `39%–50%` Oracle | **PASS** |
| **MS2** | `>=20%` skills in `tau_V>0, tau_Y<=0` & `rho < 0.40` or `top10_tau_Y <= 0` | Strict `tau_V>0, tau_Y<=0` = `1/40 (2.5%)` (0/24 `glm-5.3`, 1/16 `Qwen3-14B`). **Mechanism shift**: `18/40 (45.0%)` skills cause **Zero-Crash Silent Corruption** (`tau_Y<0`, `delta_hack>0`; `126` corruptions vs `120` rescues); `rho(obs_V, tau_Y) = 0.1634` (`-0.1391` Qwen3-14B, `0.1011` GLM-5.3), `top10_obs_tau_Y = -4.17 pp` | **FAIL** (strict `tau_V>0` gate; confounding confirmed) |
| **MS3** | `+0.10` AUROC vs Judge (`p<0.05`) or `-15 pp` FPR, `<=5%` TP-kill | Pooled matched (`N=269`): `P1–P4` `0.5659` (`TP-kill=2.27%`, `0%` extra tokens, `88ms`) vs `Judge` `0.6047` vs `SC(K=3)` `0.5933` vs `Probe+SC` `0.6375`. Beats `Qwen3-14B` Judge (`0.5877 vs 0.5365`), loses to `glm-5.3` Judge (`0.5532 vs 0.6577`, `p=0.014`) | **FAIL** |
| **MS4** | `BASM` leaks `>=30%` & Guard `-50%` leak + `>=75%` `W->R` retention | `BASM` amplified `R->W` leakage (`33.3% -> 50.0%`, `1.5x` *Pink Elephant* backfire, overall acc `40.0% -> 28.6%`). `Pre-Prompt Guard` cut `R->W` to `8.3%` (`-83.3%` vs `BASM`, saving `188.7` prompt tokens), but over-filtered positives (`W->R` retention `57.1% < 75%`) | **FAIL** |

---

## 3. Ledger & Reproducibility

- **Total API Calls:** `7,851` (`7,746` succeeded across `tokenrhythm.studio`, `eo.aigcpro.org`, and `api.siliconflow.cn`)
- **Total Tokens:** `26,858,728` (`23,112,594` input / `3,746,134` output / `2,524,836` reasoning)
- **Total Estimated Cost:** `$3.71` (`ms1: $2.65`, `ms2: $0.65`, `ms3: $0.31`, `ms4: $0.10`)
- **Offline Re-Computation (zero credentials required):**

```powershell
uv run pytest tests/v1 -v
uv run python scripts/run_v1_motivation.py analyze --models glm-5.3-flash qwen3.8-flash Qwen/Qwen3-14B
```
