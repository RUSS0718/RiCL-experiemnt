# RiCL v1.0 Motivation Study & Conditional Validation (Issue #55)

> **Governance Status:** **Conditional GO (Scoped Mechanism Validation Only)** · **Maintain NO-GO on Full v1.0 & Stage 2**.  
> **Authorization Lock:** `InfiAgent-DABench` (Stage 2), the held-out `380` BIRD Mini-Dev tasks (`heldout_track2_380.json`), and full RiCL v1.0 system development remain strictly locked pending Stage C mechanism validation.

---

## 1. Implementation Overview (`src/ricl_v1/`)

- `src/ricl_v1/providers.py`: Thread-safe OpenAI-compatible HTTP/SSE client supporting `tokenrhythm.studio`, `eo.aigcpro.org`, `api.siliconflow.cn`, and local/Colab vLLM, with key-pool rotation, exhausted-key persistence, `BudgetGuard` fail-closed caps, and JSONL ledgers recording gateway `base_url`, `temperature`, and `reasoning_effort`.
- `src/ricl_v1/benchmarks.py`: Stratified extraction of `Dev-Stream-120` (`6` DBs × `20` tasks, `seed=42` + `seed=2026` alt-order) from `birdsql/bird_mini_dev` (`mini_dev_sqlite`), physical isolation + SHA-256 verification of the remaining `380` held-out tasks, and zero-gold schema rendering.
- `src/ricl_v1/sql_sandbox.py`: Read-only SQLite execution sandbox (`5.0s` timeout via `set_progress_handler`), write-statement blocking (preserving scalar `REPLACE(...)`), explicit separation of `ok` (`exec_ok`) vs `non_empty` (with `v_exec = int(ok and non_empty)`), and unordered multiset execution accuracy (`Y_true`).
- `src/ricl_v1/skill_bank.py` & `src/ricl_v1/evolution.py`: Dual memory engines (`Q-Utility` & `Playbook`), explicit `oracle_mode` (`reference_sql` vs `label_only`), MS2 paired $do(S_k=1)$ vs $do(S_k=0)$ interventions, MS3 baselines explicitly distinguishing `same_context_zero_shot` / `same_context_with_skills` vs `memory_off_resampling`, and Stage B synchronous single-gateway Zero-Shot repeatability runner (`run-stage-b`).
- `src/ricl_v1/metamorphic_probes.py`: Legacy Stage 1 `P1–P4` perturbation probes (archived as negative/insufficient standalone baseline; to be replaced by precondition-grounded semantic relation checks in Stage C).
- `src/ricl_v1/guards.py`: MS4 scope boundary evaluator (`guard_regime` explicitly distinguishing `oracle_labelled_guard` vs `no_gold_guard`).
- `src/ricl_v1/relation_checker.py` & `src/ricl_v1/scope_evolution.py`: Stage C0 precondition-grounded tri-state (`violated | consistent | unknown`) schema-legal `:memory:` SQLite relation checkers (`R1_entity_distinctness`, `R2A_null_exclusion_collapse`, `R2B_zero_child_parent_inclusion`), zero-Gold counterfactual paired attribution, and `NoGoldScopeBank`.
- `src/ricl_v1/stats_and_report.py` & `scripts/run_v1_motivation.py`: Fully data-driven reporting (no hardcoded empirical strings), paired/task-clustered Bootstrap 95% CIs, exact Clopper-Pearson CIs, exact McNemar, DeLong AUROC, Stage A forensic exporter, Stage B analyzer, Stage C0 zero-LLM feasibility audit + wiring smoke (`run-stage-c0`), and Matplotlib figures.

---

## 2. Stage A Forensic Corrections & Stage B Repeatability Findings (`Dev-Stream-120`)

1. **Stage A Forensic & Code Fixes (`0` new API calls)**:
   - Clarified information conditions: Stage 1 `MS1 Oracle` used `reference_sql` mode (`35–68` steps exposing `{gold_sql}`), and `MS4` used `oracle_labelled_guard` (synthesized from MS2 ground-truth transitions).
   - Fixed `MS3` `item_uid` collision (missing `source_arm` across `proxy_exec` / `proxy_judge` in legacy MS2 trace): `251` unambiguous items across `102` unique tasks (`9` legacy collisions excluded); separated `SC(K=3)` into `same_context_zero_shot` (`59` items; e.g., `Qwen3-14B` SC AUROC `0.6328`) vs `memory_off_resampling` (`192` items; `Qwen3-14B` AUROC `0.4436`).
   - Separated execution status (`exec_ok`) from non-empty output (`non_empty`): `exec_ok=True, v_exec=0, Y_true=1` occurred `0` times across MS1 (`2,400` runs) and MS2 (`1,200` anchor pairs) on this split, while decoupling eliminates the theoretical contradiction for empty gold sets.
   - Added task-clustered CIs (`MS2` `44` unique tasks: `tau_Y = -0.0275 [-0.1207, 0.0661]`; `18/40` skills have negative point-estimate `tau_Y < 0` & positive Proxy–Truth Gap, `0/40` reach `p < 0.05` on per-skill exact McNemar), Q4 vs Overall alignment, and MS4 exact McNemar (`p=0.0625` on `n=12`, `p=0.7539` on `n=35`) + Clopper-Pearson 95% CI on `4/7` (`[0.1841, 0.9010]`).
2. **Stage B Fixed-Gateway Synchronous Zero-Shot Repeatability (`122` calls / `120` ok / `$0.0570`)**:
   - `glm-5.3-flash` (`https://eo.aigcpro.org/v1`, `30` MS2 anchors × `2` synchronous rounds): overall `R1=56.7%`, `R2=56.7%`, flip rate `4/30 (13.3%, CI95 [3.8%, 30.7%])`, MS1 cross-gateway drift `3/30 (10.0%)`. Crucially, all `4` synchronous flips occurred in the `16` MS4-selected tasks (`4/16 = 25.0%`), vs `0/14 (0.0%)` in the remaining `14` anchors.
   - `Qwen/Qwen3-14B` (`https://api.siliconflow.cn/v1`, same `30` tasks × `2` rounds): `R1=33.3%`, `R2=30.0%`, flip rate `3/30 (10.0%, CI95 [2.1%, 26.5%])`, historical MS1 drift `6/30 (20.0%)`.
   - **Descriptive Stratification by Zero-Shot Repeatability**: Isolating the `7/30` GLM tasks with any Zero-Shot inconsistency across `{MS1, R1, R2}` (`91/168 = 54.2%` MS2 flips) vs the `23/30` consistently passing/failing across those 3 baseline checks (`93/552 = 16.8%` descriptive historical flips: `55 W->R`, `38 R->W`, `34` silent corruptions; `+3.08 pp` raw descriptive delta). Because 3-of-3 baseline agreement does not rule out sampling noise across 24 draws and tasks/skills are clustered, these descriptive flips motivate **synchronous, interleaved, repeated `do(S=0)` / `do(S=1)` / placebo controls** rather than causal claims on historical pairings alone.
3. **Stage C0 Precondition-Grounded Relation Feasibility Audit & 10-Task Wiring Smoke (`21` calls / `$0.0074`)**:
   - **Zero-LLM Gold Soundness (`Dev-Stream-120`, `120` tasks)**: `53/120 (44.2%)` checkable tasks (`R1=20`, `R2A=39`, `R2B=2`), `67/120 (55.8%)` `unknown`, **`0/120` Gold false violations** (schema-legal `:memory:` SQLite with `PRAGMA foreign_keys = ON` and composite-FK legality preserved).
   - **Historical `V=1` Pool (`N=1,163` queries across `glm-5.3-flash`, `qwen3.8-flash`, `Qwen/Qwen3-14B`)**: **`0/591 (0.00%)` `Y_true=1` false-kills**, **`4/572 (0.70%)` silent-error recall** (`R2B`: `bird_0392`, `bird_0472`; `R1`: `bird_0320`, `bird_0256`; remaining `238 consistent`, `330 unknown`). On historical Stage B `Triple-Stable` `V=1` `R->W` regressions: `0/34` (`glm-5.3-flash`) and `0/6` (`Qwen/Qwen3-14B`), i.e., `0/40` (`0.0%`).
   - **10-Task Live Smoke (`glm-5.3-flash`, `https://eo.aigcpro.org/v1`)**: `21/30` requests (`51,170` tokens, `$0.00739`) verified end-to-end zero-Gold `do(S=0)` / `do(S=1)` wiring (`8 consistent`, `2 unknown`, `0 violated` on both arms; `bird_0485` even produced a live `s0_y=1 -> s1_y=0` regression with `consistent -> consistent`).
   - **Decision Gate Signal (Stop Condition #2)**: Strict schema-legal relation invariants eliminate false positives (`0/120` Gold, `0/591` TP) but cover `<1%` of actual BIRD silent corruptions, which are overwhelmingly schema-legal wrong column/table/literal/filter choices rather than `COUNT(DISTINCT)` or three-valued `NULL` traps.

---

## 3. Reproducibility

```powershell
uv run pytest tests/v1 -v
uv run ruff check src/ricl_v1 scripts/run_v1_motivation.py tests/v1
uv run python scripts/run_v1_motivation.py analyze --models glm-5.3-flash qwen3.8-flash Qwen/Qwen3-14B
uv run python scripts/run_v1_motivation.py run-stage-c0 --base-url https://eo.aigcpro.org/v1 --models glm-5.3-flash qwen3.8-flash Qwen/Qwen3-14B --workers 1 --max-requests 30 --max-cost-usd 0.25 --ledger-file llm_calls_stage_c0.jsonl --run-smoke --smoke-tasks 10
```
