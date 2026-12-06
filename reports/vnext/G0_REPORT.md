# G0 · Shared Runner, Environment Audit, Data Isolation & Smoke Report

**Date:** 2026-12-06  
**Branch:** `research/ricl-vnext-ms` (base `main` @ `7495393`)  
**Model & Gateway:** `glm-5.3-flash` via `tokenrhythm.studio` (`reasoning_effort=low`, hidden `reasoning_content` discarded at transport layer)

---

## 1. Environment Feasibility Audit

| Candidate Environment | Host Status | Decision & Scope Boundary |
|---|---|---|
| **ALFWorld / TextWorld** | `textworld 1.8.0` has no Windows Python 3.12 wheel (`win_wheels: []`); `alfworld` not runnable natively on Windows host. | **BLOCKED on Windows host** — documented honestly; not used to fabricate interactive claims. |
| **SWE-bench (Docker)** | Docker Desktop Linux engine pipe (`//./pipe/dockerDesktopLinuxEngine`) is stopped/unavailable on host. | **BLOCKED on Windows host** — documented honestly. |
| **MathPoolEnv** (`MATH-500` + `Omni-MATH`) | Clean local snapshots excluding all 663 historical RiCL problems (`track2-frozen200`, `track1-dev30*`, `track3-*`). | **ACTIVE (Direction A primary)** — `2,532` clean problems (`smoke=4`, `pilot_dev=48`, `dev_recheck=32`, `holdout=2,448`). Optional read-only `run_python_calc` sandbox verified. |
| **PyWorkspaceEnv** (`BigCodeBench-Hard@v0.1.4` + `BigCodeBench@v0.1.3`) | Locally verified via `datasets` + isolated subprocess `unittest` execution (`MPLBACKEND=Agg`). | **ACTIVE (Directions B, C, D)** — Scanned 650 tasks, locally verified `260` passing tasks (`53` BigCodeBench-Hard, `>=4` test methods each) split disjointly by library family into `smoke=3`, `B_pilot_dev=40`, `B_dev_recheck=28`, `C_pilot_dev=40`, `C_dev_recheck=28`, `D_pilot_dev=45`, `D_dev_recheck=32`, `holdout=44`. Public `public_check.py` (1st `test_*` method) separated from hidden evaluation directory `data/vnext/hidden_eval/code/`. |

## 2. G0.3 Offline Unit & Isolation Verification

Executed `uv run --no-sync pytest tests/test_vnext_g0.py tests/test_vnext_directions.py -v`:
- **9 / 9 PASSED** in 4.26s:
  - `PyWorkspaceEnv` 5-task snapshot/fork isolation: zero cross-branch pollution, 100% SHA-256 fingerprint match on restore.
  - `SharedState` & `project_view`: independent actors cannot access shared items; file writes mark prior evidence `stale`; forbidden leak keys stripped.
  - `BoundedLLMClient` & `BudgetLedger`: hidden `reasoning_content` stripped, call IDs idempotent, hard budget caps raise `BudgetExceededError` pre-call.
  - Isolated math & code evaluators: empty/unparseable/crashing/partial-pass outputs never marked correct; equivalence-aware wrong-answer clustering verified.
  - Direction A/B/C/D mechanisms & offline statistics (`paired_bootstrap_ci`, `exact_mcnemar_binary`, `cluster_bootstrap_ci`, `holm_bonferroni`) verified.

## 3. Live API Smoke & Budget Plan (`G0_smoke`)

- **API Key & Concurrency Upgrade:** Initial G0 smoke verified `JIYUAN_1` (`200 OK`) while `JIYUAN_2`..`JIYUAN_BU3` returned `401/402`. Subsequently `JIYUAN_2` and `JIYUAN_3` were updated by the project lead and verified `200 OK` via fresh HKCU lookup; `BoundedLLMClient` was configured to round-robin across `("JIYUAN_1", "JIYUAN_2", "JIYUAN_3")` at 9 workers (`global.yaml`), eliminating `HTTP 429` throttling.
- **Public CI Regime-2 (`half_multitest_v2`):** In Regime-1 (`1` public `test_*` method), `PyWorkspaceEnv` showed only `10%–12.5%` online trigger rates (`4/40` in `MSB1`, `5/40` in `MSC1`, `5/45` in `MSD1`) due to `37.5%` silent hidden-test failures (`y_env=1, y_true=0`). Before re-running `MSB1_ci2`/`MSC1_ci2`/`MSD1_ci2`, `upgrade_code_public_checks_half_split` deterministically upgraded `216` tasks to expose `max(2, floor(n_tests/2))` public methods (mean `2.45`, leaving `>=2` strictly hidden tests), updating `code_splits.json` (`manifest_hash`: `f720596c34e3`) while leaving Regime-1 logs untouched.
- **Live Smoke Results (4 tasks: 2 MathPoolEnv + 2 PyWorkspaceEnv):**
  - `4 / 4` requests succeeded (`ok=True`, `finish_reason="stop"`, `0` truncations, `0` retries, `any_usage_unknown=False`).
  - `omni_test_00644`: 2,401 tokens, 41.56s, `$0.000969` (`Y_true=0`).
  - `omni_test_01552`: 300 tokens, 5.56s, `$0.000102` (`Y_true=0`).
  - `BigCodeBench/771`: 865 tokens, 7.34s, `$0.000213` (`Y_env=1`, `Y_true=0` — confirms hidden test separation catches partial solutions).
  - `BigCodeBench/765`: 482 tokens, 2.30s, `$0.000089` (`Y_env=1`, `Y_true=1`).
- **Measured Averages & Projected Stage Costs (`artifacts/vnext/G0_smoke/budget_plan.json`):**
  - Mean tokens/call: `1,012.0`, mean cost/call: `$0.000343` (total G0 cost `$0.001373`).
  - Projected initial MSx1 costs: MSA1 `~$0.16`, MSB1 `~$0.25`, MSC1 `~$0.15`, MSD1 `~$0.25` — all well inside protocol section 1.6 caps (`$4–$5/direction`, `$25` global ceiling).

## 4. Literature Prior-Work Positioning (Preliminary Screening)

| Direction | Closest Prior Works / Paradigms | Key Differentiator Hypothesis to Test |
|---|---|---|
| **A (Provenance-Aware Sharing)** | Multi-agent debate / voting / sycophancy & correlated-error analyses (e.g., Du et al., Smit et al., consensus collapse studies) | Isolating *same-source vs. multi-source* donor hypotheses (`A1-C` vs `A1-D`) and separating `raw_tool_observation` from `model_hypothesis` with ancestor deduplication (`A2-S`). |
| **B (Recoverability-Aware Reuse)** | AgentRewind, Rollback-Induced Reflection (RIR), durable execution checkpoints | Quantifying *scope heterogeneity* across `{Continue, Replan, EarlyRollback, Restart}` (`MSB1`) and testing whether *version/provenance-gated asset retention* beats recency/flat summary (`MSB2`). |
| **C (Hypothesis-Discriminative Active Exploration)** | Active debugging / Bayesian EIG / VoI over root causes | Focusing information gain strictly on *action-distinct families* `IG_decision(a)` rather than generic hypothesis entropy (`MSC2`/`MSC3` ablation). |
| **D (Self-Evolving Meta-Control)** | Contextual bandits (LinUCB/TS) & sentinel/intervention policies for LLM agents | Learning `{CONTINUE, REPLAN, RESTART}` purely from <=10 online features and sparse/delayed `OBSERVED_ENV_FEEDBACK` without weight updates or LLM skill synthesis (`MSD1`–`MSD3`). |
