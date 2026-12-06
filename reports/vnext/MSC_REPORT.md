# MSC · Direction C Consolidated Motivation Study Report



# MSC1 · Hypothesis-Discriminative Active Exploration

- **Run ID / Git commit / config hash / manifest hash:** `MSC1_pilot24` / `7495393` / `64e7a41de068` / `8d63b7f34490`
- **Preregistered hypothesis, estimand and unit:** Discriminative read-only probes alter committed action families and outperform blind commits. | Estimand: `paired post-probe Y_true difference and action-family switch rate` | Unit: `independent coding checkpoint / task`
- **Environment, model, provider, data roles:** PyWorkspaceEnv (BigCodeBench-Hard + BigCodeBench, isolated hidden tests) | `glm-5.3-flash` @ `tokenrhythm.studio` | Split: `C_pilot_dev`
- **N sampled / started / evaluable / triggered / independent clusters:** 40 / 40 / 5 / 5 / 4
- **Arms, exact differences, resource cap:** C1-Direct, C1-Probe, C1-Masked | Cap: `{"split": "C_pilot_dev", "n_tasks_collect": 40, "target_checkpoints": 24, "n_repeats_core": 8, "prefix_max_llm_calls": 5, "prefix_max_tool_calls": 10, "commit_max_llm_calls": 4, "commit_max_tool_calls": 6, "gate_min_valid_states": 10, "gate_valid_rate": 0.3, "gate_diff_pp": 5.0, "gate_invalid_cost_drop_pct": 15.0}`
- **Primary paired results and 95% CI:** `{"Y_probe_minus_Y_direct": {"n": 5, "mean_a": 0.2, "mean_b": 0.2, "diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}, "Y_probe_minus_Y_masked": {"n": 5, "mean_a": 0.2, "mean_b": 0.2, "diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}, "invalid_attempt_drop_pct": 100.0}`
- **Secondary diagnostics, negative results and missing data:** `{"triggered_count": 5, "valid_discriminative_pool_count": 5, "valid_pool_rate": 1.0, "action_change_vs_direct_rate": 0.0, "action_change_vs_masked_rate": 0.0, "probe_unknown_rate": 0.2}`
- **Costs (all calls, retries, tokens, tools, time, dollars, unknown):** `{"llm_calls": 241, "retries": 29, "tool_calls": 187, "total_tokens": 217476, "total_usd": 0.04802, "any_usage_unknown": true}`
- **Leakage / isolation / reproducibility audit:** Isolated evaluator & zero hidden CoT verified.
- **Representative successes (from raw traces):**
  - `BigCodeBench/548` (arm=`C1-Probe`, rep=0, term=`completed`, reason=`all_tests_passed`, req_ids=['202612062318597412a96ed5584d17'])
  - `BigCodeBench/548` (arm=`C1-Direct`, rep=0, term=`completed`, reason=`all_tests_passed`, req_ids=['2026120623185653e411d64e0344ef'])
  - `BigCodeBench/548` (arm=`C1-Masked`, rep=1, term=`completed`, reason=`all_tests_passed`, req_ids=['202612062319005a87b9ffa71e43e3'])
- **Representative failures (from raw traces):**
  - `BigCodeBench/720` (arm=`C1-Direct`, rep=1, term=`completed`, reason=`tests_failed`, req_ids=['20261206231845dd6e7ae8ec7045c0'])
  - `BigCodeBench/720` (arm=`C1-Probe`, rep=0, term=`completed`, reason=`tests_failed`, req_ids=['20261206231845ddfb8ef5ec0047ff'])
  - `BigCodeBench/720` (arm=`C1-Probe`, rep=1, term=`completed`, reason=`tests_failed`, req_ids=['20261206231845b6f92e4da45b4f08'])
- **Main alternative explanations and unresolved limitations:** Read-only Python probes only; masked arm is mechanistic control.
- **Gate threshold / achieved value / status:** Threshold: `valid_rate >= 30%, N >= 10, action change > 0, Y_probe-Y_direct >= +5pp OR invalid drop >= 15%` | Achieved: `valid_rate=1.00, N=5, P-D=+0.00pp, P-M=+0.00pp, inv_drop=100.0%, act_chg=0/5` | **INCONCLUSIVE**
- **Next action permitted by protocol:** Stop Direction C.
- **Reproduce command:** `uv run python scripts/run_vnext_ms.py analyze --run-id MSC1_pilot24 --offline`

## Plots
- `D:\project\RiCL-vnext-ms\artifacts\vnext\MSC1_pilot24\plots\MSC1_active_explore.png`

## Arm Summary

| Arm | mean_invalid_attempts | mean_tokens | mean_usd | n_tasks | success_rate |
|---|---|---|---|---|---|
| C1-Direct | 0.1 | 1785.8 | 0.00036 | 5 | 0.2 |
| C1-Probe | 0.0 | 1585.0 | 0.0003 | 5 | 0.2 |
| C1-Masked | 0.0 | 1691.0 | 0.00036 | 5 | 0.2 |


---

# MSC1 · Hypothesis-Discriminative Active Exploration

- **Run ID / Git commit / config hash / manifest hash:** `MSC1_ci2` / `7495393` / `64e7a41de068` / `f720596c34e3`
- **Preregistered hypothesis, estimand and unit:** Discriminative read-only probes alter committed action families and outperform blind commits. | Estimand: `paired post-probe Y_true difference and action-family switch rate` | Unit: `independent coding checkpoint / task`
- **Environment, model, provider, data roles:** PyWorkspaceEnv (BigCodeBench-Hard + BigCodeBench, isolated hidden tests) | `glm-5.3-flash` @ `tokenrhythm.studio` | Split: `C_pilot_dev`
- **N sampled / started / evaluable / triggered / independent clusters:** 40 / 40 / 5 / 5 / 4
- **Arms, exact differences, resource cap:** C1-Masked, C1-Probe, C1-Direct | Cap: `{"split": "C_pilot_dev", "n_tasks_collect": 40, "target_checkpoints": 24, "n_repeats_core": 8, "prefix_max_llm_calls": 5, "prefix_max_tool_calls": 10, "commit_max_llm_calls": 4, "commit_max_tool_calls": 6, "gate_min_valid_states": 10, "gate_valid_rate": 0.3, "gate_diff_pp": 5.0, "gate_invalid_cost_drop_pct": 15.0}`
- **Primary paired results and 95% CI:** `{"Y_probe_minus_Y_direct": {"n": 5, "mean_a": 0.4, "mean_b": 0.3, "diff": 0.1, "ci_low": 0.0, "ci_high": 0.3}, "Y_probe_minus_Y_masked": {"n": 5, "mean_a": 0.4, "mean_b": 0.4, "diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}, "invalid_attempt_drop_pct": 0.0}`
- **Secondary diagnostics, negative results and missing data:** `{"triggered_count": 5, "valid_discriminative_pool_count": 5, "valid_pool_rate": 1.0, "action_change_vs_direct_rate": 0.0, "action_change_vs_masked_rate": 0.0, "probe_unknown_rate": 0.0}`
- **Costs (all calls, retries, tokens, tools, time, dollars, unknown):** `{"llm_calls": 230, "retries": 8, "tool_calls": 203, "total_tokens": 238727, "total_usd": 0.05009, "any_usage_unknown": true}`
- **Leakage / isolation / reproducibility audit:** Isolated evaluator & zero hidden CoT verified.
- **Representative successes (from raw traces):**
  - `BigCodeBench/553` (arm=`C1-Masked`, rep=0, term=`completed`, reason=`all_tests_passed`, req_ids=['202612070107249c7091f71da845a6'])
  - `BigCodeBench/553` (arm=`C1-Direct`, rep=0, term=`completed`, reason=`all_tests_passed`, req_ids=['chatcmpl-20261207010723-edd71e4d-8d27-4aec-b65b-928171264a5f'])
  - `BigCodeBench/553` (arm=`C1-Probe`, rep=1, term=`completed`, reason=`all_tests_passed`, req_ids=['chatcmpl-20261207010733-9178e61b-8308-472d-af25-856f55f7fc61'])
- **Representative failures (from raw traces):**
  - `BigCodeBench/553` (arm=`C1-Probe`, rep=0, term=`completed`, reason=`tests_failed`, req_ids=['202612070107242511721bf7b84a3b'])
  - `BigCodeBench/553` (arm=`C1-Masked`, rep=1, term=`completed`, reason=`tests_failed`, req_ids=['202612070107339c27bf66e18e4cad'])
  - `BigCodeBench/553` (arm=`C1-Direct`, rep=1, term=`completed`, reason=`tests_failed`, req_ids=['as-c9zp1mhyfh'])
- **Main alternative explanations and unresolved limitations:** Read-only Python probes only; masked arm is mechanistic control.
- **Gate threshold / achieved value / status:** Threshold: `valid_rate >= 30%, N >= 10, action change > 0, Y_probe-Y_direct >= +5pp OR invalid drop >= 15%` | Achieved: `valid_rate=1.00, N=5, P-D=+10.00pp, P-M=+0.00pp, inv_drop=0.0%, act_chg=0/5` | **INCONCLUSIVE**
- **Next action permitted by protocol:** Stop Direction C.
- **Reproduce command:** `uv run python scripts/run_vnext_ms.py analyze --run-id MSC1_ci2 --offline`

## Plots
- `D:\project\RiCL-vnext-ms\artifacts\vnext\MSC1_ci2\plots\MSC1_active_explore.png`

## Arm Summary

| Arm | mean_invalid_attempts | mean_tokens | mean_usd | n_tasks | success_rate |
|---|---|---|---|---|---|
| C1-Masked | 0.4 | 2234.1 | 0.00045 | 5 | 0.4 |
| C1-Probe | 0.3 | 2368.7 | 0.00049 | 5 | 0.4 |
| C1-Direct | 0.3 | 2340.9 | 0.00051 | 5 | 0.3 |


---