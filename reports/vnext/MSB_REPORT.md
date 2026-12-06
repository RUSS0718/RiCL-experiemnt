# MSB · Direction B Consolidated Motivation Study Report



# MSB1 · Recoverability-Aware Agentic Execution

- **Run ID / Git commit / config hash / manifest hash:** `MSB1_pilot24` / `7495393` / `70dda5f158c9` / `8d63b7f34490`
- **Preregistered hypothesis, estimand and unit:** Recovery scope heterogeneity & provenance-gated asset reuse improve post-failure recovery. | Estimand: `paired post-checkpoint Y_true difference and token cost reduction` | Unit: `independent coding checkpoint / task`
- **Environment, model, provider, data roles:** PyWorkspaceEnv (BigCodeBench-Hard + BigCodeBench, isolated hidden tests) | `glm-5.3-flash` @ `tokenrhythm.studio` | Split: `B_pilot_dev`
- **N sampled / started / evaluable / triggered / independent clusters:** 40 / 40 / 4 / 4 / 4
- **Arms, exact differences, resource cap:** B1-R, B1-E, B1-F, B1-C | Cap: `{"split": "B_pilot_dev", "n_tasks_collect": 40, "target_checkpoints": 24, "n_repeats_core": 8, "prefix_max_llm_calls": 4, "prefix_max_tool_calls": 8, "recovery_max_llm_calls": 5, "recovery_max_tool_calls": 10, "gate_min_triggers": 10, "gate_diff_pp": 5.0, "gate_cost_drop_pct": 15.0}`
- **Primary paired results and 95% CI:** `{"paired_vs_continue": {"B1-R_minus_B1-C": {"n": 4, "mean_a": 0.125, "mean_b": 0.25, "diff": -0.125, "ci_low": -0.375, "ci_high": 0.0}, "B1-E_minus_B1-C": {"n": 4, "mean_a": 0.25, "mean_b": 0.25, "diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}, "B1-F_minus_B1-C": {"n": 4, "mean_a": 0.25, "mean_b": 0.25, "diff": 0.0, "ci_low": -0.375, "ci_high": 0.375}}, "debiased_r1_select_r2_eval_vs_C": {"n": 4, "mean_a": 0.0, "mean_b": 0.25, "diff": -0.25, "ci_low": -0.75, "ci_high": 0.0}, "heterogeneity_best_counts": {"B1-F": 1}}`
- **Secondary diagnostics, negative results and missing data:** `{"prefix_collected": 40, "trigger_rate": 0.1, "n_arms_beating_continue_somewhere": 1, "max_cost_drop_pct": 16.56}`
- **Costs (all calls, retries, tokens, tools, time, dollars, unknown):** `{"llm_calls": 321, "retries": 7, "tool_calls": 274, "total_tokens": 441758, "total_usd": 0.11794, "any_usage_unknown": true}`
- **Leakage / isolation / reproducibility audit:** Isolated evaluator & zero hidden CoT verified.
- **Representative successes (from raw traces):**
  - `BigCodeBench/557` (arm=`B1-F`, rep=0, term=`max_steps`, reason=`all_tests_passed`, req_ids=['chatcmpl-20261206224547-4917ef43-d3ba-4fb1-9108-70a42356272f', '202612062246399df23c25f86f44d7'])
  - `BigCodeBench/557` (arm=`B1-E`, rep=0, term=`max_steps`, reason=`all_tests_passed`, req_ids=['202612062246295e7e99b128b7417f', 'chatcmpl-20261206224731-2ce4d322-6f70-4996-b2e1-e3304061ce6e'])
  - `BigCodeBench/557` (arm=`B1-C`, rep=1, term=`max_steps`, reason=`all_tests_passed`, req_ids=['chatcmpl-20261206225012-f4364e2f-cf93-48ae-8c46-278b0c509f82', '20261206225028dc7d0f194ed3488f'])
- **Representative failures (from raw traces):**
  - `BigCodeBench/120` (arm=`B1-R`, rep=0, term=`max_steps`, reason=`tests_failed`, req_ids=['2026120622394235e7444867e546a1', 'as-6ebxgpnjfp'])
  - `BigCodeBench/120` (arm=`B1-E`, rep=0, term=`max_steps`, reason=`tests_failed`, req_ids=['20261206223942446a9d1079024d88', '20261206223949346c8650782244a7'])
  - `BigCodeBench/120` (arm=`B1-F`, rep=0, term=`max_steps`, reason=`tests_failed`, req_ids=['202612062239429f02d148d70a4894', 'as-4dj63dyg35'])
- **Main alternative explanations and unresolved limitations:** Python workspace recovery only (ALFWorld/SWE-bench Docker blocked on host).
- **Gate threshold / achieved value / status:** Threshold: `>=10 triggers, >=2 distinct beneficial recovery scopes, >=5pp gain or >=15% cost drop` | Achieved: `triggers=4, beneficial_scopes=1, max_arm_gain=+0.00pp, debiased_oracle=-25.00pp, max_cost_drop=16.6%` | **INCONCLUSIVE**
- **Next action permitted by protocol:** Stop Direction B.
- **Reproduce command:** `uv run python scripts/run_vnext_ms.py analyze --run-id MSB1_pilot24 --offline`

## Plots
- `D:\project\RiCL-vnext-ms\artifacts\vnext\MSB1_pilot24\plots\MSB1_recovery_pareto.png`

## Arm Summary

| Arm | mean_tokens | mean_tool_calls | mean_usd | n_tasks | recovery_success_rate |
|---|---|---|---|---|---|
| B1-R | 7921.9 | 4.62 | 0.00201 | 4 | 0.125 |
| B1-E | 9308.8 | 4.0 | 0.00262 | 4 | 0.25 |
| B1-F | 9453.0 | 3.88 | 0.00272 | 4 | 0.25 |
| B1-C | 9493.8 | 3.88 | 0.00266 | 4 | 0.25 |


---

# MSB1 · Recoverability-Aware Agentic Execution

- **Run ID / Git commit / config hash / manifest hash:** `MSB1_v2` / `7495393` / `a9dd2fa8e6d8` / `8d63b7f34490`
- **Preregistered hypothesis, estimand and unit:** Recovery scope heterogeneity & provenance-gated asset reuse improve post-failure recovery. | Estimand: `paired post-checkpoint Y_true difference and token cost reduction` | Unit: `independent coding checkpoint / task`
- **Environment, model, provider, data roles:** PyWorkspaceEnv (BigCodeBench-Hard + BigCodeBench, isolated hidden tests) | `glm-5.3-flash` @ `tokenrhythm.studio` | Split: `B_pilot_dev`
- **N sampled / started / evaluable / triggered / independent clusters:** 40 / 40 / 4 / 4 / 4
- **Arms, exact differences, resource cap:** B1-E, B1-F, B1-C, B1-R | Cap: `{"split": "B_pilot_dev", "n_tasks_collect": 40, "target_checkpoints": 24, "n_repeats_core": 8, "prefix_max_llm_calls": 5, "prefix_max_tool_calls": 10, "recovery_max_llm_calls": 5, "recovery_max_tool_calls": 10, "gate_min_triggers": 10, "gate_diff_pp": 5.0, "gate_cost_drop_pct": 15.0}`
- **Primary paired results and 95% CI:** `{"paired_vs_continue": {"B1-E_minus_B1-C": {"n": 4, "mean_a": 0.5, "mean_b": 0.125, "diff": 0.375, "ci_low": 0.0, "ci_high": 0.75}, "B1-F_minus_B1-C": {"n": 4, "mean_a": 0.125, "mean_b": 0.125, "diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}, "B1-R_minus_B1-C": {"n": 4, "mean_a": 0.25, "mean_b": 0.125, "diff": 0.125, "ci_low": 0.0, "ci_high": 0.375}}, "debiased_r1_select_r2_eval_vs_C": {"n": 4, "mean_a": 0.5, "mean_b": 0.25, "diff": 0.25, "ci_low": 0.0, "ci_high": 0.75}, "heterogeneity_best_counts": {"B1-E": 2}}`
- **Secondary diagnostics, negative results and missing data:** `{"prefix_collected": 40, "trigger_rate": 0.1, "n_arms_beating_continue_somewhere": 2, "max_cost_drop_pct": 1.62}`
- **Costs (all calls, retries, tokens, tools, time, dollars, unknown):** `{"llm_calls": 348, "retries": 14, "tool_calls": 311, "total_tokens": 467437, "total_usd": 0.11945, "any_usage_unknown": true}`
- **Leakage / isolation / reproducibility audit:** Isolated evaluator & zero hidden CoT verified.
- **Representative successes (from raw traces):**
  - `BigCodeBench/274` (arm=`B1-E`, rep=0, term=`max_steps`, reason=`all_tests_passed`, req_ids=['20261206230701fc3e8ea78e0c4f39', '2026120623070871818162c5484593'])
  - `BigCodeBench/557` (arm=`B1-C`, rep=0, term=`max_steps`, reason=`all_tests_passed`, req_ids=['202612062307449f6eebb22b3d44e0', '20261206230753196a46de2bc445cf'])
  - `BigCodeBench/274` (arm=`B1-E`, rep=1, term=`max_steps`, reason=`all_tests_passed`, req_ids=['2026120623073059054f2c6fae43e8', '202612062307389caa98a1f91b4f86'])
- **Representative failures (from raw traces):**
  - `BigCodeBench/120` (arm=`B1-E`, rep=1, term=`max_steps`, reason=`tests_failed`, req_ids=['20261206230411bd43b95725214aac', '202612062304278ac5667549444e8f'])
  - `BigCodeBench/120` (arm=`B1-F`, rep=1, term=`max_steps`, reason=`tests_failed`, req_ids=['as-b8ixwcwpck', '20261206230452c23bb66e99cc4237'])
  - `BigCodeBench/120` (arm=`B1-C`, rep=1, term=`max_steps`, reason=`tests_failed`, req_ids=['20261206230411691a68508a3d4add', '2026120623041941f0aa9760f74dbc'])
- **Main alternative explanations and unresolved limitations:** Python workspace recovery only (ALFWorld/SWE-bench Docker blocked on host).
- **Gate threshold / achieved value / status:** Threshold: `>=10 triggers, >=2 distinct beneficial recovery scopes, >=5pp gain or >=15% cost drop` | Achieved: `triggers=4, beneficial_scopes=2, max_arm_gain=+37.50pp, debiased_oracle=+25.00pp, max_cost_drop=1.6%` | **INCONCLUSIVE**
- **Next action permitted by protocol:** Stop Direction B.
- **Reproduce command:** `uv run python scripts/run_vnext_ms.py analyze --run-id MSB1_v2 --offline`

## Plots
- `D:\project\RiCL-vnext-ms\artifacts\vnext\MSB1_v2\plots\MSB1_recovery_pareto.png`

## Arm Summary

| Arm | mean_tokens | mean_tool_calls | mean_usd | n_tasks | recovery_success_rate |
|---|---|---|---|---|---|
| B1-E | 8752.5 | 4.25 | 0.00233 | 4 | 0.5 |
| B1-F | 9700.4 | 4.12 | 0.00282 | 4 | 0.125 |
| B1-C | 8896.2 | 4.38 | 0.00234 | 4 | 0.125 |
| B1-R | 10346.4 | 4.38 | 0.00288 | 4 | 0.25 |


---

# MSB1 · Recoverability-Aware Agentic Execution

- **Run ID / Git commit / config hash / manifest hash:** `MSB1_ci2` / `7495393` / `a9dd2fa8e6d8` / `f720596c34e3`
- **Preregistered hypothesis, estimand and unit:** Recovery scope heterogeneity & provenance-gated asset reuse improve post-failure recovery. | Estimand: `paired post-checkpoint Y_true difference and token cost reduction` | Unit: `independent coding checkpoint / task`
- **Environment, model, provider, data roles:** PyWorkspaceEnv (BigCodeBench-Hard + BigCodeBench, isolated hidden tests) | `glm-5.3-flash` @ `tokenrhythm.studio` | Split: `B_pilot_dev`
- **N sampled / started / evaluable / triggered / independent clusters:** 40 / 40 / 7 / 7 / 5
- **Arms, exact differences, resource cap:** B1-F, B1-C, B1-E, B1-R | Cap: `{"split": "B_pilot_dev", "n_tasks_collect": 40, "target_checkpoints": 24, "n_repeats_core": 8, "prefix_max_llm_calls": 5, "prefix_max_tool_calls": 10, "recovery_max_llm_calls": 5, "recovery_max_tool_calls": 10, "gate_min_triggers": 10, "gate_diff_pp": 5.0, "gate_cost_drop_pct": 15.0}`
- **Primary paired results and 95% CI:** `{"paired_vs_continue": {"B1-F_minus_B1-C": {"n": 7, "mean_a": 0.285714, "mean_b": 0.142857, "diff": 0.142857, "ci_low": 0.0, "ci_high": 0.357143}, "B1-E_minus_B1-C": {"n": 7, "mean_a": 0.357143, "mean_b": 0.142857, "diff": 0.214286, "ci_low": 0.0, "ci_high": 0.5}, "B1-R_minus_B1-C": {"n": 7, "mean_a": 0.285714, "mean_b": 0.142857, "diff": 0.142857, "ci_low": -0.142857, "ci_high": 0.357143}}, "debiased_r1_select_r2_eval_vs_C": {"n": 7, "mean_a": 0.285714, "mean_b": 0.142857, "diff": 0.142857, "ci_low": -0.285714, "ci_high": 0.571429}, "heterogeneity_best_counts": {"B1-R": 1, "B1-E": 1, "B1-F": 2}}`
- **Secondary diagnostics, negative results and missing data:** `{"prefix_collected": 40, "trigger_rate": 0.175, "n_arms_beating_continue_somewhere": 3, "max_cost_drop_pct": 9.34}`
- **Costs (all calls, retries, tokens, tools, time, dollars, unknown):** `{"llm_calls": 473, "retries": 29, "tool_calls": 401, "total_tokens": 661605, "total_usd": 0.16817, "any_usage_unknown": true}`
- **Leakage / isolation / reproducibility audit:** Isolated evaluator & zero hidden CoT verified.
- **Representative successes (from raw traces):**
  - `BigCodeBench/120` (arm=`B1-R`, rep=1, term=`max_steps`, reason=`all_tests_passed`, req_ids=['20261207004839428d8b5283194a88', '202612070048466b3003a1ee8b4e89'])
  - `BigCodeBench/274` (arm=`B1-E`, rep=0, term=`max_steps`, reason=`all_tests_passed`, req_ids=['2026120700505645d99e93eae1406f', 'as-j8iyerp11j'])
  - `BigCodeBench/274` (arm=`B1-F`, rep=0, term=`max_steps`, reason=`all_tests_passed`, req_ids=['202612070051202017bd79b0844630', '20261207005127e4501a82e7634aa1'])
- **Representative failures (from raw traces):**
  - `BigCodeBench/120` (arm=`B1-F`, rep=0, term=`max_steps`, reason=`tests_failed`, req_ids=['202612070048398b00c15f1853433a', '202612070048421fb5f48f0ddb4a17'])
  - `BigCodeBench/124` (arm=`B1-C`, rep=0, term=`completed`, reason=`tests_failed`, req_ids=['20261207004920a14c96bb9ddd4410', 'as-5s4qykmsqh'])
  - `BigCodeBench/124` (arm=`B1-E`, rep=0, term=`max_steps`, reason=`tests_failed`, req_ids=['202612070048391603ffca0ab84a4b', 'as-ss237buzkv'])
- **Main alternative explanations and unresolved limitations:** Python workspace recovery only (ALFWorld/SWE-bench Docker blocked on host).
- **Gate threshold / achieved value / status:** Threshold: `>=10 triggers, >=2 distinct beneficial recovery scopes, >=5pp gain or >=15% cost drop` | Achieved: `triggers=7, beneficial_scopes=3, max_arm_gain=+21.43pp, debiased_oracle=+14.29pp, max_cost_drop=9.3%` | **INCONCLUSIVE**
- **Next action permitted by protocol:** Stop Direction B.
- **Reproduce command:** `uv run python scripts/run_vnext_ms.py analyze --run-id MSB1_ci2 --offline`

## Plots
- `D:\project\RiCL-vnext-ms\artifacts\vnext\MSB1_ci2\plots\MSB1_recovery_pareto.png`

## Arm Summary

| Arm | mean_tokens | mean_tool_calls | mean_usd | n_tasks | recovery_success_rate |
|---|---|---|---|---|---|
| B1-F | 7417.2 | 4.5 | 0.00185 | 7 | 0.2857 |
| B1-C | 8181.8 | 4.5 | 0.00205 | 7 | 0.1429 |
| B1-E | 9448.9 | 4.21 | 0.00266 | 7 | 0.3571 |
| B1-R | 9629.9 | 4.0 | 0.00265 | 7 | 0.2857 |


---