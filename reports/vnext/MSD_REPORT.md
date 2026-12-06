# MSD · Direction D Consolidated Motivation Study Report



# MSD1 · Self-Evolving Intervention Policies

- **Run ID / Git commit / config hash / manifest hash:** `MSD1_pilot26` / `7495393` / `95da7b6680c2` / `8d63b7f34490`
- **Preregistered hypothesis, estimand and unit:** External meta-control over {CONTINUE, REPLAN, RESTART} learns state-dependent intervention policies from observed environment feedback. | Estimand: `grouped-CV & prequential Y_true / net utility gain over strongest fixed/rule baseline` | Unit: `independent checkpoint / task`
- **Environment, model, provider, data roles:** PyWorkspaceEnv (OBSERVED_ENV_FEEDBACK=public_check, EVAL_ONLY=hidden full suite) | `glm-5.3-flash` @ `tokenrhythm.studio` | Split: `D_pilot_dev`
- **N sampled / started / evaluable / triggered / independent clusters:** 5 / 5 / 5 / 5 / 3
- **Arms, exact differences, resource cap:** CONTINUE, REPLAN, RESTART | Cap: `{"split": "D_pilot_dev", "n_tasks_collect": 45, "target_checkpoints": 26, "n_repeats_per_action": 2, "prefix_max_llm_calls": 5, "prefix_max_tool_calls": 10, "recovery_max_llm_calls": 4, "recovery_max_tool_calls": 8, "gate_min_checkpoints": 15, "gate_gain_pp": 5.0, "gate_utility_gain_pct": 10.0}`
- **Primary paired results and 95% CI:** `{"grouped_cv_y_learn_minus_fixed": {"n": 5, "mean_a": 0.1, "mean_b": 0.0, "diff": 0.1, "ci_low": 0.0, "ci_high": 0.3}, "grouped_cv_util_learn_minus_fixed": {"n": 5, "mean_a": -0.029017, "mean_b": -0.12356, "diff": 0.094543, "ci_low": 0.001985, "ci_high": 0.276567}, "debiased_oracle_r1_r2_minus_fixed": {"n": 5, "mean_a": 0.2, "mean_b": 0.2, "diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}}`
- **Secondary diagnostics, negative results and missing data:** `{"bucket_best_actions": {"B_hi|F_lo|Mod": "CONTINUE"}, "n_distinct_best_actions": 1}`
- **Costs (all calls, retries, tokens, tools, time, dollars, unknown):** `{"llm_calls": 366, "retries": 50, "tool_calls": 308, "total_tokens": 307108, "total_usd": 0.06909, "any_usage_unknown": true}`
- **Leakage / isolation / reproducibility audit:** Isolated evaluator & zero hidden CoT verified.
- **Representative successes (from raw traces):**
  - `BigCodeBench/271` (arm=`CONTINUE`, rep=1, term=`max_steps`, reason=`all_tests_passed`, req_ids=['202612062324024d6c41b739c54b32', '20261206232407667d9b87fc364cbd'])
  - `BigCodeBench/271` (arm=`CONTINUE`, rep=0, term=`max_steps`, reason=`all_tests_passed`, req_ids=['2026120623232285a1bdfa90df4ac2', '20261206232607cdf78764162f4d59'])
  - `BigCodeBench/1057` (arm=`RESTART`, rep=0, term=`max_steps`, reason=`all_tests_passed`, req_ids=['2026120623262480f26cc1e7514230', '20261206232633f43e0dcca30f46b7'])
- **Representative failures (from raw traces):**
  - `BigCodeBench/636` (arm=`CONTINUE`, rep=1, term=`max_steps`, reason=`tests_failed`, req_ids=['202612062323224bd47df5c47c43a5', '2026120623232431c6dc795a504b20'])
  - `BigCodeBench/636` (arm=`CONTINUE`, rep=0, term=`max_steps`, reason=`tests_failed`, req_ids=['chatcmpl-20261206232322-83cf6f09-fda9-4aa8-acf6-9ce4d6e0818d', 'as-nqma4zfqje'])
  - `BigCodeBench/636` (arm=`REPLAN`, rep=0, term=`completed`, reason=`tests_failed`, req_ids=['202612062323227424ee870df44bd8', '2026120623234947a74eec2f004815'])
- **Main alternative explanations and unresolved limitations:** OBSERVED_ENV_FEEDBACK uses single public_check method; full hidden tests only in EVAL_ONLY.
- **Gate threshold / achieved value / status:** Threshold: `>=15 ckpts, >=2 distinct best actions across state buckets, CV >= +5pp or util >= +10%` | Achieved: `ckpts=5, distinct_best=1, cv_y=+10.00pp, cv_util=+76.5%, debiased_oracle=+0.00pp` | **INCONCLUSIVE**
- **Next action permitted by protocol:** Stop Direction D.
- **Reproduce command:** `uv run python scripts/run_vnext_ms.py analyze --run-id MSD1_pilot26 --offline`

## Plots
- `D:\project\RiCL-vnext-ms\artifacts\vnext\MSD1_pilot26\plots\MSD1_meta_control.png`

## Arm Summary

| Arm | mean_tokens | mean_utility | n_tasks | y_env_rate | y_true_rate |
|---|---|---|---|---|---|
| CONTINUE | 4233.7 | 0.0704 | 5 | 0.1 | 0.2 |
| REPLAN | 5027.1 | -0.0494 | 5 | 0.1 | 0.1 |
| RESTART | 4210.7 | -0.029 | 5 | 0.2 | 0.1 |


---

# MSD1 · Self-Evolving Intervention Policies

- **Run ID / Git commit / config hash / manifest hash:** `MSD1_ci2` / `7495393` / `95da7b6680c2` / `f720596c34e3`
- **Preregistered hypothesis, estimand and unit:** External meta-control over {CONTINUE, REPLAN, RESTART} learns state-dependent intervention policies from observed environment feedback. | Estimand: `grouped-CV & prequential Y_true / net utility gain over strongest fixed/rule baseline` | Unit: `independent checkpoint / task`
- **Environment, model, provider, data roles:** PyWorkspaceEnv (OBSERVED_ENV_FEEDBACK=public_check, EVAL_ONLY=hidden full suite) | `glm-5.3-flash` @ `tokenrhythm.studio` | Split: `D_pilot_dev`
- **N sampled / started / evaluable / triggered / independent clusters:** 10 / 10 / 10 / 10 / 6
- **Arms, exact differences, resource cap:** CONTINUE, REPLAN, RESTART | Cap: `{"split": "D_pilot_dev", "n_tasks_collect": 45, "target_checkpoints": 26, "n_repeats_per_action": 2, "prefix_max_llm_calls": 5, "prefix_max_tool_calls": 10, "recovery_max_llm_calls": 4, "recovery_max_tool_calls": 8, "gate_min_checkpoints": 15, "gate_gain_pp": 5.0, "gate_utility_gain_pct": 10.0}`
- **Primary paired results and 95% CI:** `{"grouped_cv_y_learn_minus_fixed": {"n": 10, "mean_a": 0.45, "mean_b": 0.45, "diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}, "grouped_cv_util_learn_minus_fixed": {"n": 10, "mean_a": 0.291412, "mean_b": 0.291412, "diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}, "debiased_oracle_r1_r2_minus_fixed": {"n": 10, "mean_a": 0.3, "mean_b": 0.6, "diff": -0.3, "ci_low": -0.6, "ci_high": 0.0}}`
- **Secondary diagnostics, negative results and missing data:** `{"bucket_best_actions": {"Err_Logic|F_once|Mod_Heavy": "CONTINUE", "Err_Syn|F_once|Mod_Heavy": "CONTINUE", "Err_Logic|F_once|Mod_Light": "CONTINUE"}, "n_distinct_best_actions": 1}`
- **Costs (all calls, retries, tokens, tools, time, dollars, unknown):** `{"llm_calls": 456, "retries": 29, "tool_calls": 411, "total_tokens": 503181, "total_usd": 0.11417, "any_usage_unknown": true}`
- **Leakage / isolation / reproducibility audit:** Isolated evaluator & zero hidden CoT verified.
- **Representative successes (from raw traces):**
  - `BigCodeBench/906` (arm=`CONTINUE`, rep=1, term=`completed`, reason=`all_tests_passed`, req_ids=['202612070110469b5dc7ef338c4c0f', '20261207011049e1f09c58925b4269'])
  - `BigCodeBench/906` (arm=`CONTINUE`, rep=0, term=`max_steps`, reason=`all_tests_passed`, req_ids=['as-ammw5q91a1', '20261207011049904e9fb4068849c7'])
  - `BigCodeBench/906` (arm=`RESTART`, rep=0, term=`max_steps`, reason=`all_tests_passed`, req_ids=['20261207011046155151b84f1147a7', 'as-kvq17m1xhs'])
- **Representative failures (from raw traces):**
  - `BigCodeBench/906` (arm=`REPLAN`, rep=0, term=`max_steps`, reason=`tests_failed`, req_ids=['202612070110467754d86e5b5240d8', 'as-p3bg1ihhqw'])
  - `BigCodeBench/906` (arm=`REPLAN`, rep=1, term=`max_steps`, reason=`tests_failed`, req_ids=['202612070110469ee14445b6494cff', '2026120701105129ce239b8aef4915'])
  - `BigCodeBench/123` (arm=`CONTINUE`, rep=0, term=`max_steps`, reason=`tests_failed`, req_ids=['20261207011046a89e67a2dbc441e7', '202612070110578dfc2cb612474dfb'])
- **Main alternative explanations and unresolved limitations:** OBSERVED_ENV_FEEDBACK uses single public_check method; full hidden tests only in EVAL_ONLY.
- **Gate threshold / achieved value / status:** Threshold: `>=15 ckpts, >=2 distinct best actions across state buckets, CV >= +5pp or util >= +10%` | Achieved: `ckpts=10, distinct_best=1, cv_y=+0.00pp, cv_util=+0.0%, debiased_oracle=-30.00pp` | **INCONCLUSIVE**
- **Next action permitted by protocol:** Stop Direction D.
- **Reproduce command:** `uv run python scripts/run_vnext_ms.py analyze --run-id MSD1_ci2 --offline`

## Plots
- `D:\project\RiCL-vnext-ms\artifacts\vnext\MSD1_ci2\plots\MSD1_meta_control.png`

## Arm Summary

| Arm | mean_tokens | mean_utility | n_tasks | y_env_rate | y_true_rate |
|---|---|---|---|---|---|
| CONTINUE | 5456.0 | 0.2914 | 10 | 0.3 | 0.45 |
| REPLAN | 5703.1 | -0.017 | 10 | 0.05 | 0.15 |
| RESTART | 5047.5 | 0.1001 | 10 | 0.1 | 0.25 |


---