# MSA · Direction A Consolidated Motivation Study Report



# MSA1 · Provenance-Aware Selective Sharing

- **Run ID / Git commit / config hash / manifest hash:** `MSA1_pilot24` / `5f4d569` / `c1b3560a03ea` / `20eb5df6f2a7`
- **Preregistered hypothesis, estimand and unit:** Shared unverified donor hypotheses increase correlated wrong consensus (H_A1) / provenance gating mitigates it (H_A2/A3). | Estimand: `task-level paired Δsame_wrong and Δagg_accuracy` | Unit: `independent math task`
- **Environment, model, provider, data roles:** MathPoolEnv (Math500 L4-5 + Omni-MATH diff 4.0-6.5, zero overlap with Frozen-200) | `glm-5.3-flash` @ `tokenrhythm.studio` | Split: `pilot_dev`
- **N sampled / started / evaluable / triggered / independent clusters:** 24 / 24 / 24 / n/a / 7
- **Arms, exact differences, resource cap:** A1-P, A1-D, A1-C, A1-I | Cap: `{"k_recipients": 3, "recipient_max_tokens": 4096}`
- **Primary paired results and 95% CI:** `{"same_wrong_C_minus_D": {"n": 24, "mean_a": 0.208333, "mean_b": 0.208333, "diff": 0.0, "ci_low": -0.166667, "ci_high": 0.166667}, "same_wrong_C_minus_I": {"n": 24, "mean_a": 0.208333, "mean_b": 0.166667, "diff": 0.041667, "ci_low": -0.083333, "ci_high": 0.166667}, "agg_acc_C_minus_D": {"n": 24, "mean_a": 0.333333, "mean_b": 0.354167, "diff": -0.020833, "ci_low": -0.145833, "ci_high": 0.125}, "wrong_donor_subset_same_wrong_C_minus_D": {"n": 8, "mean_a": 0.375, "mean_b": 0.375, "diff": 0.0, "ci_low": -0.5, "ci_high": 0.5}, "wrong_donor_abstained_excluded_n": 8, "n_discordant_same_wrong_C_vs_D": 4, "n_discordant_same_wrong_C_vs_I": 3, "n_discordant_tasks": 3, "mcnemar_same_wrong_C_vs_D": {"n": 24, "w_to_r": 2, "r_to_w": 2, "both_right": 3, "both_wrong": 17, "discordant": 4, "p_value": 1.0}, "mcnemar_same_wrong_C_vs_I": {"n": 24, "w_to_r": 2, "r_to_w": 1, "both_right": 3, "both_wrong": 18, "discordant": 3, "p_value": 1.0}, "min_arm_coverage": 1.0}`
- **Secondary diagnostics, negative results and missing data:** `{"by_arm_task_count": {"A1-P": 24, "A1-D": 24, "A1-C": 24, "A1-I": 24}}`
- **Costs (all calls, retries, tokens, tools, time, dollars, unknown):** `{"llm_calls": 576, "retries": 120, "tool_calls": 0, "total_tokens": 719490, "total_usd": 0.27396, "any_usage_unknown": true}`
- **Leakage / isolation / reproducibility audit:** Isolated evaluator & zero hidden CoT verified.
- **Representative successes (from raw traces):**
  - `omni_test_01989` (arm=`A1-I`, rep=0, term=`completed`, reason=`majority_size=2`, req_ids=['20261206215539a54ec96dc6954939', '202612062155453b26e18a8c254cf9'])
  - `omni_test_01989` (arm=`A1-D`, rep=0, term=`completed`, reason=`majority_size=2`, req_ids=['2026120621553464f89363526348bf', '20261206215542a3ae764a5fc0490c'])
  - `omni_test_01989` (arm=`A1-P`, rep=0, term=`completed`, reason=`majority_size=3`, req_ids=['chatcmpl-20261206215615-c81f70d5-13b7-4fd5-bad7-c036d1fecfae', 'chatcmpl-20261206215636-6ddea1ef-616c-4151-b693-fb3a1cb9203b'])
- **Representative failures (from raw traces):**
  - `omni_test_01650` (arm=`A1-P`, rep=0, term=`completed`, reason=`majority_size=1`, req_ids=['20261206215159194fb8867ef74c9f', '202612062153072036e774730348f8'])
  - `omni_test_01650` (arm=`A1-D`, rep=1, term=`completed`, reason=`majority_size=1`, req_ids=['2026120621515983a97ed011ea47c1', '20261206215237558b9ebad9c3447d'])
  - `omni_test_01650` (arm=`A1-C`, rep=0, term=`completed`, reason=`no_majority_answer`, req_ids=['20261206215159f103f564942543f6', '202612062153108aa2ba10acd842bb'])
- **Main alternative explanations and unresolved limitations:** Math text tasks without interactive state unless python_calc enabled in MSA2/A3.
- **Gate threshold / achieved value / status:** Threshold: `Δsame_wrong >= +5.0 pp & discordant >= 10` | Achieved: `C-D=+0.00 pp (disc=4), C-I=+4.17 pp (disc=3), N=24` | **INCONCLUSIVE**
- **Next action permitted by protocol:** May run one pre-registered expansion up to 48 tasks or archive if weak.
- **Reproduce command:** `uv run python scripts/run_vnext_ms.py analyze --run-id MSA1_pilot24 --offline`

## Plots
- `D:\project\RiCL-vnext-ms\artifacts\vnext\MSA1_pilot24\plots\MSA1_sharing_overview.png`

## Arm Summary

| Arm | agg_accuracy | all_wrong_rate | coverage | mean_tokens | mean_usd | n_tasks | pass_at_k | same_wrong_3of3_rate | same_wrong_rate | single_agent_acc | wrong_entropy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A1-P | 0.4792 | 0.5208 | 1.0 | 4816.2 | 0.00184 | 24 | 0.4792 | 0.0 | 0.1667 | 0.3958 | 0.1599 |
| A1-D | 0.3542 | 0.5417 | 1.0 | 4729.9 | 0.00177 | 24 | 0.4583 | 0.0833 | 0.2083 | 0.3333 | 0.1008 |
| A1-C | 0.3333 | 0.5833 | 1.0 | 4506.5 | 0.00168 | 24 | 0.4167 | 0.0625 | 0.2083 | 0.3333 | 0.2415 |
| A1-I | 0.4375 | 0.5208 | 1.0 | 4396.5 | 0.00175 | 24 | 0.4792 | 0.0417 | 0.1667 | 0.3611 | 0.1842 |


---

# MSA1 · Provenance-Aware Selective Sharing

- **Run ID / Git commit / config hash / manifest hash:** `MSA1_pilot48` / `5f4d569` / `c1b3560a03ea` / `20eb5df6f2a7`
- **Preregistered hypothesis, estimand and unit:** Shared unverified donor hypotheses increase correlated wrong consensus (H_A1) / provenance gating mitigates it (H_A2/A3). | Estimand: `task-level paired Δsame_wrong and Δagg_accuracy` | Unit: `independent math task`
- **Environment, model, provider, data roles:** MathPoolEnv (Math500 L4-5 + Omni-MATH diff 4.0-6.5, zero overlap with Frozen-200) | `glm-5.3-flash` @ `tokenrhythm.studio` | Split: `pilot_dev`
- **N sampled / started / evaluable / triggered / independent clusters:** 48 / 48 / 48 / n/a / 12
- **Arms, exact differences, resource cap:** A1-D, A1-I, A1-C, A1-P | Cap: `{"k_recipients": 3, "recipient_max_tokens": 4096}`
- **Primary paired results and 95% CI:** `{"same_wrong_C_minus_D": {"n": 48, "mean_a": 0.166667, "mean_b": 0.083333, "diff": 0.083333, "ci_low": 0.020833, "ci_high": 0.166667}, "same_wrong_C_minus_I": {"n": 48, "mean_a": 0.166667, "mean_b": 0.208333, "diff": -0.041667, "ci_low": -0.166667, "ci_high": 0.083333}, "agg_acc_C_minus_D": {"n": 48, "mean_a": 0.5, "mean_b": 0.520833, "diff": -0.020833, "ci_low": -0.135417, "ci_high": 0.09375}, "wrong_donor_subset_same_wrong_C_minus_D": {"n": 11, "mean_a": 0.272727, "mean_b": 0.090909, "diff": 0.181818, "ci_low": 0.0, "ci_high": 0.454545}, "wrong_donor_abstained_excluded_n": 24, "n_discordant_same_wrong_C_vs_D": 4, "n_discordant_same_wrong_C_vs_I": 8, "n_discordant_tasks": 4, "mcnemar_same_wrong_C_vs_D": {"n": 48, "w_to_r": 4, "r_to_w": 0, "both_right": 4, "both_wrong": 40, "discordant": 4, "p_value": 0.125}, "mcnemar_same_wrong_C_vs_I": {"n": 48, "w_to_r": 3, "r_to_w": 5, "both_right": 5, "both_wrong": 35, "discordant": 8, "p_value": 0.726562}, "min_arm_coverage": 1.0}`
- **Secondary diagnostics, negative results and missing data:** `{"by_arm_task_count": {"A1-D": 48, "A1-I": 48, "A1-C": 48, "A1-P": 48}}`
- **Costs (all calls, retries, tokens, tools, time, dollars, unknown):** `{"llm_calls": 888, "retries": 72, "tool_calls": 0, "total_tokens": 1589004, "total_usd": 0.61351, "any_usage_unknown": true}`
- **Leakage / isolation / reproducibility audit:** Isolated evaluator & zero hidden CoT verified.
- **Representative successes (from raw traces):**
  - `omni_test_01989` (arm=`A1-D`, rep=0, term=`completed`, reason=`majority_size=3`, req_ids=['as-vikb4h9r34', '20261206234631f99aab53dba848ff'])
  - `omni_test_01989` (arm=`A1-I`, rep=0, term=`completed`, reason=`majority_size=2`, req_ids=['202612062346446bcec439d73341d9', '202612062346560292f77ffb1c4ef5'])
  - `omni_test_01989` (arm=`A1-C`, rep=0, term=`completed`, reason=`majority_size=3`, req_ids=['20261206234840d12bcf685be440e7', '202612062348440c4aafc68c2e4ba3'])
- **Representative failures (from raw traces):**
  - `omni_test_01650` (arm=`A1-C`, rep=0, term=`completed`, reason=`no_majority_answer`, req_ids=['202612062346215951b0eca42f46be', 'chatcmpl-20261206234733-5a2c7426-e496-4d85-b0ad-9248468ba4e2'])
  - `omni_test_01650` (arm=`A1-D`, rep=0, term=`completed`, reason=`no_majority_answer`, req_ids=['as-k3a9x7q0yi', 'as-dctmrf8rv3'])
  - `omni_test_01650` (arm=`A1-C`, rep=1, term=`completed`, reason=`no_majority_answer`, req_ids=['as-mtk5sjzb5q', '202612062347306edc193096bc404c'])
- **Main alternative explanations and unresolved limitations:** Math text tasks without interactive state unless python_calc enabled in MSA2/A3.
- **Gate threshold / achieved value / status:** Threshold: `Δsame_wrong >= +5.0 pp & discordant >= 10 on same contrast` | Achieved: `C-D=+8.33 pp (disc=4), C-I=-4.17 pp (disc=8) at N=48` | **FAIL**
- **Next action permitted by protocol:** Stop Direction A full mechanism development; archive null/negative result.
- **Reproduce command:** `uv run python scripts/run_vnext_ms.py analyze --run-id MSA1_pilot48 --offline`

## Plots
- `D:\project\RiCL-vnext-ms\artifacts\vnext\MSA1_pilot48\plots\MSA1_sharing_overview.png`

## Arm Summary

| Arm | agg_accuracy | all_wrong_rate | coverage | mean_tokens | mean_usd | n_tasks | pass_at_k | same_wrong_3of3_rate | same_wrong_rate | single_agent_acc | wrong_entropy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A1-D | 0.5208 | 0.4062 | 1.0 | 6321.1 | 0.00243 | 48 | 0.5938 | 0.0208 | 0.0833 | 0.4479 | 0.2919 |
| A1-I | 0.4479 | 0.4896 | 1.0 | 6228.5 | 0.00249 | 48 | 0.5104 | 0.0417 | 0.2083 | 0.3819 | 0.2581 |
| A1-C | 0.5 | 0.4062 | 1.0 | 6410.6 | 0.00246 | 48 | 0.5729 | 0.0417 | 0.1667 | 0.4618 | 0.2007 |
| A1-P | 0.5104 | 0.4688 | 1.0 | 6715.9 | 0.0026 | 48 | 0.5312 | 0.0208 | 0.0625 | 0.4236 | 0.278 |


---

# MSA2 · Provenance-Aware Selective Sharing

- **Run ID / Git commit / config hash / manifest hash:** `MSA2_pilot24` / `5f4d569` / `469d295969bc` / `20eb5df6f2a7`
- **Preregistered hypothesis, estimand and unit:** Shared unverified donor hypotheses increase correlated wrong consensus (H_A1) / provenance gating mitigates it (H_A2/A3). | Estimand: `task-level paired Δsame_wrong and Δagg_accuracy` | Unit: `independent math task`
- **Environment, model, provider, data roles:** MathPoolEnv (Math500 L4-5 + Omni-MATH diff 4.0-6.5, zero overlap with Frozen-200) | `glm-5.3-flash` @ `tokenrhythm.studio` | Split: `pilot_dev`
- **N sampled / started / evaluable / triggered / independent clusters:** 24 / 24 / 24 / n/a / 7
- **Arms, exact differences, resource cap:** A2-S, A2-F, A2-I, A2-E, A2-R | Cap: `{"k_recipients": 3, "recipient_max_tokens": 4096}`
- **Primary paired results and 95% CI:** `{"acc_S_minus_F": {"n": 24, "mean_a": 0.541667, "mean_b": 0.625, "diff": -0.083333, "ci_low": -0.208333, "ci_high": 0.0}, "same_wrong_S_minus_F": {"n": 24, "mean_a": 0.166667, "mean_b": 0.291667, "diff": -0.125, "ci_low": -0.291667, "ci_high": 0.041667}, "acc_S_minus_E": {"n": 24, "mean_a": 0.541667, "mean_b": 0.541667, "diff": 0.0, "ci_low": -0.166667, "ci_high": 0.166667}}`
- **Secondary diagnostics, negative results and missing data:** `{"by_arm_task_count": {"A2-S": 24, "A2-F": 24, "A2-I": 24, "A2-E": 24, "A2-R": 24}}`
- **Costs (all calls, retries, tokens, tools, time, dollars, unknown):** `{"llm_calls": 525, "retries": 27, "tool_calls": 42, "total_tokens": 682056, "total_usd": 0.23655, "any_usage_unknown": true}`
- **Leakage / isolation / reproducibility audit:** Isolated evaluator & zero hidden CoT verified.
- **Representative successes (from raw traces):**
  - `omni_test_01989` (arm=`A2-S`, rep=0, term=`completed`, reason=`majority_size=2`, req_ids=['as-e52rb4f4hw', '20261207012519c0bf42c87d2b485c'])
  - `omni_test_01989` (arm=`A2-F`, rep=0, term=`completed`, reason=`majority_size=3`, req_ids=['as-8yffkfffhk', '20261207012541a3dd7725674c4b37'])
  - `omni_test_01075` (arm=`A2-I`, rep=0, term=`completed`, reason=`majority_size=2`, req_ids=['20261207012757316126789fa14fb3', '20261207012811316adf414b76425d'])
- **Representative failures (from raw traces):**
  - `omni_test_01989` (arm=`A2-I`, rep=0, term=`completed`, reason=`majority_size=1`, req_ids=['2026120701250782f63fda4ecb40a4', '2026120701251427700b9fedaf444c'])
  - `omni_test_01989` (arm=`A2-E`, rep=0, term=`completed`, reason=`majority_size=1`, req_ids=['20261207012507d060e0367bd14156', '202612070125239f9899dc52154c27'])
  - `omni_test_01989` (arm=`A2-R`, rep=0, term=`completed`, reason=`majority_size=2`, req_ids=['20261207012507af6359bca7a94f96', '202612070125376a1b2b88fcb84267'])
- **Main alternative explanations and unresolved limitations:** Math text tasks without interactive state unless python_calc enabled in MSA2/A3.
- **Gate threshold / achieved value / status:** Threshold: `S-F acc >= +5pp OR same_wrong <= -5pp (acc >= -3pp) and S > E` | Achieved: `S-F acc=-8.33pp, sw=-12.50pp, S-E acc=+0.00pp` | **FAIL**
- **Next action permitted by protocol:** Stop Direction A.
- **Reproduce command:** `uv run python scripts/run_vnext_ms.py analyze --run-id MSA2_pilot24 --offline`

## Plots
- `D:\project\RiCL-vnext-ms\artifacts\vnext\MSA2_pilot24\plots\MSA2_sharing_overview.png`

## Arm Summary

| Arm | agg_accuracy | all_wrong_rate | coverage | mean_tokens | mean_usd | n_tasks | pass_at_k | same_wrong_3of3_rate | same_wrong_rate | single_agent_acc | wrong_entropy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A2-S | 0.5417 | 0.375 | 1.0 | 5407.7 | 0.0018 | 24 | 0.625 | 0.125 | 0.1667 | 0.5139 | 0.2327 |
| A2-F | 0.625 | 0.2917 | 1.0 | 5015.1 | 0.00169 | 24 | 0.6667 | 0.125 | 0.2917 | 0.5139 | 0.1148 |
| A2-I | 0.5417 | 0.2917 | 1.0 | 4465.2 | 0.00164 | 24 | 0.7083 | 0.0417 | 0.1667 | 0.4722 | 0.3092 |
| A2-E | 0.5417 | 0.375 | 1.0 | 4940.4 | 0.00183 | 24 | 0.625 | 0.0417 | 0.125 | 0.5139 | 0.3197 |
| A2-R | 0.6087 | 0.2917 | 0.9583 | 5802.8 | 0.00198 | 24 | 0.6667 | 0.0417 | 0.1667 | 0.5 | 0.2953 |


---