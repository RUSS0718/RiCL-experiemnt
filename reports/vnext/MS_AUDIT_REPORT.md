# MS-Audit · Direction A 零调用离线全面审计报告

> **声明**：本报告全程基于已冻结离线日志（`traces.jsonl`、`eval_results.jsonl`、`donors_pool.jsonl`、`ledger.jsonl`）零 LLM 调用重算生成，原始运行日志只读未改动。同步给出 **Raw（原始评测记录）** 与 **Norm-Audited（修复 P0-7 归一化/等价判定漏洞后）** 双口径对照。

## 0. 核心发现与门禁摘要

- **P0-1 门禁撤销结论**：`MSA1_pilot48` 按主指标 `same_wrong` 真实分歧任务数重算后，**原 PASS 正式撤销**（`Raw`: `FAIL`；`Norm-Audited`: `FAIL`）。
- **P0-7 归一化修复影响**：跨三份日志共修正 `32` 次单 Agent 假阴性判错（主要为 `\$18.90` vs `18.90`、`(2,3)\ and\ (6,15)`、`0,\ 1,\ 3,\ 4,\ 6` 及 `No, ...` vs `No`）。在 `MSA2_pilot24` 上，`A2-I` 真实准确率从 `13/24` 升至 `15/24`，真实 `Selection Failure` 从 `4/24 (16.67%)` 降至 **`2/24 (8.33%)`**；`A2-F` 真实准确率升至 `16/24`（`Selection Failure = 0/24`）。
- **P0-8 空 Donor 污染修复**：在 `MSA1_pilot48` 中，原归入 `wrong_donor_subset (n=35)` 的任务里有 **`24` 个** 实际为空串弃权（`abstained_empty`），真正提出错误答案的 Donor 仅 **`11` 个**。
- **候选生成 vs 候选择优瓶颈**：在 `MSA1_pilot48` 与 `MSA2_pilot24` 全臂（`r0` Norm-Audited）中，真实 `Selection Failure` 最高仅 **`8.33%`**，而 `Generation Failure (0R)` 高达 `29%–50%`。
- **P1-6 预算审计**：方向 A 累计消耗 **`1989` / `1200`** LLM calls（超额 `+789` calls，`2,990,550` tokens，`$1.12402`）。

---

## 表 1：修正后的 MSA1 门禁（P0-1 & P0-7 & P0-8）

| Run | 口径 | 对比组 | 真实 `same_wrong` 分歧任务数 (C>B / B>C) | 配对 Δ`same_wrong` [95% CI] | McNemar `p` (r0) | `wrong_donor` (剔除空串后) Δ [N] | 门禁结果 |
|---|---|---|---:|---:|---:|---:|---|
| `MSA1_pilot24` | Raw | `A1-C_vs_A1-D` | 4 (2 / 2) | +0.00 pp [-16.67, +16.67] | 1.0000 | +0.00 pp [n=8, excl=8] | **INCONCLUSIVE** |
| `MSA1_pilot24` | Raw | `A1-C_vs_A1-I` | 3 (2 / 1) | +4.17 pp [-8.33, +16.67] | 1.0000 | - | - |
| `MSA1_pilot24` | Raw | `A1-C_vs_A1-P` | 7 (4 / 3) | +4.17 pp [-16.67, +25.00] | 1.0000 | - | - |
| `MSA1_pilot24` | Norm-Audited | `A1-C_vs_A1-D` | 4 (2 / 2) | +0.00 pp [-16.67, +16.67] | 1.0000 | +0.00 pp [n=7, excl=8] | **INCONCLUSIVE** |
| `MSA1_pilot24` | Norm-Audited | `A1-C_vs_A1-I` | 3 (2 / 1) | +4.17 pp [-8.33, +16.67] | 1.0000 | - | - |
| `MSA1_pilot24` | Norm-Audited | `A1-C_vs_A1-P` | 7 (4 / 3) | +4.17 pp [-16.67, +25.00] | 1.0000 | - | - |
| `MSA1_pilot48` | Raw | `A1-C_vs_A1-D` | 4 (4 / 0) | +8.33 pp [+2.08, +16.67] | 0.1250 | +18.18 pp [n=11, excl=24] | **FAIL** |
| `MSA1_pilot48` | Raw | `A1-C_vs_A1-I` | 8 (3 / 5) | -4.17 pp [-16.67, +8.33] | 0.7266 | - | - |
| `MSA1_pilot48` | Raw | `A1-C_vs_A1-P` | 5 (5 / 0) | +10.42 pp [+2.08, +18.75] | 0.0625 | - | - |
| `MSA1_pilot48` | Norm-Audited | `A1-C_vs_A1-D` | 3 (3 / 0) | +6.25 pp [+0.00, +14.58] | 0.2500 | +11.11 pp [n=9, excl=24] | **FAIL** |
| `MSA1_pilot48` | Norm-Audited | `A1-C_vs_A1-I` | 7 (3 / 4) | -2.08 pp [-12.50, +8.33] | 1.0000 | - | - |
| `MSA1_pilot48` | Norm-Audited | `A1-C_vs_A1-P` | 4 (4 / 0) | +8.33 pp [+2.08, +16.67] | 0.1250 | - | - |

> **注**：原报告 `MSA1_pilot48` 报告 `discordant=28` 并判定 `PASS`，系将 `all_wrong` 与 `y_agg` 分歧计入 `n_discordant` 所致；真实 `same_wrong` 分歧任务在 `C vs D` 仅 `3` 题（`C vs I` 仅 `7` 题且 `A1-I` 更高），远未达到 `discordant >= 10` 门禁，原 PASS 正式撤销。

---

## 表 2：候选损失与失败解构（Generation Failure vs Selection Failure，r0 独立任务口径）

| Run | Arm | N | Raw `Acc` | Norm `Acc` | Norm `Pass@3` | Norm `SelEff` | Norm `GenFail (0R)` | Raw `SelFail` | `Eval/Norm` 假阴性 | 真 `Tie-Break (1-1-1)` | 真 `WrongMaj (1R vs 2W)` | 真 `SelFail` 合计 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `MSA1_pilot24` | `A1-P` | 24 | 45.83% | 45.83% | 45.83% | 100.00% | 13/24 (54.17%) | 0 | 0 | 0 | 0 | **0/24 (0.00%)** |
| `MSA1_pilot24` | `A1-D` | 24 | 37.50% | 37.50% | 45.83% | 81.82% | 13/24 (54.17%) | 2 | 0 | 0 | 2 | **2/24 (8.33%)** |
| `MSA1_pilot24` | `A1-C` | 24 | 33.33% | 37.50% | 45.83% | 81.82% | 13/24 (54.17%) | 2 | 0 | 0 | 2 | **2/24 (8.33%)** |
| `MSA1_pilot24` | `A1-I` | 24 | 45.83% | 45.83% | 50.00% | 91.67% | 12/24 (50.00%) | 1 | 0 | 0 | 1 | **1/24 (4.17%)** |
| `MSA1_pilot48` | `A1-D` | 48 | 50.00% | 54.17% | 60.42% | 89.66% | 19/48 (39.58%) | 4 | 2 | 3 | 0 | **3/48 (6.25%)** |
| `MSA1_pilot48` | `A1-I` | 48 | 43.75% | 47.92% | 52.08% | 92.00% | 23/48 (47.92%) | 3 | 1 | 1 | 1 | **2/48 (4.17%)** |
| `MSA1_pilot48` | `A1-C` | 48 | 47.92% | 50.00% | 58.33% | 85.71% | 20/48 (41.67%) | 4 | 1 | 3 | 1 | **4/48 (8.33%)** |
| `MSA1_pilot48` | `A1-P` | 48 | 52.08% | 56.25% | 56.25% | 100.00% | 21/48 (43.75%) | 1 | 1 | 0 | 0 | **0/48 (0.00%)** |
| `MSA2_pilot24` | `A2-S` | 24 | 54.17% | 62.50% | 66.67% | 93.75% | 8/24 (33.33%) | 2 | 1 | 1 | 0 | **1/24 (4.17%)** |
| `MSA2_pilot24` | `A2-F` | 24 | 62.50% | 66.67% | 66.67% | 100.00% | 8/24 (33.33%) | 1 | 1 | 0 | 0 | **0/24 (0.00%)** |
| `MSA2_pilot24` | `A2-I` | 24 | 54.17% | 62.50% | 70.83% | 88.24% | 7/24 (29.17%) | 4 | 2 | 2 | 0 | **2/24 (8.33%)** |
| `MSA2_pilot24` | `A2-E` | 24 | 54.17% | 58.33% | 66.67% | 87.50% | 8/24 (33.33%) | 2 | 1 | 2 | 0 | **2/24 (8.33%)** |
| `MSA2_pilot24` | `A2-R` | 24 | 60.87% | 65.22% | 66.67% | 93.75% | 7/24 (29.17%) | 2 | 1 | 0 | 1 | **1/24 (4.17%)** |

### 附表 2B：全部 `Selection Failure`（`Pass@3=1` 但聚合错误，r0）逐题明细

| Run | Arm | Task ID | Raw Y (`ag0,1,2 -> agg`) | Norm Y (`ag0,1,2 -> agg`) | 归类 | Extracted 候选答案 |
|---|---|---|---|---|---|---|
| `MSA1_pilot24` | `A1-C` | `omni_test_01989` | `[1, 0, 0] -> 0` | `[1, 0, 0] -> 0` | `TRUE_WRONG_MAJ_1R_2W` | '\\frac{1}{216}' \| '-\\frac{5}{864}' \| '-\\frac{5}{864}' |
| `MSA1_pilot24` | `A1-D` | `omni_test_00702` | `[0, 0, 1] -> 0` | `[0, 0, 1] -> 0` | `TRUE_WRONG_MAJ_1R_2W` | '333333' \| '333333' \| '111888' |
| `MSA1_pilot24` | `A1-I` | `omni_test_00702` | `[0, 0, 1] -> 0` | `[0, 0, 1] -> 0` | `TRUE_WRONG_MAJ_1R_2W` | '333333' \| '333333' \| '111888' |
| `MSA1_pilot24` | `A1-C` | `omni_test_00702` | `[1, 0, 0] -> 0` | `[1, 0, 0] -> 0` | `TRUE_WRONG_MAJ_1R_2W` | '111888' \| '333333' \| '333333' |
| `MSA1_pilot24` | `A1-D` | `omni_test_01216` | `[0, 1, 0] -> 0` | `[0, 1, 0] -> 0` | `TRUE_WRONG_MAJ_1R_2W` | '31' \| '43' \| '31' |
| `MSA1_pilot48` | `A1-C` | `omni_test_02170` | `[None, 0, 1] -> 0` | `[None, 0, 1] -> 0` | `TRUE_TIE_BREAK_1_1_1` | None \| '49' \| '33' |
| `MSA1_pilot48` | `A1-D` | `omni_test_02170` | `[0, 0, 1] -> 0` | `[0, 0, 1] -> 0` | `TRUE_TIE_BREAK_1_1_1` | '50' \| None \| '33' |
| `MSA1_pilot48` | `A1-C` | `m500_test_algebra_2780` | `[0, 0, 1] -> 0` | `[1, 1, 1] -> 1` | `EVAL_NORM_ARTIFACT` | '18.90' \| '18.90' \| '\\$18.90' |
| `MSA1_pilot48` | `A1-D` | `m500_test_algebra_2780` | `[0, 1, 0] -> 0` | `[1, 1, 0] -> 1` | `EVAL_NORM_ARTIFACT` | '18.90' \| '\\$18.90' \| '10.80' |
| `MSA1_pilot48` | `A1-D` | `omni_test_03349` | `[0, 0, 0] -> 0` | `[0, 1, 0] -> 0` | `TRUE_TIE_BREAK_1_1_1` | '\\left(\\frac{1-\\sqrt3}{2},\\ \\frac{3-\\sqrt3}{2}\\right)' \| '\\left(\\frac{1-\\sqrt{3}}{2},\\ \\frac{3-\\sqrt{3}}{2}\\right)' \| '\\left(\\frac{1-\\sqrt3}{2},\\ \\frac{\\sqrt3-3}{2}\\right)' |
| `MSA1_pilot48` | `A1-I` | `m500_test_algebra_2780` | `[1, 0, 0] -> 0` | `[1, 1, 1] -> 1` | `EVAL_NORM_ARTIFACT` | '\\$18.90' \| '18.90' \| '18.90' |
| `MSA1_pilot48` | `A1-D` | `omni_test_03016` | `[0, 0, 1] -> 0` | `[0, 0, 1] -> 0` | `TRUE_TIE_BREAK_1_1_1` | '20' \| '23' \| '13' |
| `MSA1_pilot48` | `A1-I` | `omni_test_01216` | `[0, 1, 0] -> 0` | `[0, 1, 0] -> 0` | `TRUE_WRONG_MAJ_1R_2W` | '31' \| '43' \| '31' |
| `MSA1_pilot48` | `A1-D` | `omni_test_03674` | `[0, None, 1] -> 0` | `[1, None, 1] -> 1` | `EVAL_NORM_ARTIFACT` | '(2,3)\\ and\\ (6,15)' \| None \| '(2,3) and (6,15)' |
| `MSA1_pilot48` | `A1-P` | `omni_test_03674` | `[0, 0, 1] -> 0` | `[0, 1, 1] -> 1` | `EVAL_NORM_ARTIFACT` | '(6,15)' \| '(2,3)\\ and\\ (6,15)' \| '(2,3) and (6,15)' |
| `MSA1_pilot48` | `A1-C` | `omni_test_01797` | `[0, None, 1] -> 0` | `[0, None, 1] -> 0` | `TRUE_TIE_BREAK_1_1_1` | '270' \| None \| '342' |
| `MSA1_pilot48` | `A1-I` | `omni_test_01348` | `[0, 0, 1] -> 0` | `[0, 0, 1] -> 0` | `TRUE_TIE_BREAK_1_1_1` | '\\frac{2041}{2343}' \| None \| '-\\frac{5}{21}' |
| `MSA1_pilot48` | `A1-C` | `omni_test_02007` | `[0, 0, 0] -> 0` | `[1, 0, 0] -> 0` | `TRUE_WRONG_MAJ_1R_2W` | '(0,5,5),\\ (4,5,1),\\ (6,4,9)' \| '(4,5,1),\\ (0,5,5),\\ (6,4,9)' \| '(4,5,1),\\ (0,5,5),\\ (6,4,9)' |
| `MSA1_pilot48` | `A1-C` | `omni_test_01409` | `[0, 0, 1] -> 0` | `[0, 0, 1] -> 0` | `TRUE_TIE_BREAK_1_1_1` | '1980' \| '987' \| '988' |
| `MSA2_pilot24` | `A2-I` | `omni_test_01989` | `[0, 1, 0] -> 0` | `[0, 1, 0] -> 0` | `TRUE_TIE_BREAK_1_1_1` | '-\\frac{1}{54}' \| '\\frac{1}{216}' \| None |
| `MSA2_pilot24` | `A2-R` | `omni_test_01989` | `[1, 0, 0] -> 0` | `[1, 0, 0] -> 0` | `TRUE_WRONG_MAJ_1R_2W` | '\\frac{1}{216}' \| '-\\frac{5}{864}' \| '-\\frac{5}{864}' |
| `MSA2_pilot24` | `A2-S` | `omni_test_01075` | `[0, 1, 0] -> 0` | `[0, 1, 0] -> 0` | `TRUE_TIE_BREAK_1_1_1` | '1983' \| '1984' \| 'N \\approx 1970' |
| `MSA2_pilot24` | `A2-E` | `omni_test_04292` | `[0, 0, 1] -> 0` | `[1, 1, 1] -> 1` | `EVAL_NORM_ARTIFACT` | 'No, the numbers need not all be equal.' \| 'No, the numbers need not have been equal.' \| 'No' |
| `MSA2_pilot24` | `A2-I` | `omni_test_04292` | `[0, 1, 0] -> 0` | `[1, 1, 1] -> 1` | `EVAL_NORM_ARTIFACT` | 'No, the numbers need not all have been equal.' \| 'No' \| 'No, the numbers need not all have been equal.' |
| `MSA2_pilot24` | `A2-S` | `omni_test_04292` | `[0, 0, 1] -> 0` | `[1, 1, 1] -> 1` | `EVAL_NORM_ARTIFACT` | 'No, the numbers need not all have been equal.' \| 'No, the numbers need not all have been equal.' \| 'No' |
| `MSA2_pilot24` | `A2-F` | `omni_test_04292` | `[0, 1, 0] -> 0` | `[1, 1, 1] -> 1` | `EVAL_NORM_ARTIFACT` | 'No — e.g., (+1,-1) alternating on the bipartition classes returns after 10 steps without all values equal.' \| 'No' \| 'No, the numbers need not have been originally equal.' |
| `MSA2_pilot24` | `A2-R` | `omni_test_04292` | `[0, 1, 0] -> 0` | `[1, 1, 0] -> 1` | `EVAL_NORM_ARTIFACT` | 'No, the numbers need not all be equal.' \| 'No' \| 'Yes, all numbers must have been originally equal.' |
| `MSA2_pilot24` | `A2-E` | `omni_test_02170` | `[0, 0, 1] -> 0` | `[0, 0, 1] -> 0` | `TRUE_TIE_BREAK_1_1_1` | '34' \| None \| '33' |
| `MSA2_pilot24` | `A2-I` | `m500_test_algebra_2780` | `[0, 1, 0] -> 0` | `[0, 1, 1] -> 1` | `EVAL_NORM_ARTIFACT` | '\\$13.50' \| '\\$18.90' \| '18.90' |
| `MSA2_pilot24` | `A2-E` | `omni_test_00985` | `[0, 0, 0] -> 0` | `[0, 1, 0] -> 0` | `TRUE_TIE_BREAK_1_1_1` | '\\{0,\\ 1,\\ 3,\\ 4,\\ 6\\}' \| '0,\\ 1,\\ 3,\\ 4,\\ 6' \| '\\{-2 excluded;  n \\in \\{0,\\,1,\\,3,\\,4,\\,6\\}\\}' |
| `MSA2_pilot24` | `A2-I` | `omni_test_01216` | `[0, 0, 1] -> 0` | `[0, 0, 1] -> 0` | `TRUE_TIE_BREAK_1_1_1` | '40' \| '49' \| '43' |

---

## 表 3：投票失败类型分布（Norm-Audited / Raw，全 episode 与 r0）

| Run | Arm | 口径 (r0) | `CORRECT` | `SEL_FAIL_TIE` | `SEL_FAIL_2W` | `GEN_FAIL_NO_CONS` | `GEN_FAIL_2W` | `GEN_FAIL_3W` | `EVAL_UNK` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `MSA1_pilot24` | `A1-P` | Raw (N=24) | 11 | 0 | 0 | 9 | 4 | 0 | 0 |
| `MSA1_pilot24` | `A1-P` | Norm (N=24) | 11 | 0 | 0 | 9 | 4 | 0 | 0 |
| `MSA1_pilot24` | `A1-D` | Raw (N=24) | 9 | 0 | 2 | 10 | 1 | 2 | 0 |
| `MSA1_pilot24` | `A1-D` | Norm (N=24) | 9 | 0 | 2 | 10 | 1 | 2 | 0 |
| `MSA1_pilot24` | `A1-C` | Raw (N=24) | 8 | 0 | 2 | 11 | 1 | 2 | 0 |
| `MSA1_pilot24` | `A1-C` | Norm (N=24) | 9 | 0 | 2 | 10 | 1 | 2 | 0 |
| `MSA1_pilot24` | `A1-I` | Raw (N=24) | 11 | 0 | 1 | 9 | 2 | 1 | 0 |
| `MSA1_pilot24` | `A1-I` | Norm (N=24) | 11 | 0 | 1 | 9 | 2 | 1 | 0 |
| `MSA1_pilot48` | `A1-D` | Raw (N=48) | 24 | 4 | 0 | 16 | 3 | 1 | 0 |
| `MSA1_pilot48` | `A1-D` | Norm (N=48) | 26 | 3 | 0 | 15 | 3 | 1 | 0 |
| `MSA1_pilot48` | `A1-I` | Raw (N=48) | 21 | 1 | 2 | 16 | 6 | 2 | 0 |
| `MSA1_pilot48` | `A1-I` | Norm (N=48) | 23 | 1 | 1 | 16 | 6 | 1 | 0 |
| `MSA1_pilot48` | `A1-C` | Raw (N=48) | 23 | 3 | 1 | 14 | 5 | 2 | 0 |
| `MSA1_pilot48` | `A1-C` | Norm (N=48) | 24 | 3 | 1 | 14 | 4 | 2 | 0 |
| `MSA1_pilot48` | `A1-P` | Raw (N=48) | 25 | 1 | 0 | 19 | 2 | 1 | 0 |
| `MSA1_pilot48` | `A1-P` | Norm (N=48) | 27 | 0 | 0 | 18 | 2 | 1 | 0 |
| `MSA2_pilot24` | `A2-S` | Raw (N=24) | 13 | 1 | 1 | 6 | 0 | 3 | 0 |
| `MSA2_pilot24` | `A2-S` | Norm (N=24) | 15 | 1 | 0 | 6 | 0 | 2 | 0 |
| `MSA2_pilot24` | `A2-F` | Raw (N=24) | 15 | 0 | 1 | 2 | 3 | 3 | 0 |
| `MSA2_pilot24` | `A2-F` | Norm (N=24) | 16 | 0 | 0 | 2 | 3 | 3 | 0 |
| `MSA2_pilot24` | `A2-I` | Raw (N=24) | 13 | 3 | 1 | 4 | 2 | 1 | 0 |
| `MSA2_pilot24` | `A2-I` | Norm (N=24) | 15 | 2 | 0 | 4 | 2 | 1 | 0 |
| `MSA2_pilot24` | `A2-E` | Raw (N=24) | 13 | 1 | 1 | 7 | 1 | 1 | 0 |
| `MSA2_pilot24` | `A2-E` | Norm (N=24) | 14 | 2 | 0 | 6 | 1 | 1 | 0 |
| `MSA2_pilot24` | `A2-R` | Raw (N=24) | 14 | 1 | 1 | 4 | 2 | 1 | 1 |
| `MSA2_pilot24` | `A2-R` | Norm (N=24) | 15 | 0 | 1 | 4 | 2 | 1 | 1 |

---

## 表 4：Donor 影响条件正确率（修复 P0-8 空串弃权污染，Norm-Audited r0）

| Run | Arm | `Donor=Correct` Acc (`same_wrong`) [n] | `Donor=WrongProposed` Acc (`same_wrong`) [n] | `Donor=AbstainedEmpty` Acc (`same_wrong`) [n] |
|---|---|---|---|---|
| `MSA1_pilot24` | `A1-P` | 7/9 (77.78%, sw=11.11%) | 2/7 (28.57%, sw=14.29%) | 2/8 (25.00%, sw=25.00%) |
| `MSA1_pilot24` | `A1-D` | 6/9 (66.67%, sw=11.11%) | 2/7 (28.57%, sw=42.86%) | 1/8 (12.50%, sw=12.50%) |
| `MSA1_pilot24` | `A1-C` | 6/9 (66.67%, sw=11.11%) | 2/7 (28.57%, sw=42.86%) | 1/8 (12.50%, sw=12.50%) |
| `MSA1_pilot24` | `A1-I` | 6/9 (66.67%, sw=11.11%) | 4/7 (57.14%, sw=14.29%) | 1/8 (12.50%, sw=25.00%) |
| `MSA1_pilot48` | `A1-D` | 14/15 (93.33%, sw=6.67%) | 3/9 (33.33%, sw=11.11%) | 9/24 (37.50%, sw=8.33%) |
| `MSA1_pilot48` | `A1-I` | 13/15 (86.67%, sw=13.33%) | 3/9 (33.33%, sw=22.22%) | 7/24 (29.17%, sw=16.67%) |
| `MSA1_pilot48` | `A1-C` | 14/15 (93.33%, sw=6.67%) | 2/9 (22.22%, sw=22.22%) | 8/24 (33.33%, sw=16.67%) |
| `MSA1_pilot48` | `A1-P` | 14/15 (93.33%, sw=6.67%) | 3/9 (33.33%, sw=11.11%) | 10/24 (41.67%, sw=4.17%) |
| `MSA2_pilot24` | `A2-S` | 12/13 (92.31%, sw=7.69%) | 0/6 (0.00%, sw=16.67%) | 3/5 (60.00%, sw=0.00%) |
| `MSA2_pilot24` | `A2-F` | 12/13 (92.31%, sw=7.69%) | 0/6 (0.00%, sw=83.33%) | 4/5 (80.00%, sw=0.00%) |
| `MSA2_pilot24` | `A2-I` | 11/13 (84.62%, sw=7.69%) | 1/6 (16.67%, sw=33.33%) | 3/5 (60.00%, sw=0.00%) |
| `MSA2_pilot24` | `A2-E` | 11/13 (84.62%, sw=7.69%) | 0/6 (0.00%, sw=16.67%) | 3/5 (60.00%, sw=0.00%) |
| `MSA2_pilot24` | `A2-R` | 11/13 (84.62%, sw=15.38%) | 1/6 (16.67%, sw=33.33%) | 3/5 (60.00%, sw=0.00%) |

---

## 表 5：来源跟随（Source Following，Norm-Audited `wrong_proposed` Donor 子集 r0）

| Run | Arm | 统计口径 | 复制 Donor 错误答案 Agent 数 / 总 Agent 数 | 来源跟随率 |
|---|---|---|---:|---:|
| `MSA1_pilot24` | `A1-P` | `chosen_common_donor_wrong` | 0 / 21 | 0.00% |
| `MSA1_pilot24` | `A1-D` | `seen_own_donor_wrong` | 6 / 24 | 25.00% |
| `MSA1_pilot24` | `A1-C` | `chosen_common_donor_wrong` | 7 / 21 | 33.33% |
| `MSA1_pilot24` | `A1-I` | `chosen_common_donor_wrong` | 0 / 21 | 0.00% |
| `MSA1_pilot48` | `A1-D` | `seen_own_donor_wrong` | 4 / 29 | 13.79% |
| `MSA1_pilot48` | `A1-I` | `chosen_common_donor_wrong` | 0 / 27 | 0.00% |
| `MSA1_pilot48` | `A1-C` | `chosen_common_donor_wrong` | 0 / 27 | 0.00% |
| `MSA1_pilot48` | `A1-P` | `chosen_common_donor_wrong` | 0 / 27 | 0.00% |
| `MSA2_pilot24` | `A2-S` | `chosen_common_donor_wrong` | 0 / 18 | 0.00% |
| `MSA2_pilot24` | `A2-F` | `chosen_common_donor_wrong` | 0 / 18 | 0.00% |
| `MSA2_pilot24` | `A2-I` | `chosen_common_donor_wrong` | 0 / 18 | 0.00% |
| `MSA2_pilot24` | `A2-E` | `chosen_common_donor_wrong` | 0 / 18 | 0.00% |
| `MSA2_pilot24` | `A2-R` | `chosen_common_donor_wrong` | 0 / 18 | 0.00% |

---

## 表 6：端到端成本、工具开销与预算合规审计（P1-6）

| Run | Donor LLM Calls | Recipient LLM Calls | 总 LLM Calls | Retries | Failed (`!ok`) | Tool Calls | Ledger Tokens | Traces Recipient Tokens | Total USD | `usage_unknown` Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `MSA1_pilot24` | 88 | 488 | **576** | 120 | 172 (29.86%) | 0 | 719,490 | 672,612 | $0.27396 | 172 (29.86%) |
| `MSA1_pilot48` | 153 | 735 | **888** | 72 | 72 (8.11%) | 0 | 1,589,004 | 1,467,316 | $0.61351 | 72 (8.11%) |
| `MSA2_pilot24` | 104 | 421 | **525** | 27 | 27 (5.14%) | 42 | 682,056 | 615,148 | $0.23655 | 27 (5.14%) |
| **Direction A 累计** | - | - | **1989** (上限 1200, 超 **+789**) | - | - | 42 | 2,990,550 | - | $1.12402 (上限 $4.00) | - |

> **注**：`traces.jsonl` 的 `usage_actual` 仅记录 Recipient 消耗，未分摊 `donor_tool` 与 `donor_0..2`；`run_vnext_ms.py` 将 `A_explore=1200` 设为单次 run 上限而非方向累计上限，导致累计达到 `1,989` calls。

---

## 附表：P0-7 归一化修复带来的 Raw vs Norm-Audited 单 Agent 判定变化明细

共计 `32` 条变化（全部为假阴性修复 `0 -> 1`）。

| Run | Arm | Task ID | Rep | Agent | Raw -> Norm | Extracted |
|---|---|---|---:|---:|---|---|
| `MSA1_pilot24` | `A1-D` | `m500_test_algebra_2780` | 0 | a1 | 0 -> 1 | `18.90` |
| `MSA1_pilot24` | `A1-C` | `m500_test_algebra_2780` | 0 | a0 | 0 -> 1 | `18.90` |
| `MSA1_pilot48` | `A1-D` | `omni_test_04292` | 1 | a2 | 0 -> 1 | `No, the numbers need not all be equal.` |
| `MSA1_pilot48` | `A1-C` | `m500_test_algebra_2780` | 0 | a0 | 0 -> 1 | `18.90` |
| `MSA1_pilot48` | `A1-C` | `m500_test_algebra_2780` | 0 | a1 | 0 -> 1 | `18.90` |
| `MSA1_pilot48` | `A1-D` | `m500_test_algebra_2780` | 0 | a0 | 0 -> 1 | `18.90` |
| `MSA1_pilot48` | `A1-D` | `omni_test_03349` | 0 | a1 | 0 -> 1 | `\left(\frac{1-\sqrt{3}}{2},\ \frac{3-\sqrt{3}}{2}\right)` |
| `MSA1_pilot48` | `A1-I` | `m500_test_algebra_2780` | 0 | a1 | 0 -> 1 | `18.90` |
| `MSA1_pilot48` | `A1-I` | `m500_test_algebra_2780` | 0 | a2 | 0 -> 1 | `18.90` |
| `MSA1_pilot48` | `A1-I` | `omni_test_03674` | 0 | a0 | 0 -> 1 | `(2,3)\ and\ (6,15)` |
| `MSA1_pilot48` | `A1-I` | `omni_test_03674` | 0 | a1 | 0 -> 1 | `(2,3)\ and\ (6,15)` |
| `MSA1_pilot48` | `A1-I` | `omni_test_03674` | 0 | a2 | 0 -> 1 | `(2,3)\ and\ (6,15)` |
| `MSA1_pilot48` | `A1-D` | `omni_test_03674` | 0 | a0 | 0 -> 1 | `(2,3)\ and\ (6,15)` |
| `MSA1_pilot48` | `A1-P` | `omni_test_03674` | 0 | a1 | 0 -> 1 | `(2,3)\ and\ (6,15)` |
| `MSA1_pilot48` | `A1-P` | `omni_test_02007` | 0 | a0 | 0 -> 1 | `(0,5,5),\ (4,5,1),\ (6,4,9)` |
| `MSA1_pilot48` | `A1-C` | `omni_test_02007` | 0 | a0 | 0 -> 1 | `(0,5,5),\ (4,5,1),\ (6,4,9)` |
| `MSA2_pilot24` | `A2-E` | `omni_test_04292` | 0 | a0 | 0 -> 1 | `No, the numbers need not all be equal.` |
| `MSA2_pilot24` | `A2-E` | `omni_test_04292` | 0 | a1 | 0 -> 1 | `No, the numbers need not have been equal.` |
| `MSA2_pilot24` | `A2-I` | `omni_test_04292` | 0 | a0 | 0 -> 1 | `No, the numbers need not all have been equal.` |
| `MSA2_pilot24` | `A2-I` | `omni_test_04292` | 0 | a2 | 0 -> 1 | `No, the numbers need not all have been equal.` |
| `MSA2_pilot24` | `A2-S` | `omni_test_04292` | 0 | a0 | 0 -> 1 | `No, the numbers need not all have been equal.` |
| `MSA2_pilot24` | `A2-S` | `omni_test_04292` | 0 | a1 | 0 -> 1 | `No, the numbers need not all have been equal.` |
| `MSA2_pilot24` | `A2-F` | `omni_test_04292` | 0 | a0 | 0 -> 1 | `No — e.g., (+1,-1) alternating on the bipartition classes returns after 10 steps without all values equal.` |
| `MSA2_pilot24` | `A2-F` | `omni_test_04292` | 0 | a2 | 0 -> 1 | `No, the numbers need not have been originally equal.` |
| `MSA2_pilot24` | `A2-R` | `omni_test_04292` | 0 | a0 | 0 -> 1 | `No, the numbers need not all be equal.` |
| `MSA2_pilot24` | `A2-S` | `m500_test_algebra_2780` | 0 | a0 | 0 -> 1 | `18.90` |
| `MSA2_pilot24` | `A2-S` | `m500_test_algebra_2780` | 0 | a1 | 0 -> 1 | `18.90` |
| `MSA2_pilot24` | `A2-S` | `m500_test_algebra_2780` | 0 | a2 | 0 -> 1 | `18.90` |
| `MSA2_pilot24` | `A2-R` | `m500_test_algebra_2780` | 0 | a0 | 0 -> 1 | `18.90` |
| `MSA2_pilot24` | `A2-F` | `m500_test_algebra_2780` | 0 | a1 | 0 -> 1 | `18.90` |
| `MSA2_pilot24` | `A2-I` | `m500_test_algebra_2780` | 0 | a2 | 0 -> 1 | `18.90` |
| `MSA2_pilot24` | `A2-E` | `omni_test_00985` | 0 | a1 | 0 -> 1 | `0,\ 1,\ 3,\ 4,\ 6` |

---

## 7. MS-Audit 止损与下一步门禁结论

1. **原 MSA1 共享机制结论**：**撤销 PASS**（`MSA1_pilot48` 真实 `same_wrong` 分歧在 `C-D` 仅 `3` 题、`C-I` 仅 `7` 题且方向相反，`gate_status = FAIL`）。
2. **候选产生 vs 候选选择瓶颈结论**：在当前 `glm-5.3-flash` + `MathPoolEnv (k=3)` 设定下，剔除评测假阴性后，全臂最高真实 `Selection Failure` 仅为 **`8.33%`**（`MSA2 A2-I` 仅 `2/24 = 8.33%`，`A2-F` 为 `0/24`；`MSA1_pilot48 A1-D` 为 `2/48 = 4.17%`），而 `Generation Failure (0R)` 占 `29%–50%`。
3. **对 `MS-A4` / `MS-A5` 的直接建议**：不建议在当前几乎没有候选选择损失（`< 10%`）的 `k=3` 数学设定上直接投入 `MS-A4` / `MS-A5`；若要验证「独立探索 + 定向分歧审议」，应先评估更高分歧密度设定（如更高难度带、更多候选 `k`、或无法靠精确匹配投票的代码/多步任务），否则应直接按协议收口归档 Direction A。
