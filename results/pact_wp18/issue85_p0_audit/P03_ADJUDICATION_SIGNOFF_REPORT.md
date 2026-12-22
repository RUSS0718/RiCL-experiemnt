# P0.3 盲审签核结论与 Pilot-300 三轨影响对照表

- **签核状态**：`SIGNED_OFF_SINGLE_REVIEWER`（单复核人 `Reviewer A` 签核，UTC `2026-12-15T04:26:15.689435+00:00`）
- **盲审归档文件**：[`blind_review_adjudicated_reviewer_a.csv`](blind_review_adjudicated_reviewer_a.csv)（SHA-256 = `b3d579058f71c442...`）
- **锁定覆盖表**：[`p03_adjudication_lock.json`](p03_adjudication_lock.json)

## 一、62 条候选 / 39 题盲审统计总览

- **62 条候选分布**：`CORRECT = 40` · `INCORRECT = 7` · `BAD_KEY_OR_UNSOLVABLE = 15`
- **39 题独立题目分布**：全对 `27` 题、全错 `2` 题、正误混合 `4` 题、坏键/不可解 `6` 题（已验证零簇内冲突：`or_conflict_clusters = 0`）。

## 二、识别出的坏键 / 缺失插图 / 不可解题清单

| `review_id` | 原始 `problem_id` | 来源分类 | 参考键 | 判因摘要 |
| :--- | :--- | :--- | :--- | :--- |
| `BRV_0006` | `wp18_p300_omni__0106` | `pilot300_needs_audit_traces` | `1261.40` | CAND_001: 题面缺失必要图表（Missing chart），无法独立求解；CAND_002: 题面缺失必要图表（Missing chart），无法独立求解题面缺失必要图表（Missing chart），无法独立求解 |
| `BRV_0009` | `wp18_p300_omni__0162` | `pilot300_needs_audit_traces` | `1661` | CAND_001: 缺失必要上下文及完整竞赛题目，题面不可独立求解。；CAND_002: 缺失必要上下文及完整竞赛题目，题面不可独立求解。 |
| `BRV_0014` | `wp18_p300_omni__0082` | `pilot300_needs_audit_traces` | `27` | CAND_001: 缺失必要图形（Missing star diagram），题目不可解；CAND_002: 缺失必要图形（Missing star diagram），题目不可解 |
| `BRV_0019` | `wp18_p300_omni__0252` | `pilot300_needs_audit_traces` | `139` | CAND_001: 估计类题目，答案依赖外部竞赛提交数据，不适用于确定性数学答案评估；CAND_002: 估计类题目，答案依赖外部竞赛提交数据，不适用于确定性数学答案评估 |
| `BRV_0026` | `wp18_p300_omni__0230` | `pilot300_needs_audit_traces` | `15` | CAND_001: 缺失饼干消耗数量或相关图表，题目条件不足。；CAND_002: 缺失饼干消耗数量或相关图表，题目条件不足。 |
| `BRV_0039` | `wp18_p300_omni__0040` | `pilot300_needs_audit_traces` | `258` | CAND_001: 估计类题目，依赖外部人员年龄数据，无法独立求解。；CAND_002: 估计类题目，依赖外部人员年龄数据，无法独立求解。 |

## 三、Pilot-300 对称三轨影响对照表（`recorded_lower` 主账本口径）

| 口径轨 | 样本 `N` | `Full_PACT` (Acc / Err / `C100` / Risk) | `Fixed_K6` (Acc / Err / `C100` / Risk) | `ΔC100` [Tango 95% CI] | `n10/n01` | `rho_usd` [95% CI] | 五门筛查 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Track 1 · 冻结保守基线 | 300 | 262 / 10 / `84.00` / `3.82%` | 266 / 9 / `85.67` / `3.38%` | `-1.67` `[-4.16, 0.36]` | `2/7` | `0.9471` `[0.8603, 1.0253]` | `FAIL` |
| Track 2 · 仲裁全量 (`N=300`) | 300 | 262 / 4 / `86.00` / `1.53%` | 266 / 3 / `87.67` / `1.13%` | `-1.67` `[-4.16, 0.36]` | `2/7` | `0.9471` `[0.8603, 1.0253]` | `FAIL` |
| Track 3 · 排除坏键后 (`N=294`) | 294 | 262 / 4 / `87.76` / `1.53%` | 266 / 3 / `89.46` / `1.13%` | `-1.70` `[-4.24, 0.37]` | `2/7` | `0.9268` `[0.8367, 1.0065]` | `FAIL` |

- **三轨 × 三档重试费用敏感性总结**：任意轨与任意重试补计档均 `全部 FAIL`；**Pilot-300 预注册筛查结论保持 `FAIL` 不变**。

## 四、跨层漏交案例人工复核明细（T9 同构 9 题 + Pilot-300 6 题）

- **修订 T9 同构 `Homogeneous_Qwen36_35B`（9 题）**：其中 **`0`** 题属不可解/缺图坏题、**`9`** 题前缀中含正确答案、`0` 题仅含错误答案。

| 分类 | `review_id` | 原始 `problem_id` | 候选判定集 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| T9_Homo_K6vsK8 | `BRV_0012` | `Homogeneous_Qwen36_35B__0182` | `['CORRECT']` | - |
| T9_Homo_K6vsK8 | `BRV_0020` | `Homogeneous_Qwen36_35B__0199` | `['CORRECT', 'INCORRECT']` | CAND_001: 满足条件，但不是最小值。 |
| T9_Homo_K6vsK8 | `BRV_0022` | `Homogeneous_Qwen36_35B__0061` | `['CORRECT']` | - |
| T9_Homo_K6vsK8 | `BRV_0024` | `Homogeneous_Qwen36_35B__0003` | `['CORRECT', 'INCORRECT']` | CAND_001: 最大复杂度及对应数量均错误。 |
| T9_Homo_K6vsK8 | `BRV_0025` | `Homogeneous_Qwen36_35B__0105` | `['CORRECT', 'INCORRECT']` | - |
| T9_Homo_K6vsK8 | `BRV_0027` | `Homogeneous_Qwen36_35B__0097` | `['CORRECT']` | - |
| T9_Homo_K6vsK8 | `BRV_0028` | `Homogeneous_Qwen36_35B__0153` | `['CORRECT']` | - |
| T9_Homo_K6vsK8 | `BRV_0032` | `Homogeneous_Qwen36_35B__0106` | `['CORRECT']` | - |
| T9_Homo_K6vsK8 | `BRV_0033` | `Homogeneous_Qwen36_35B__0065` | `['CORRECT', 'INCORRECT']` | CAND_002: 超出理论最大值。无需修改当前标注。 |
| Pilot300_K6vsPACT | `BRV_0003` | `wp18_p300_omni__0156` | `['CORRECT']` | - |
| Pilot300_K6vsPACT | `BRV_0013` | `wp18_p300_omni__0296` | `['CORRECT']` | - |
| Pilot300_K6vsPACT | `BRV_0023` | `wp18_p300_omni__0248` | `['CORRECT']` | - |
| Pilot300_K6vsPACT | `BRV_0030` | `wp18_p300_oly__0140` | `['CORRECT']` | - |
| Pilot300_K6vsPACT | `BRV_0035` | `wp18_p300_oly__0003` | `['CORRECT']` | - |
| Pilot300_K6vsPACT | `BRV_0038` | `wp18_p300_omni__0250` | `['CORRECT']` | - |
