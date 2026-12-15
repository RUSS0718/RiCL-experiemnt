# WP19 独立预注册草案与 G3 开发功效门禁报告（离线阶段 · 0 API / 0 GPU）

- **Git HEAD**：`7a25119fe3c724144dc56aee1a9f614153f946f5` · **UTC**：`2026-12-15T10:06:47.646204+00:00`
- **G3 开发功效门禁裁决**：**`STOP_AT_OFFLINE_STAGE`**
- **唯一锁定主检验对（Issue #87 §4 同信息公平裁决）**：`S_Odd8_Q_lin_OOF vs K2_Exact8_Odd_Joint_lin_OOF`
- **裁决依据摘要**：依 Issue #87 §4 唯一锁定等息主检验对 `S_Odd8_Q_lin_OOF_vs_K2_Exact8_Odd_Joint_lin_OOF` 在 `S0 M=320` 下：联合可行率=100.0%、无条件主检验功效=0.0%（Tango>-2pp=85.4%，费用比上界<0.90=0.1%，均值 ρ=0.95072）；并行诊断对照：`S_Odd8 vs K2_then_Exact8_Odd` 主功效=0.0%（ρ=0.94077），`S_Odd8_Q_lin_OOF vs K2_then_Exact8_Odd` 主功效=11.6%（ρ=0.88914），`S_Odd8_Joint_lin_OOF vs K2_Exact8_Odd_Joint_lin_OOF` 主功效=0.4%（ρ=0.93064），参照 `S_Odd8 vs K6_Odd` 主功效=90.9%（ρ=0.80073）。唯一锁定主检验未达到≥80%硬门槛，严格依 Issue #87 §5–§6 停在离线阶段，不启动 T5/Cal/T9 新采集。
- **执行范围红线**：当前仅完成离线开发门（G3 前置模拟）与 E9 备选池只读盘点，**严禁在未经明确批准前启动 T5 / 独立 Cal / T9 在线采集或 API 计费**；历史 WP18 Pilot-300 预注册筛查结果仍维持 **FAIL**。

## 一、严格依 Issue #87 §4 规则锁定的候选臂与对照排序

- **PACT-Free 零方差锚点 (`A_free_anchor`)**：`S_Odd8`
- **E3 规则数值晋级候选 (`A_rule_selected`)**：`S_Odd8_Q_lin_OOF`（说明：在严格 4 路 `M=320` 上因 1 个划分可行性挽救满足 `pooled_c100 76.21 >= 75.94` 且 `tok 54174 < 56644`，但种子波动 `±1.52 pp`、条件可行 `C100` 及 `LOSO M=320 C100` 均略低于 `S_Odd8`；因此 G3 并列评估 `S_Odd8`、`S_Odd8_Q_lin_OOF` 与最低成本无元数据学习臂 `S_Odd8_Joint_lin_OOF`）。
- **Pool 1（零训练无元数据合格对照）首位 (`B_primary_free`)**：`K2_then_Exact8_Odd`（Pool 1 最高 `C100` 对照：`K2_then_Exact8_Odd`）
- **Pool 2（含同信息无元数据学习对照）首位 (`B_primary_with_learn`)**：`K2_Exact8_Odd_Joint_lin_OOF`（Pool 2 最高 `C100` 对照：`K2_Exact8_Odd_Joint_lin_OOF`）

### Pool 2 合格无元数据对照客观排序表（DevMath-711 `50/50`, `M=320`, `alpha=15%`, `cap=0.65×K8`, `gamma=80`）

| 排名 | 对照臂 | 可行划分 (/20) | 达标划分 `C100≥80` (/20) | 达标均费 (Tok) | 全流 `C100` | 条件均值 `Tok` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | `K2_Exact8_Odd_Joint_lin_OOF` | 20/20 | **8/20** (40%) | 58818 | 79.86 | 58513 |
| 2 | `K2_then_Exact8_Odd` | 20/20 | **8/20** (40%) | 62156 | 79.86 | 62795 |
| 3 | `ReASC_LTT` | 19/20 | **8/20** (40%) | 78754 | 76.04 | 77408 |
| 4 | `K2_then_Exact6_Odd` | 20/20 | **6/20** (30%) | 52059 | 79.00 | 51340 |
| 5 | `NextSample_StreamMarginal_LTT` | 20/20 | **6/20** (30%) | 64075 | 78.85 | 64268 |
| 6 | `F2R3_LTT_per_trace` | 20/20 | **6/20** (30%) | 64308 | 78.95 | 62518 |
| 7 | `K6_Odd` | 20/20 | **6/20** (30%) | 72272 | 79.38 | 70209 |
| 8 | `ESC_LTT` | 19/20 | **4/20** (20%) | 61832 | 73.15 | 59341 |
| 9 | `Random_K_preset` | 20/20 | **2/20** (10%) | 76210 | 77.89 | 74547 |
| 10 | `ReASC_native_k1_LTT` | 17/20 | **1/20** (5%) | 65672 | 63.44 | 65243 |
| 11 | `Random_K_indep_weights` | 13/20 | **1/20** (5%) | 67411 | 48.88 | 48393 |
| 12 | `CT_SelectiveRisk_LTT` | 20/20 | **0/20** (0%) | NA | 77.21 | 58026 |
| 13 | `DualThr_LTT` | 20/20 | **0/20** (0%) | NA | 77.21 | 58026 |
| 14 | `F2R2_LTT_per_trace` | 19/20 | **0/20** (0%) | NA | 70.93 | 44616 |

## 二、G3 开发功效门禁：10,000 次 `600 Cal + 1,100 Eval` 联合重采（`M=320` 主档与 `M=80` 敏感性）

- **门禁硬门槛（Issue #87 §5）**：联合可行率 `p_joint_feasible ≥ 0.90` **且** 计入全部不可行/风险超限轮次后的唯一主检验无条件通过率 `p_wp19_primary_uncond ≥ 0.80`（同时要求双臂评估风险 `≤ 15%`、配对 `ΔC100` 95% Tango 下界 `> −2 pp` 且费用比 `ρ=A/B` 95% Bootstrap 上界 `< 0.90`）。

| 情景 / 对比 (`A vs B`) | 联合可行 `≥90%` | 仅A可行/B不可行 | Tango `>-2pp` | 费用比上界 `<0.90` | **无条件主检验功效 `≥80%`** | 联合可行均值 `ΔC100` / `ρ` | 门禁 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S0_padapt_M320 :: S_Odd8_vs_K2_then_Exact8_Odd` | 100.0% | 0.0% | 97.3% | 0.0% | **0.0%** | -0.14 pp / 0.9408 | **FAIL** |
| `S0_padapt_M320 :: S_Odd8_vs_K6_Odd` | 100.0% | 0.0% | 99.5% | 91.3% | **90.9%** | +0.65 pp / 0.8007 | **PASS** |
| `S0_padapt_M320 :: S_Odd8_vs_F2R3_LTT_per_trace` | 100.0% | 0.0% | 98.6% | 5.0% | **5.0%** | +0.83 pp / 0.9135 | **FAIL** |
| `S0_padapt_M320 :: S_Odd8_vs_NextSample_StreamMarginal_LTT` | 100.0% | 0.1% | 99.7% | 2.3% | **2.3%** | +1.08 pp / 0.9958 | **FAIL** |
| `S0_padapt_M320 :: S_Odd8_Q_lin_OOF_vs_K2_then_Exact8_Odd` | 100.0% | 0.0% | 69.5% | 26.2% | **11.6%** | -0.60 pp / 0.8891 | **FAIL** |
| `S0_padapt_M320 :: S_Odd8_Q_lin_OOF_vs_K2_Exact8_Odd_Joint_lin_OOF` | 100.0% | 0.0% | 85.4% | 0.1% | **0.0%** | -0.31 pp / 0.9507 | **FAIL** |
| `S0_padapt_M320 :: S_Odd8_Q_lin_OOF_vs_K6_Odd` | 100.0% | 0.0% | 85.5% | 97.3% | **83.1%** | +0.15 pp / 0.7565 | **PASS** |
| `S0_padapt_M320 :: S_Odd8_Joint_lin_OOF_vs_K2_then_Exact8_Odd` | 100.0% | 0.0% | 78.5% | 46.6% | **32.9%** | -0.50 pp / 0.8701 | **FAIL** |
| `S0_padapt_M320 :: S_Odd8_Joint_lin_OOF_vs_K2_Exact8_Odd_Joint_lin_OOF` | 100.0% | 0.0% | 94.5% | 0.4% | **0.4%** | -0.20 pp / 0.9306 | **FAIL** |
| `S0_padapt_M320 :: S_Odd8_Joint_lin_OOF_vs_K6_Odd` | 100.0% | 0.0% | 93.7% | 99.5% | **93.2%** | +0.24 pp / 0.7405 | **PASS** |
| `S0_padapt_M80 :: S_Odd8_Q_lin_OOF_vs_K2_Exact8_Odd_Joint_lin_OOF` | 100.0% | 0.0% | 79.7% | 0.1% | **0.0%** | -0.51 pp / 0.9429 | **FAIL** |
| `S0_padapt_M80 :: S_Odd8_vs_K2_then_Exact8_Odd` | 100.0% | 0.0% | 97.7% | 0.0% | **0.0%** | -0.20 pp / 0.9355 | **FAIL** |
| `S0_padapt_M80 :: S_Odd8_vs_K6_Odd` | 100.0% | 0.0% | 99.7% | 95.7% | **95.1%** | +0.53 pp / 0.7912 | **PASS** |
| `S0_padapt_M80 :: S_Odd8_Q_lin_OOF_vs_K2_then_Exact8_Odd` | 100.0% | 0.0% | 56.5% | 35.8% | **13.0%** | -0.94 pp / 0.8790 | **FAIL** |
| `S0_padapt_M80 :: S_Odd8_Joint_lin_OOF_vs_K2_Exact8_Odd_Joint_lin_OOF` | 100.0% | 0.0% | 94.7% | 0.5% | **0.4%** | -0.28 pp / 0.9248 | **FAIL** |
| `S0_padapt_M80 :: S_Odd8_Joint_lin_OOF_vs_K2_then_Exact8_Odd` | 100.0% | 0.0% | 71.1% | 58.0% | **36.6%** | -0.70 pp / 0.8620 | **FAIL** |
| `S1_Tail(σ=0.829) :: S_Odd8_Q_lin_OOF_vs_K2_Exact8_Odd_Joint_lin_OOF` | 100.0% | 0.0% | 85.5% | 0.0% | **0.0%** | -0.31 pp / 0.9660 | **FAIL** |
| `S1_Tail(σ=0.829) :: S_Odd8_vs_K2_then_Exact8_Odd` | 100.0% | 0.0% | 97.2% | 0.7% | **0.7%** | -0.14 pp / 0.9210 | **FAIL** |
| `S1_Tail(σ=0.829) :: S_Odd8_Q_lin_OOF_vs_K2_then_Exact8_Odd` | 100.0% | 0.0% | 69.3% | 1.9% | **1.4%** | -0.59 pp / 0.9183 | **FAIL** |
| `S1_Tail(σ=0.829) :: S_Odd8_Joint_lin_OOF_vs_K2_Exact8_Odd_Joint_lin_OOF` | 100.0% | 0.0% | 94.5% | 0.4% | **0.4%** | -0.22 pp / 0.9327 | **FAIL** |
| `S1_Tail(σ=0.829) :: S_Odd8_Joint_lin_OOF_vs_K2_then_Exact8_Odd` | 100.0% | 0.0% | 78.2% | 44.9% | **31.0%** | -0.52 pp / 0.8666 | **FAIL** |
| `S1_Tail(σ=0.829) :: S_Odd8_vs_K6_Odd` | 100.0% | 0.0% | 99.4% | 92.4% | **91.9%** | +0.65 pp / 0.7639 | **PASS** |
| `S2a_Atten20% :: S_Odd8_Q_lin_OOF_vs_K2_Exact8_Odd_Joint_lin_OOF` | 100.0% | 0.0% | 82.4% | 0.0% | **0.0%** | -0.41 pp / 0.9777 | **FAIL** |
| `S2a_Atten20% :: S_Odd8_vs_K2_then_Exact8_Odd` | 100.0% | 0.0% | 97.2% | 0.0% | **0.0%** | -0.13 pp / 0.9607 | **FAIL** |
| `S2a_Atten20% :: S_Odd8_Q_lin_OOF_vs_K2_then_Exact8_Odd` | 100.0% | 0.0% | 68.2% | 1.6% | **0.4%** | -0.63 pp / 0.9188 | **FAIL** |
| `S2a_Atten20% :: S_Odd8_Joint_lin_OOF_vs_K2_Exact8_Odd_Joint_lin_OOF` | 100.0% | 0.0% | 93.0% | 0.0% | **0.0%** | -0.30 pp / 0.9564 | **FAIL** |
| `S2a_Atten20% :: S_Odd8_Joint_lin_OOF_vs_K2_then_Exact8_Odd` | 100.0% | 0.0% | 74.7% | 8.1% | **4.7%** | -0.61 pp / 0.9042 | **FAIL** |
| `S2a_Atten20% :: S_Odd8_vs_K6_Odd` | 100.0% | 0.0% | 98.0% | 71.9% | **71.2%** | +0.44 pp / 0.8582 | **FAIL** |
| `S2b_Atten35% :: S_Odd8_Q_lin_OOF_vs_K2_Exact8_Odd_Joint_lin_OOF` | 100.0% | 0.0% | 81.3% | 0.0% | **0.0%** | -0.47 pp / 0.9972 | **FAIL** |
| `S2b_Atten35% :: S_Odd8_vs_K2_then_Exact8_Odd` | 100.0% | 0.0% | 95.7% | 0.0% | **0.0%** | -0.24 pp / 0.9755 | **FAIL** |
| `S2b_Atten35% :: S_Odd8_Q_lin_OOF_vs_K2_then_Exact8_Odd` | 100.0% | 0.0% | 68.4% | 0.0% | **0.0%** | -0.64 pp / 0.9413 | **FAIL** |
| `S2b_Atten35% :: S_Odd8_Joint_lin_OOF_vs_K2_Exact8_Odd_Joint_lin_OOF` | 100.0% | 0.0% | 91.4% | 0.0% | **0.0%** | -0.37 pp / 0.9762 | **FAIL** |
| `S2b_Atten35% :: S_Odd8_Joint_lin_OOF_vs_K2_then_Exact8_Odd` | 100.0% | 0.0% | 77.1% | 0.1% | **0.1%** | -0.54 pp / 0.9290 | **FAIL** |
| `S2b_Atten35% :: S_Odd8_vs_K6_Odd` | 100.0% | 0.0% | 98.7% | 17.8% | **17.6%** | +0.45 pp / 0.9004 | **FAIL** |
| `S3_pzs571_M320 :: S_Odd8_vs_K2_then_Exact8_Odd` | 99.4% | 0.2% | 87.8% | 0.1% | **0.1%** | +0.10 pp / 0.9797 | **FAIL** |
| `S3_pzs571_M320 :: S_Odd8_vs_K6_Odd` | 99.5% | 0.1% | 88.7% | 60.2% | **56.8%** | +0.73 pp / 0.8530 | **FAIL** |
| `S3_pzs571_M320 :: S_Odd8_vs_Stable` | 99.0% | 0.5% | 99.0% | 0.0% | **0.0%** | +1.34 pp / 0.9663 | **FAIL** |
| `S3_pzs571_M320 :: S_Odd8_Joint_lin_OOF_vs_K2_then_Exact8_Odd` | 99.7% | 0.2% | 95.4% | 58.4% | **57.0%** | +0.87 pp / 0.8703 | **FAIL** |
| `S4_PilotUSD_Low :: S_Odd8_vs_K2_then_Exact8_Odd` | 92.9% | 7.1% | 92.9% | 0.0% | **0.0%** | +0.17 pp / 0.9234 | **FAIL** |
| `S4_PilotUSD_Low :: S_Odd8_vs_K6_Odd` | 100.0% | 0.0% | 100.0% | 0.0% | **0.0%** | +0.33 pp / 0.9356 | **FAIL** |
| `S4_PilotUSD_Mid :: S_Odd8_vs_K2_then_Exact8_Odd` | 93.1% | 6.9% | 93.1% | 0.0% | **0.0%** | +0.16 pp / 0.9232 | **FAIL** |
| `S4_PilotUSD_Mid :: S_Odd8_vs_K6_Odd` | 100.0% | 0.0% | 100.0% | 0.0% | **0.0%** | +0.33 pp / 0.9353 | **FAIL** |

## 三、E9 独立数学确认池只读库存核验（不启动采集）

- **备选池文件**：`results/pact_wp18/pilot300/dataset/pilot300_reserve_1996.jsonl`（SHA-256: `e27107a5f33b48cc1db28bd3af5092551bcd6e3df6a9c4ab7c66d5496729e4fe`）
- **Pilot-300 参照文件**：`results/pact_wp18/pilot300/dataset/pilot300_problems.jsonl`（SHA-256: `fcaba58b0064d5f2a18baad0243d4056e8892143c04db5dfd2a6c126e5fcd8be`）
- **隔离核验**：备选池共 `1996` 题（唯一 GID `1996`），与 Pilot-300 的 GID 重叠 = **`0`**、题面指纹重叠 = **`0`**。

| 题源 (`source_pool`) | E9 规划目标 (`T5+Cal+T9`) | 现存可用量 | 余量 | 状态 |
| :--- | :---: | :---: | :---: | :---: |
| `omni_short` | 1336 | 1375 | +39 | 充足 |
| `olympiadbench` | 326 | 335 | +9 | 充足 |
| `math500` | 278 | 286 | +8 | 充足 |
| **合计** | **1940** | **1996** | **+56** | **全部充足** |

## 四、实费口径、T5 预筛停止规则与主检验边界（供后续若调整主对照/重启确认时沿用）

- **实际美元计费口径**：主评估单位为全量实付美元，含输入、含推理输出、重试消耗、已发未读请求、PRM GPU 耗时折算与分配器推理；若新日志出现缺账，仅在发生时补做 P90 与协议上限敏感性。
- **固定假设族**：Fixed40 门槛网格、`m=1`、`delta=0.10`、主设计最多 8 臂 × 40 门槛 (`M=320`)，重复臂不回收多重性额度；所有学习器必须在进入独立 `Cal` 前完全冻结。
- **当前离线建议**：严格按照 Issue #87 §5–§6 停止条件执行——在平等执行粒度下，客观选出的最强无元数据对照（如 `K2_then_Exact8_Odd`）与 `S_Odd8` 费用比约为 `0.96–0.98×`（无法稳定满足 `< 0.90` 上界），而对 `K6_Odd` 或弱评分器 `p_zs` 场景下节费与可行域扩张显著；因此当前应停留在离线阶段汇报完整边界与理论发现，未经用户明确决策变更主检验阈值或主对照范围前，**不启动 T5/Cal/T9 新采集**。
