# RiCL-woDAG v2 Phase 3 深度机制诊断报告（#59, frozen200, Zero API Cost）

- 评估样本：`frozen200` (`N=200`，`DeepSeek-v4.1-flash` × `Qwen3.8-flash`，`100` 排列)
- 验证器：`Hybrid_Tri_16d`（无前视泄漏 16 维 `Stage 2A` + `Stage 0_last` + `Stage 2B_ep1` 等权 `1/3`）
- 耗时：`333.26s`

## 1. 同家族 vs 跨家族误差相关性与 CW 发生率

| 配对域 | 对数 | Yule's Q | Phi (r) | 条件同错率 P(err_j\|err_i) | 同错同答率 | 联合错率相对独立倍数 |
|---|---:|---:|---:|---:|---:|---:|
| `within_DS` | 1200 | 0.9829 | 0.7433 | 0.7715 | 0.0258 | 6.940× |
| `within_Q38` | 1200 | 0.9936 | 0.7744 | 0.7852 | 0.0192 | 14.021× |
| `within_family_pooled` | 2400 | 0.9880 | 0.7557 | 0.7761 | 0.0225 | 9.267× |
| `cross_family` | 3200 | 0.9685 | 0.5520 | 0.5522 | 0.0116 | 7.391× |

| 策略 | 总错误率 | 全票一致性错误 (Unanimous-Wrong) | CW (conf≥0.50) | CW (conf≥0.70) | CW (conf≥0.80) |
|---|---:|---:|---:|---:|---:|
| `Homo_DS_K4_SC` | 7.88% | 2.00% | 5.38% | 2.50% | 2.00% |
| `Homo_Q38_K4_SC` | 4.74% | 0.50% | 4.74% | 3.00% | 0.50% |
| `Hetero_K4_SC` | 6.19% | 0.50% | 4.93% | 1.43% | 0.50% |
| `Hetero_K8_SC` | 5.66% | 0.50% | 4.15% | 0.50% | 0.50% |
| `Homo_DS_K4+Tri` | 7.50% | 2.00% | 2.50% | 1.50% | 1.50% |
| `Homo_Q38_K4+Tri` | 4.50% | 0.50% | 2.50% | 0.50% | 0.00% |
| `Hetero_K8+Tri` | 6.00% | 0.50% | 1.00% | 0.00% | 0.00% |
| `Adap2to4to8_Ungated_SC` | 5.63% | 1.29% | 4.20% | 1.69% | 1.29% |
| `RiCL_woDAG_v2+Hybrid_Tri_16d` | 5.78% | 1.29% | 1.85% | 0.73% | 0.29% |

## 2. Tier 1 / Tier 2 / Tier 3 逐层路由分桶拆解

| 层级 | 题数占比 | 平均 K | v2 Acc | Homo Q38 K=4 Acc | Hetero K=8 Acc | 相对 Q38 Acc 增益 | 净准确度贡献 | v2 Tokens | 相对 Q38 Token 变化 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Tier_1` | 87.93% | 2.00 | 0.9870 | 0.9873 | 0.9862 | -0.03pp | -0.025pp | 14,469.2 | -64.62% |
| `Tier_2` | 3.92% | 4.00 | 0.8584 | 0.8202 | 0.8686 | +3.83pp | +0.150pp | 85,706.9 | -28.90% |
| `Tier_3` | 8.15% | 8.00 | 0.4994 | 0.6411 | 0.5178 | -14.17pp | -1.155pp | 312,860.6 | +33.63% |

## 3. 超参敏感性与平坦高原（9×9 网格）

- 强同质基线 `Homo_Q38_K4_SC`：`Acc=0.9526`, `AvgTok=59,762.4`
- 严格双赢（Acc > 基线 且 Tok < 基线）网格比例：**0/81 (0.0%)**
- 非劣双赢（Acc >= 基线 且 Tok <= 基线）网格比例：**0/81 (0.0%)**
- 锁定点 `(0.50, 0.50)`：`Acc=0.9423`, `AURC=0.00522`, `AvgK=2.57`, `AvgTok=41,580.6`
- 网格最优 Acc 点 `(0.3, 0.3)`：`Acc=0.9423`, `AURC=0.00524`, `AvgTok=41,124.3`

### `tier2_min_votes` 与 `CARE lambda` 消融

| 参数设置 | Acc | AURC | Avg K | Avg Tok | Tier1 / Tier2 / Tier3 |
|---|---:|---:|---:|---:|---|
| `tier2_min_votes=2` | 0.9459 | 0.00513 | 2.33 | 33,772.4 | 87.9% / 9.7% / 2.3% |
| `tier2_min_votes=3` | 0.9423 | 0.00522 | 2.57 | 41,580.6 | 87.9% / 3.9% / 8.2% |
| `tier2_min_votes=4` | 0.9414 | 0.00511 | 2.68 | 44,301.4 | 87.9% / 1.1% / 11.0% |
| `CARE_lam=0.0` | 0.9423 | 0.00522 | 2.57 | 41,580.6 | 87.9% / 3.9% / 8.2% |
| `CARE_lam=0.25` | 0.9423 | 0.00522 | 2.57 | 41,580.6 | 87.9% / 3.9% / 8.2% |
| `CARE_lam=0.5` | 0.9423 | 0.00522 | 2.57 | 41,580.6 | 87.9% / 3.9% / 8.2% |
| `CARE_lam=0.75` | 0.9423 | 0.00522 | 2.57 | 41,580.6 | 87.9% / 3.9% / 8.2% |
| `CARE_lam=1.0` | 0.9423 | 0.00522 | 2.57 | 41,580.6 | 87.9% / 3.9% / 8.2% |

## 4. 校准质量与选择性预测（ECE / Brier / Risk@80）

### Hard-201 单轨迹校准质量

| 验证器 | N | AUROC | ECE (10-bin) | Brier Score |
|---|---:|---:|---:|---:|
| `Stage0_last` | 1563 | 0.6532 | 0.09021 | 0.08866 |
| `Stage2A_16d` | 1563 | 0.5543 | 0.29658 | 0.16462 |
| `Stage2B_ep1` | 1563 | 0.8303 | 0.01713 | 0.04679 |
| `Hybrid_Tri_16d` | 1563 | 0.7665 | 0.11052 | 0.06698 |

### Hard-201 题级选择性预测与校准

| 方法 | AURC | Risk@50% | Risk@80% | Risk@100% | ECE | Brier | AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Homo_Q38_K4_SC` | 0.00701 | 0.00538 | 0.00538 | 0.04745 | 0.03182 | 0.02789 | 0.9302 |
| `RiCL_Stage0_last+WinSum` | 0.00953 | 0.0067 | 0.012 | 0.0479 | 0.07862 | 0.04970 | 0.8843 |
| `RiCL_Stage2A_16d+WinSum` | 0.00557 | 0.003 | 0.00419 | 0.05185 | 0.33744 | 0.15492 | 0.9311 |
| `RiCL_Stage2B_ep1+WinSum` | 0.00599 | 0.0026 | 0.01081 | 0.05275 | 0.06511 | 0.04119 | 0.9278 |
| `RiCL_Hybrid_Tri_16d+WinSum` | 0.00506 | 0.0014 | 0.00475 | 0.05775 | 0.15690 | 0.06000 | 0.9480 |
| `RiCL_Hybrid_Tri_16d+CARE` | 0.00474 | 0.0014 | 0.00475 | 0.05775 | 0.07583 | 0.03772 | 0.9536 |
| `RiCL_Hybrid_Tri_16d+CARE_x_WinMeanP` | 0.00500 | 0.0014 | 0.00475 | 0.05775 | 0.20824 | 0.08195 | 0.9489 |

## 5. 失败模式 Error Taxonomy（100 排列分布 + 30 典型病例）

- 总体错误率：`5.78%`（`draw 0` 错题数：`11`，抽取病例数：`25`）

| 错误类别 | 每 201 题均错题数 | 占总错误比例 | 占全样本比例 |
|---|---:|---:|---:|
| `Tier1_FalseEarlyStop` | 2.28 | 19.74% | 1.14% |
| `Tier2_FalseEarlyStop` | 1.11 | 9.61% | 0.56% |
| `Tier3_VerifierSelectionError` | 3.27 | 28.31% | 1.64% |
| `Tier3_OracleMiss` | 4.89 | 42.34% | 2.44% |
| `ExtractionOrFormatFailure` | 0.00 | 0.00% | 0.00% |

### 典型错误病例摘录（30 例全表见 `phase3_diagnostics_report.json`）

| # | Perm | Problem ID | Source | 错误类别 | Tier | Conf | Selected Ans | DS/Q38 对数 |
|---:|---:|---|---|---|---:|---:|---|---:|
| 1 | 0 | `olympiadbench__olympiadbench-677` | olympiadbench | `Tier2_FalseEarlyStop` | 2 | 0.5388 | `34215` | 0/4, 0/4 |
| 2 | 0 | `olympiadbench__olympiadbench-940` | olympiadbench | `Tier3_VerifierSelectionError` | 3 | 0.4017 | `\frac{1}{81}` | 0/4, 4/4 |
| 3 | 0 | `omnimath__test_00741` | omni_math | `Tier1_FalseEarlyStop` | 1 | 0.6314 | `\frac{325}{2024}` | 0/4, 0/4 |
| 4 | 0 | `omnimath__test_01056` | omni_math | `Tier2_FalseEarlyStop` | 2 | 0.4987 | `\frac{1}{3}` | 0/4, 0/4 |
| 5 | 0 | `omnimath__test_01866` | omni_math | `Tier3_OracleMiss` | 3 | 0.0886 | `123` | 0/4, 0/4 |
| 6 | 0 | `omnimath__test_02020` | omni_math | `Tier1_FalseEarlyStop` | 1 | 0.8288 | `\frac{2}{1003}` | 3/4, 1/4 |
| 7 | 0 | `omnimath__test_02034` | omni_math | `Tier3_OracleMiss` | 3 | 0.1758 | `366241` | 0/4, 0/4 |
| 8 | 0 | `omnimath__test_02353` | omni_math | `Tier3_VerifierSelectionError` | 3 | 0.5243 | `\frac{1}{1-x} \text{for every }x\in[0,1)` | 0/4, 2/4 |
| 9 | 0 | `omnimath__test_02516` | omni_math | `Tier3_OracleMiss` | 3 | 0.0997 | `1400` | 0/4, 0/4 |
| 10 | 0 | `omnimath__test_03792` | omni_math | `Tier1_FalseEarlyStop` | 1 | 0.6514 | `2023` | 0/4, 0/4 |
| 11 | 0 | `omnimath__test_04078` | omni_math | `Tier3_VerifierSelectionError` | 3 | 0.4304 | `\text{Player }C` | 0/4, 4/4 |
| 12 | 1 | `olympiadbench__olympiadbench-677` | olympiadbench | `Tier1_FalseEarlyStop` | 1 | 0.7208 | `34215` | 0/4, 0/4 |
| 13 | 1 | `omnimath__test_00741` | omni_math | `Tier2_FalseEarlyStop` | 2 | 0.6562 | `\frac{325}{2024}` | 0/4, 0/4 |
| 14 | 1 | `omnimath__test_01055` | omni_math | `Tier3_VerifierSelectionError` | 3 | 0.3412 | `332` | 2/4, 1/4 |
| 15 | 2 | `omnimath__test_01055` | omni_math | `Tier1_FalseEarlyStop` | 1 | 0.6000 | `332` | 2/4, 1/4 |
| 16 | 2 | `omnimath__test_01056` | omni_math | `Tier1_FalseEarlyStop` | 1 | 0.6895 | `\frac{1}{3}` | 0/4, 0/4 |
| 17 | 2 | `omnimath__test_02353` | omni_math | `Tier1_FalseEarlyStop` | 1 | 0.8240 | `\frac{1}{1-x} \text{for every }x\in[0,1)` | 0/4, 2/4 |
| 18 | 4 | `omnimath__test_02020` | omni_math | `Tier2_FalseEarlyStop` | 2 | 0.6388 | `\frac{2}{1003}` | 3/4, 1/4 |
| 19 | 4 | `omnimath__test_02353` | omni_math | `Tier2_FalseEarlyStop` | 2 | 0.6231 | `\frac{1}{1-x} \text{for every }x\in[0,1)` | 0/4, 2/4 |
| 20 | 5 | `omnimath__test_02020` | omni_math | `Tier3_VerifierSelectionError` | 3 | 0.4225 | `\frac{2}{1003}` | 3/4, 1/4 |
| 21 | 9 | `omnimath__test_01055` | omni_math | `Tier2_FalseEarlyStop` | 2 | 0.4839 | `332` | 2/4, 1/4 |
| 22 | 34 | `omnimath__test_03792` | omni_math | `Tier2_FalseEarlyStop` | 2 | 0.5031 | `2023` | 0/4, 0/4 |
| 23 | 1 | `omnimath__test_01056` | omni_math | `Tier3_OracleMiss` | 3 | 0.3417 | `\frac{1}{3}` | 0/4, 0/4 |
| 24 | 1 | `omnimath__test_03792` | omni_math | `Tier3_OracleMiss` | 3 | 0.2516 | `2023` | 0/4, 0/4 |
| 25 | 6 | `olympiadbench__olympiadbench-677` | olympiadbench | `Tier3_OracleMiss` | 3 | 0.3725 | `34215` | 0/4, 0/4 |
