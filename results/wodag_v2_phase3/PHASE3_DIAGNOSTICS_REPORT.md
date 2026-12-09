# RiCL-woDAG v2 Phase 3 深度机制诊断报告（#59, Zero API Cost）

- 评估样本：`Hard-201` (`N=201`，`DeepSeek-v4.1-flash` × `Qwen3.8-flash`，`100` 排列) + `DS-1017` (`N=117`)
- 验证器：`Hybrid_Tri_16d`（无前视泄漏 16 维 `Stage 2A` + `Stage 0_last` + `Stage 2B_ep1` 等权 `1/3`）
- 耗时：`248.8s`

## 1. 同家族 vs 跨家族误差相关性与 CW 发生率

| 配对域 | 对数 | Yule's Q | Phi (r) | 条件同错率 P(err_j\|err_i) | 同错同答率 | 联合错率相对独立倍数 |
|---|---:|---:|---:|---:|---:|---:|
| `within_DS` | 1206 | 0.9754 | 0.7590 | 0.8101 | 0.1003 | 3.790× |
| `within_Q38` | 1206 | 0.9519 | 0.6746 | 0.7403 | 0.0788 | 3.653× |
| `within_family_pooled` | 2412 | 0.9650 | 0.7177 | 0.7761 | 0.0896 | 3.728× |
| `cross_family` | 3216 | 0.9379 | 0.6403 | 0.7149 | 0.0665 | 3.434× |

| 策略 | 总错误率 | 全票一致性错误 (Unanimous-Wrong) | CW (conf≥0.50) | CW (conf≥0.70) | CW (conf≥0.80) |
|---|---:|---:|---:|---:|---:|
| `Homo_DS_K4_SC` | 19.12% | 6.97% | 19.12% | 10.45% | 6.97% |
| `Homo_Q38_K4_SC` | 16.16% | 4.48% | 14.34% | 9.45% | 4.48% |
| `Hetero_K4_SC` | 18.14% | 4.41% | 17.56% | 7.72% | 4.41% |
| `Hetero_K8_SC` | 16.30% | 2.99% | 15.81% | 7.96% | 6.97% |
| `Homo_DS_K4+Tri` | 17.41% | 6.97% | 3.98% | 2.49% | 1.49% |
| `Homo_Q38_K4+Tri` | 15.92% | 4.48% | 5.97% | 2.49% | 0.50% |
| `Hetero_K8+Tri` | 13.93% | 2.99% | 3.98% | 1.99% | 1.49% |
| `Adap2to4to8_Ungated_SC` | 16.52% | 6.61% | 16.02% | 9.00% | 7.01% |
| `RiCL_woDAG_v2+Hybrid_Tri_16d` | 14.04% | 4.82% | 5.22% | 2.16% | 1.69% |

## 2. Tier 1 / Tier 2 / Tier 3 逐层路由分桶拆解

| 层级 | 题数占比 | 平均 K | v2 Acc | Homo Q38 K=4 Acc | Hetero K=8 Acc | 相对 Q38 Acc 增益 | 净准确度贡献 | v2 Tokens | 相对 Q38 Token 变化 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Tier_1` | 68.96% | 2.00 | 0.9501 | 0.9489 | 0.9505 | +0.12pp | +0.080pp | 26,143.9 | -61.59% |
| `Tier_2` | 12.69% | 4.00 | 0.7851 | 0.7557 | 0.7863 | +2.94pp | +0.373pp | 88,595.9 | -3.50% |
| `Tier_3` | 18.36% | 8.00 | 0.5710 | 0.4802 | 0.4455 | +9.08pp | +1.667pp | 229,667.6 | +126.30% |

## 3. 超参敏感性与平坦高原（9×9 网格）

- 强同质基线 `Homo_Q38_K4_SC`：`Acc=0.8384`, `AvgTok=77,218.4`
- 严格双赢（Acc > 基线 且 Tok < 基线）网格比例：**63/81 (77.8%)**
- 非劣双赢（Acc >= 基线 且 Tok <= 基线）网格比例：**63/81 (77.8%)**
- 锁定点 `(0.50, 0.50)`：`Acc=0.8596`, `AURC=0.05425`, `AvgK=3.36`, `AvgTok=71,430.2`
- 网格最优 Acc 点 `(0.3, 0.6)`：`Acc=0.8606`, `AURC=0.05513`, `AvgTok=69,259.7`

### `tier2_min_votes` 与 `CARE lambda` 消融

| 参数设置 | Acc | AURC | Avg K | Avg Tok | Tier1 / Tier2 / Tier3 |
|---|---:|---:|---:|---:|---|
| `tier2_min_votes=2` | 0.8551 | 0.05504 | 3.16 | 66,564.9 | 69.0% / 17.6% / 13.4% |
| `tier2_min_votes=3` | 0.8596 | 0.05425 | 3.36 | 71,430.2 | 69.0% / 12.7% / 18.4% |
| `tier2_min_votes=4` | 0.8604 | 0.05401 | 3.60 | 77,025.9 | 69.0% / 6.7% / 24.4% |
| `CARE_lam=0.0` | 0.8596 | 0.05425 | 3.36 | 71,430.2 | 69.0% / 12.7% / 18.4% |
| `CARE_lam=0.25` | 0.8596 | 0.05425 | 3.36 | 71,430.2 | 69.0% / 12.7% / 18.4% |
| `CARE_lam=0.5` | 0.8596 | 0.05425 | 3.36 | 71,430.2 | 69.0% / 12.7% / 18.4% |
| `CARE_lam=0.75` | 0.8596 | 0.05425 | 3.36 | 71,430.2 | 69.0% / 12.7% / 18.4% |
| `CARE_lam=1.0` | 0.8596 | 0.05425 | 3.36 | 71,430.2 | 69.0% / 12.7% / 18.4% |

## 4. 校准质量与选择性预测（ECE / Brier / Risk@80）

### Hard-201 单轨迹校准质量

| 验证器 | N | AUROC | ECE (10-bin) | Brier Score |
|---|---:|---:|---:|---:|
| `Stage0_last` | 1599 | 0.6107 | 0.17236 | 0.19757 |
| `Stage2A_16d` | 1599 | 0.7208 | 0.27560 | 0.22044 |
| `Stage2B_ep1` | 1599 | 0.8125 | 0.10265 | 0.14145 |
| `Hybrid_Tri_16d` | 1599 | 0.7792 | 0.10158 | 0.13608 |

### Hard-201 题级选择性预测与校准

| 方法 | AURC | Risk@50% | Risk@80% | Risk@100% | ECE | Brier | AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Homo_Q38_K4_SC` | 0.07263 | 0.06081 | 0.08226 | 0.16164 | 0.08204 | 0.10694 | 0.7925 |
| `RiCL_Stage0_last+WinSum` | 0.07579 | 0.07831 | 0.08881 | 0.15557 | 0.11141 | 0.12163 | 0.7536 |
| `RiCL_Stage2A_16d+WinSum` | 0.07319 | 0.04786 | 0.06735 | 0.13746 | 0.36411 | 0.23197 | 0.7879 |
| `RiCL_Stage2B_ep1+WinSum` | 0.06309 | 0.03264 | 0.05927 | 0.14508 | 0.15299 | 0.13335 | 0.8414 |
| `RiCL_Hybrid_Tri_16d+WinSum` | 0.05446 | 0.0397 | 0.06623 | 0.14045 | 0.19771 | 0.13683 | 0.8114 |
| `RiCL_Hybrid_Tri_16d+CARE` | 0.05513 | 0.0397 | 0.07046 | 0.14045 | 0.04763 | 0.09894 | 0.8066 |
| `RiCL_Hybrid_Tri_16d+CARE_x_WinMeanP` | 0.05415 | 0.0395 | 0.06747 | 0.14045 | 0.25554 | 0.16171 | 0.8140 |

## 5. 失败模式 Error Taxonomy（100 排列分布 + 30 典型病例）

- 总体错误率：`14.04%`（`draw 0` 错题数：`28`，抽取病例数：`30`）

| 错误类别 | 每 201 题均错题数 | 占总错误比例 | 占全样本比例 |
|---|---:|---:|---:|
| `Tier1_FalseEarlyStop` | 6.92 | 24.51% | 3.44% |
| `Tier2_FalseEarlyStop` | 5.48 | 19.41% | 2.73% |
| `Tier3_VerifierSelectionError` | 4.84 | 17.14% | 2.41% |
| `Tier3_OracleMiss` | 10.99 | 38.93% | 5.47% |
| `ExtractionOrFormatFailure` | 0.00 | 0.00% | 0.00% |

### 典型错误病例摘录（30 例全表见 `phase3_diagnostics_report.json`）

| # | Perm | Problem ID | Source | 错误类别 | Tier | Conf | Selected Ans | DS/Q38 对数 |
|---:|---:|---|---|---|---:|---:|---|---:|
| 1 | 0 | `beyondaime__000` | beyondaime | `Tier2_FalseEarlyStop` | 2 | 0.5538 | `3032` | 0/4, 0/4 |
| 2 | 0 | `beyondaime__008` | beyondaime | `Tier3_VerifierSelectionError` | 3 | 0.3437 | `9` | 0/4, 1/4 |
| 3 | 0 | `beyondaime__009` | beyondaime | `Tier3_OracleMiss` | 3 | 0.1562 | `16` | 0/4, 0/4 |
| 4 | 0 | `beyondaime__011` | beyondaime | `Tier1_FalseEarlyStop` | 1 | 0.8190 | `13` | 0/4, 0/4 |
| 5 | 0 | `beyondaime__015` | beyondaime | `Tier3_OracleMiss` | 3 | 0.1156 | `36` | 0/4, 0/4 |
| 6 | 0 | `beyondaime__016` | beyondaime | `Tier1_FalseEarlyStop` | 1 | 0.7320 | `\frac{95}{4}` | 0/4, 1/4 |
| 7 | 0 | `beyondaime__018` | beyondaime | `Tier3_OracleMiss` | 3 | 0.2564 | `40` | 0/4, 0/4 |
| 8 | 0 | `beyondaime__026` | beyondaime | `Tier3_OracleMiss` | 3 | 0.3373 | `128` | 0/4, 0/4 |
| 9 | 0 | `beyondaime__055` | beyondaime | `Tier1_FalseEarlyStop` | 1 | 0.8260 | `982` | 0/4, 0/4 |
| 10 | 0 | `beyondaime__062` | beyondaime | `Tier3_OracleMiss` | 3 | 0.1780 | `3599` | 0/4, 0/4 |
| 11 | 0 | `beyondaime__066` | beyondaime | `Tier2_FalseEarlyStop` | 2 | 0.5143 | `9900` | 0/4, 0/4 |
| 12 | 0 | `beyondaime__070` | beyondaime | `Tier3_VerifierSelectionError` | 3 | 0.4669 | `6400` | 0/4, 1/4 |
| 13 | 0 | `beyondaime__073` | beyondaime | `Tier2_FalseEarlyStop` | 2 | 0.6479 | `15743` | 0/4, 0/4 |
| 14 | 0 | `beyondaime__088` | beyondaime | `Tier3_OracleMiss` | 3 | 0.1474 | `2022675` | 0/4, 0/4 |
| 15 | 0 | `omnimath__test_00068` | omni_math | `Tier3_OracleMiss` | 3 | 0.2890 | `\frac{1}{\operatorname{lcm}(1,2,\dots,n)}` | 0/4, 0/4 |
| 16 | 0 | `omnimath__test_00079` | omni_math | `Tier3_OracleMiss` | 3 | 0.2110 | `21` | 0/4, 0/4 |
| 17 | 0 | `omnimath__test_00303` | omni_math | `Tier3_VerifierSelectionError` | 3 | 0.2470 | `\text{Proved}` | 1/4, 0/4 |
| 18 | 0 | `omnimath__test_01196` | omni_math | `Tier3_OracleMiss` | 3 | 0.0513 | `4020000` | 0/4, 0/4 |
| 19 | 0 | `omnimath__test_01392` | omni_math | `Tier1_FalseEarlyStop` | 1 | 0.6856 | `950` | 0/4, 0/4 |
| 20 | 0 | `omnimath__test_01447` | omni_math | `Tier1_FalseEarlyStop` | 1 | 0.8330 | `-2009` | 0/4, 0/4 |
| 21 | 0 | `omnimath__test_03597` | omni_math | `Tier2_FalseEarlyStop` | 2 | 0.3855 | `4080400` | 0/4, 1/4 |
| 22 | 0 | `omnimath__test_03696` | omni_math | `Tier1_FalseEarlyStop` | 1 | 0.6251 | `|S|+1` | 2/4, 0/4 |
| 23 | 0 | `omnimath__test_03699` | omni_math | `Tier3_OracleMiss` | 3 | 0.4800 | `100891928` | 0/4, 0/4 |
| 24 | 0 | `omnimath__test_03806` | omni_math | `Tier3_OracleMiss` | 3 | 0.1143 | `\begin{gathered}
\min (a-b)(b-c)(c-d)(d-a)=-\frac{1}{8},\\[2mm]
\text{attained exactly when }u=\pm\frac{1}{4}, \varepsilon=\pm1,\text{ and either}\\[1mm]
(a,b,c,d)=(
u+\frac{\varepsilon\sqrt{3}}{4},
-u+\frac{\varepsilon\sqrt{3}}{4},
u-\frac{\varepsilon\sqrt{3}}{4},
-u-\frac{\varepsilon\sqrt{3}}{4}
),\\[1mm]
\text{or}\\[1mm]
(a,b,c,d)=(
u+\frac{\varepsilon\sqrt{3}}{4},
-u-\frac{\varepsilon\sqrt{3}}{4},
u-\frac{\varepsilon\sqrt{3}}{4},
-u+\frac{\varepsilon\sqrt{3}}{4}
).
\end{gathered}` | 0/4, 0/4 |
| 25 | 0 | `omnimath__test_03870` | omni_math | `Tier1_FalseEarlyStop` | 1 | 0.8106 | `337` | 0/4, 0/4 |
| 26 | 0 | `omnimath__test_03993` | omni_math | `Tier3_VerifierSelectionError` | 3 | 0.2208 | `4` | 4/4, 0/4 |
| 27 | 0 | `omnimath__test_04032` | omni_math | `Tier2_FalseEarlyStop` | 2 | 0.6551 | `9` | 0/4, 0/4 |
| 28 | 0 | `omnimath__test_04237` | omni_math | `Tier3_VerifierSelectionError` | 3 | 0.1850 | `2` | 3/4, 1/4 |
| 29 | 1 | `omnimath__test_00068` | omni_math | `Tier2_FalseEarlyStop` | 2 | 0.5247 | `\frac1{\operatorname{lcm}(1,2,\dots,n)}` | 0/4, 0/4 |
| 30 | 1 | `omnimath__test_03597` | omni_math | `Tier3_VerifierSelectionError` | 3 | 0.3732 | `2020^2` | 0/4, 1/4 |
