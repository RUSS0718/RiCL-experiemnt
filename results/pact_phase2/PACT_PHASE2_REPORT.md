# PACT Phase 2 审稿终极加固评测报告（WP-6 ~ WP-9）

- 排列：`100` × 簇 Bootstrap：`2000`（按 `question_group_id` 聚簇）
- 耗时：`662.23s` · `results/track2-frozen200/` 只读未改

---

## Module 1 (WP-6)：修复伪重复后的逐排列独立题组 LTT 有限样本风险控制

### frozen200_per_draw_in_domain_LTT

| 方法 | Target α | N_cal_groups | Mean Thr | Mean Cov | Mean Risk | P90 Risk | Empirical Ctrl Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Homo_Q38_K4_SC` | 0.05 | 100 | 1.0100 | 0.0000 | 0.00000 | 0.00000 | 100.00% |
| `Homo_Q38_K4_SC` | 0.08 | 100 | 1.0000 | 0.9300 | 0.00000 | 0.00000 | 100.00% |
| `Homo_Q38_K4_SC` | 0.10 | 100 | 0.5000 | 0.9800 | 0.04082 | 0.04082 | 100.00% |
| `Homo_Q38_K4_SC` | 0.15 | 100 | 0.5000 | 0.9800 | 0.04082 | 0.04082 | 100.00% |
| `Hetero_K8_SC` | 0.05 | 100 | 1.0100 | 0.0000 | 0.00000 | 0.00000 | 100.00% |
| `Hetero_K8_SC` | 0.08 | 100 | 0.7500 | 0.8700 | 0.00000 | 0.00000 | 100.00% |
| `Hetero_K8_SC` | 0.10 | 100 | 0.3663 | 0.9521 | 0.04224 | 0.06122 | 100.00% |
| `Hetero_K8_SC` | 0.15 | 100 | 0.2500 | 0.9800 | 0.06122 | 0.06122 | 100.00% |
| `Adap_Ungated_SC` | 0.05 | 100 | 1.0100 | 0.0000 | 0.00000 | 0.00000 | 100.00% |
| `Adap_Ungated_SC` | 0.08 | 100 | 0.7774 | 0.6846 | 0.01311 | 0.03300 | 100.00% |
| `Adap_Ungated_SC` | 0.10 | 100 | 0.4140 | 0.9242 | 0.04474 | 0.06122 | 100.00% |
| `Adap_Ungated_SC` | 0.15 | 100 | 0.2500 | 0.9800 | 0.06122 | 0.06122 | 100.00% |
| `PACT_p_adapt_TPCS` | 0.05 | 100 | 1.0100 | 0.0000 | 0.00000 | 0.00000 | 100.00% |
| `PACT_p_adapt_TPCS` | 0.08 | 100 | 0.9923 | 0.1183 | 0.00000 | 0.00000 | 100.00% |
| `PACT_p_adapt_TPCS` | 0.10 | 100 | 0.8266 | 0.6140 | 0.00132 | 0.00000 | 100.00% |
| `PACT_p_adapt_TPCS` | 0.15 | 100 | 0.1872 | 0.9500 | 0.03158 | 0.03158 | 100.00% |
| `PACT_p_adapt_Kvalid` | 0.05 | 100 | 1.0100 | 0.0000 | 0.00000 | 0.00000 | 100.00% |
| `PACT_p_adapt_Kvalid` | 0.08 | 100 | 0.9926 | 0.1210 | 0.00000 | 0.00000 | 100.00% |
| `PACT_p_adapt_Kvalid` | 0.10 | 100 | 0.8349 | 0.6219 | 0.00087 | 0.00000 | 100.00% |
| `PACT_p_adapt_Kvalid` | 0.15 | 100 | 0.3543 | 0.9369 | 0.01895 | 0.03158 | 100.00% |
| `PACT_TriView_TPCS` | 0.05 | 100 | 1.0100 | 0.0000 | 0.00000 | 0.00000 | 100.00% |
| `PACT_TriView_TPCS` | 0.08 | 100 | 0.8446 | 0.4295 | 0.00260 | 0.01176 | 100.00% |
| `PACT_TriView_TPCS` | 0.10 | 100 | 0.6638 | 0.8059 | 0.00663 | 0.01205 | 100.00% |
| `PACT_TriView_TPCS` | 0.15 | 100 | 0.1877 | 0.9700 | 0.05155 | 0.05155 | 100.00% |

### Hard-201_per_draw_in_domain_LTT

| 方法 | Target α | N_cal_groups | Mean Thr | Mean Cov | Mean Risk | P90 Risk | Empirical Ctrl Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Homo_Q38_K4_SC` | 0.08 | 100 | 1.0100 | 0.0000 | 0.00000 | 0.00000 | 100.00% |
| `Homo_Q38_K4_SC` | 0.10 | 100 | 1.0100 | 0.0000 | 0.00000 | 0.00000 | 100.00% |
| `Homo_Q38_K4_SC` | 0.15 | 100 | 1.0000 | 0.7327 | 0.08108 | 0.08108 | 100.00% |
| `Homo_Q38_K4_SC` | 0.20 | 100 | 0.6325 | 0.9178 | 0.14707 | 0.16326 | 100.00% |
| `Hetero_K8_SC` | 0.08 | 100 | 1.0100 | 0.0000 | 0.00000 | 0.00000 | 100.00% |
| `Hetero_K8_SC` | 0.10 | 100 | 1.0000 | 0.6733 | 0.07353 | 0.07353 | 100.00% |
| `Hetero_K8_SC` | 0.15 | 100 | 0.6250 | 0.8812 | 0.12360 | 0.12360 | 100.00% |
| `Hetero_K8_SC` | 0.20 | 100 | 0.5000 | 0.9505 | 0.14583 | 0.14583 | 100.00% |
| `Adap_Ungated_SC` | 0.08 | 100 | 1.0100 | 0.0000 | 0.00000 | 0.00000 | 100.00% |
| `Adap_Ungated_SC` | 0.10 | 100 | 1.0098 | 0.0159 | 0.00211 | 0.00000 | 98.00% |
| `Adap_Ungated_SC` | 0.15 | 100 | 0.9371 | 0.5508 | 0.07669 | 0.13187 | 99.00% |
| `Adap_Ungated_SC` | 0.20 | 100 | 0.5162 | 0.9468 | 0.14836 | 0.15625 | 100.00% |
| `PACT_p_adapt_TPCS` | 0.08 | 100 | 1.0063 | 0.0066 | 0.00075 | 0.00000 | 100.00% |
| `PACT_p_adapt_TPCS` | 0.10 | 100 | 0.7861 | 0.3734 | 0.04407 | 0.08231 | 100.00% |
| `PACT_p_adapt_TPCS` | 0.15 | 100 | 0.2765 | 0.8080 | 0.08861 | 0.10714 | 100.00% |
| `PACT_p_adapt_TPCS` | 0.20 | 100 | 0.1670 | 0.8729 | 0.11705 | 0.12500 | 100.00% |
| `PACT_p_adapt_Kvalid` | 0.08 | 100 | 1.0063 | 0.0066 | 0.00075 | 0.00000 | 100.00% |
| `PACT_p_adapt_Kvalid` | 0.10 | 100 | 0.7819 | 0.3804 | 0.04448 | 0.08219 | 100.00% |
| `PACT_p_adapt_Kvalid` | 0.15 | 100 | 0.2765 | 0.8080 | 0.08861 | 0.10714 | 100.00% |
| `PACT_p_adapt_Kvalid` | 0.20 | 100 | 0.1670 | 0.8729 | 0.11705 | 0.12500 | 100.00% |
| `PACT_TriView_TPCS` | 0.08 | 100 | 0.9766 | 0.0561 | 0.00579 | 0.00000 | 99.00% |
| `PACT_TriView_TPCS` | 0.10 | 100 | 0.7611 | 0.4388 | 0.05371 | 0.08772 | 100.00% |
| `PACT_TriView_TPCS` | 0.15 | 100 | 0.5317 | 0.7521 | 0.08340 | 0.10127 | 100.00% |
| `PACT_TriView_TPCS` | 0.20 | 100 | 0.2312 | 0.9236 | 0.12622 | 0.13830 | 100.00% |

### 探索性跨分布阈值迁移（Hard-201 → frozen200，逐排列独立标定）

| 方法 | Target α | N_cal_groups | Mean Thr | Mean Cov | Mean Risk | Below-α Rate |
|---|---:|---:|---:|---:|---:|---:|
| `Homo_Q38_K4_SC` | 0.05 | 201 | 1.0100 | 0.0000 | 0.00000 | 100.00% |
| `Homo_Q38_K4_SC` | 0.08 | 201 | 1.0100 | 0.0000 | 0.00000 | 100.00% |
| `Homo_Q38_K4_SC` | 0.10 | 201 | 1.0100 | 0.0000 | 0.00000 | 100.00% |
| `Hetero_K8_SC` | 0.05 | 201 | 1.0100 | 0.0000 | 0.00000 | 100.00% |
| `Hetero_K8_SC` | 0.08 | 201 | 1.0100 | 0.0000 | 0.00000 | 100.00% |
| `Hetero_K8_SC` | 0.10 | 201 | 1.0100 | 0.0000 | 0.00000 | 100.00% |
| `Adap_Ungated_SC` | 0.05 | 201 | 1.0100 | 0.0000 | 0.00000 | 100.00% |
| `Adap_Ungated_SC` | 0.08 | 201 | 1.0100 | 0.0000 | 0.00000 | 100.00% |
| `Adap_Ungated_SC` | 0.10 | 201 | 1.0100 | 0.0000 | 0.00000 | 100.00% |
| `PACT_p_adapt_TPCS` | 0.05 | 201 | 1.0100 | 0.0000 | 0.00000 | 100.00% |
| `PACT_p_adapt_TPCS` | 0.08 | 201 | 1.0100 | 0.0000 | 0.00000 | 100.00% |
| `PACT_p_adapt_TPCS` | 0.10 | 201 | 0.9122 | 0.3283 | 0.00417 | 100.00% |
| `PACT_TriView_TPCS` | 0.05 | 201 | 1.0100 | 0.0000 | 0.00000 | 100.00% |
| `PACT_TriView_TPCS` | 0.08 | 201 | 1.0100 | 0.0000 | 0.00000 | 100.00% |
| `PACT_TriView_TPCS` | 0.10 | 201 | 0.9612 | 0.1290 | 0.00168 | 100.00% |

---

## Module 2 (WP-7)：ModelSwitch (AAAI 2026) 忠实复现、FC-ESR 与等风险最小成本前沿

### Hard-201 · ModelSwitch 对比与错误共识早停率 (FC-ESR)

| 策略 | Avg K | Avg Tok | Acc | AURC | E-AURC | Risk@80% | EarlyStop% | ES Err% | FC-ESR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ModelSwitch_DS2Q38_k2_g1.0` | 2.61 | 44,502.0 | 0.8280 | 0.12271 | 0.10653 | 0.11954 | 84.79% | 11.96% | 0.1014 |
| `ModelSwitch_DS2Q38_k4_g0.75` | 4.48 | 71,596.5 | 0.8259 | 0.09836 | 0.08180 | 0.09986 | 88.06% | 11.86% | 0.1045 |
| `ModelSwitch_DS2Q38_k4_g1.0` | 4.92 | 81,488.7 | 0.8370 | 0.09614 | 0.08165 | 0.09317 | 77.11% | 9.03% | 0.0697 |
| `ModelSwitch_Q38toDS_k2_g1.0` | 2.70 | 58,913.4 | 0.8369 | 0.10227 | 0.08773 | 0.09777 | 82.60% | 9.78% | 0.0808 |
| `ModelSwitch_Q38toDS_k4_g0.75` | 4.52 | 92,646.7 | 0.8507 | 0.07258 | 0.06047 | 0.08716 | 87.06% | 10.86% | 0.0945 |
| `ModelSwitch_Q38toDS_k4_g1.0` | 5.05 | 107,844.7 | 0.8444 | 0.07086 | 0.05768 | 0.07736 | 73.63% | 6.08% | 0.0448 |
| `ModelSwitch_DS2Q38_k2_g1.0+p_adapt` | 2.61 | 44,502.0 | 0.8325 | 0.07232 | 0.05700 | 0.06702 | 84.79% | 11.96% | 0.1014 |
| `ModelSwitch_Q38toDS_k2_g1.0+p_adapt` | 2.70 | 58,913.4 | 0.8489 | 0.06629 | 0.05385 | 0.07876 | 82.60% | 9.78% | 0.0808 |
| `ESC_W2_Hetero` | 2.88 | 59,130.2 | 0.8358 | 0.08897 | 0.07426 | 0.08427 | 89.74% | 10.73% | 0.0963 |
| `ESC_W4_Hetero` | 5.08 | 97,273.8 | 0.8385 | 0.07135 | 0.05714 | 0.08225 | 72.93% | 6.04% | 0.0441 |
| `ASC_p0.85_Hetero` | 3.03 | 63,100.8 | 0.8361 | 0.08901 | 0.07436 | 0.08427 | 86.81% | 10.01% | 0.0869 |
| `ASC_p0.90_Hetero` | 4.10 | 78,647.9 | 0.8385 | 0.07738 | 0.06317 | 0.08005 | 80.88% | 7.88% | 0.0637 |
| `ASC_p0.95_Hetero` | 5.03 | 95,998.1 | 0.8385 | 0.07135 | 0.05714 | 0.08118 | 77.99% | 7.18% | 0.0560 |
| `Adap_Ungated_SC` | 2.98 | 61,729.2 | 0.8348 | 0.08904 | 0.07416 | 0.08447 | 85.63% | 9.67% | 0.0828 |
| `PACT_p_adapt_t0.5_TPCS` | 3.77 | 79,194.2 | 0.8549 | 0.06183 | 0.05039 | 0.05907 | 73.61% | 4.96% | 0.0365 |
| `PACT_Dual_t0.5_TPCS` | 3.28 | 69,122.5 | 0.8578 | 0.05253 | 0.04153 | 0.07205 | 83.02% | 8.61% | 0.0715 |
| `PACT_TriView_t0.5_TPCS` | 3.36 | 71,430.2 | 0.8596 | 0.05425 | 0.04354 | 0.06789 | 81.64% | 7.56% | 0.0617 |

### Hard-201 · Cost-at-Matched-Risk@80%（带 Acc 下限约束）

- **Target Risk@80% ≤ `0.060`**:
  - `ASC`: *Infeasible*
  - `ESC`: *Infeasible*
  - `Fixed_Verifier`: *Infeasible*
  - `ModelSwitch`: *Infeasible*
  - `ModelSwitch+Verifier`: *Infeasible*
  - `PACT_Dual`: *Infeasible*
  - `PACT_TriView`: *Infeasible*
  - `PACT_p_adapt`: min AvgTok=`71,972.5` (`PACT_p_adapt_t0.3_TPCS`, Acc=`0.8536`, Risk@80%=`0.05994`)
  - `Ungated_SC`: *Infeasible*
- **Target Risk@80% ≤ `0.065`**:
  - `ASC`: *Infeasible*
  - `ESC`: *Infeasible*
  - `Fixed_Verifier`: *Infeasible*
  - `ModelSwitch`: *Infeasible*
  - `ModelSwitch+Verifier`: *Infeasible*
  - `PACT_Dual`: *Infeasible*
  - `PACT_TriView`: *Infeasible*
  - `PACT_p_adapt`: min AvgTok=`71,972.5` (`PACT_p_adapt_t0.3_TPCS`, Acc=`0.8536`, Risk@80%=`0.05994`)
  - `Ungated_SC`: *Infeasible*
- **Target Risk@80% ≤ `0.075`**:
  - `ASC`: *Infeasible*
  - `ESC`: *Infeasible*
  - `Fixed_Verifier`: min AvgTok=`137,455.5` (`Fixed_Hetero_K8_Tri`, Acc=`0.8607`, Risk@80%=`0.07453`)
  - `ModelSwitch`: *Infeasible*
  - `ModelSwitch+Verifier`: *Infeasible*
  - `PACT_Dual`: min AvgTok=`63,944.1` (`PACT_Dual_t0.3_TPCS`, Acc=`0.8561`, Risk@80%=`0.07460`)
  - `PACT_TriView`: min AvgTok=`64,405.3` (`PACT_TriView_t0.3_TPCS`, Acc=`0.8587`, Risk@80%=`0.07137`)
  - `PACT_p_adapt`: min AvgTok=`71,972.5` (`PACT_p_adapt_t0.3_TPCS`, Acc=`0.8536`, Risk@80%=`0.05994`)
  - `Ungated_SC`: *Infeasible*
- **Target Risk@80% ≤ `0.085`**:
  - `ASC`: *Infeasible*
  - `ESC`: *Infeasible*
  - `Fixed_Verifier`: min AvgTok=`137,455.5` (`Fixed_Hetero_K8_Tri`, Acc=`0.8607`, Risk@80%=`0.07453`)
  - `ModelSwitch`: *Infeasible*
  - `ModelSwitch+Verifier`: *Infeasible*
  - `PACT_Dual`: min AvgTok=`63,944.1` (`PACT_Dual_t0.3_TPCS`, Acc=`0.8561`, Risk@80%=`0.07460`)
  - `PACT_TriView`: min AvgTok=`64,405.3` (`PACT_TriView_t0.3_TPCS`, Acc=`0.8587`, Risk@80%=`0.07137`)
  - `PACT_p_adapt`: min AvgTok=`71,972.5` (`PACT_p_adapt_t0.3_TPCS`, Acc=`0.8536`, Risk@80%=`0.05994`)
  - `Ungated_SC`: *Infeasible*

### frozen200 · ModelSwitch 对比与错误共识早停率 (FC-ESR)

| 策略 | Avg K | Avg Tok | Acc | AURC | E-AURC | Risk@80% | EarlyStop% | ES Err% | FC-ESR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ModelSwitch_DS2Q38_k2_g1.0` | 2.44 | 35,722.8 | 0.9420 | 0.02936 | 0.02750 | 0.02851 | 89.03% | 2.85% | 0.0254 |
| `ModelSwitch_DS2Q38_k4_g0.75` | 4.34 | 45,424.3 | 0.9450 | 0.02465 | 0.02297 | 0.02353 | 91.50% | 2.73% | 0.0250 |
| `ModelSwitch_DS2Q38_k4_g1.0` | 4.60 | 52,708.9 | 0.9434 | 0.02448 | 0.02271 | 0.02353 | 85.00% | 2.35% | 0.0200 |
| `ModelSwitch_Q38toDS_k2_g1.0` | 2.19 | 33,839.2 | 0.9518 | 0.02072 | 0.01940 | 0.02008 | 95.16% | 2.01% | 0.0192 |
| `ModelSwitch_Q38toDS_k4_g0.75` | 4.16 | 63,102.0 | 0.9500 | 0.00710 | 0.00571 | 0.00538 | 96.00% | 3.12% | 0.0300 |
| `ModelSwitch_Q38toDS_k4_g1.0` | 4.28 | 65,546.7 | 0.9510 | 0.00686 | 0.00551 | 0.00538 | 93.00% | 0.54% | 0.0050 |
| `ModelSwitch_DS2Q38_k2_g1.0+p_adapt` | 2.44 | 35,722.8 | 0.9420 | 0.01380 | 0.01194 | 0.01869 | 89.03% | 2.85% | 0.0254 |
| `ModelSwitch_Q38toDS_k2_g1.0+p_adapt` | 2.19 | 33,839.2 | 0.9504 | 0.00471 | 0.00332 | 0.00950 | 95.16% | 2.01% | 0.0192 |
| `ESC_W2_Hetero` | 2.51 | 40,043.5 | 0.9437 | 0.01617 | 0.01441 | 0.01436 | 93.15% | 2.30% | 0.0214 |
| `ESC_W4_Hetero` | 4.56 | 60,102.1 | 0.9434 | 0.00819 | 0.00642 | 0.00581 | 86.05% | 0.58% | 0.0050 |
| `ASC_p0.85_Hetero` | 2.48 | 36,160.6 | 0.9441 | 0.01616 | 0.01442 | 0.01436 | 93.66% | 1.84% | 0.0173 |
| `ASC_p0.90_Hetero` | 3.51 | 45,773.2 | 0.9438 | 0.01058 | 0.00883 | 0.00848 | 92.09% | 0.80% | 0.0073 |
| `ASC_p0.95_Hetero` | 4.47 | 57,591.1 | 0.9434 | 0.00816 | 0.00639 | 0.00581 | 90.45% | 0.55% | 0.0050 |
| `Adap_Ungated_SC` | 2.54 | 41,124.3 | 0.9437 | 0.01613 | 0.01437 | 0.01436 | 91.86% | 1.85% | 0.0169 |
| `PACT_p_adapt_t0.5_TPCS` | 2.56 | 41,634.4 | 0.9472 | 0.00610 | 0.00455 | 0.01081 | 91.70% | 1.67% | 0.0153 |
| `PACT_Dual_t0.5_TPCS` | 2.55 | 41,166.1 | 0.9522 | 0.00528 | 0.00400 | 0.00931 | 91.86% | 1.85% | 0.0169 |
| `PACT_TriView_t0.5_TPCS` | 2.57 | 41,580.6 | 0.9422 | 0.00522 | 0.00337 | 0.00494 | 91.85% | 1.85% | 0.0169 |

### frozen200 · Cost-at-Matched-Risk@80%（带 Acc 下限约束）

- **Target Risk@80% ≤ `0.005`**:
  - `ASC`: *Infeasible*
  - `ESC`: *Infeasible*
  - `Fixed_Verifier`: min AvgTok=`83,528.5` (`Fixed_Hetero_K8_Tri`, Acc=`0.9400`, Risk@80%=`0.00000`)
  - `LLM_Jury`: min AvgTok=`54,805.5` (`Jury_3Fam_K6`, Acc=`0.9509`, Risk@80%=`0.00127`)
  - `ModelSwitch`: *Infeasible*
  - `ModelSwitch+Verifier`: *Infeasible*
  - `PACT_Dual`: *Infeasible*
  - `PACT_TriView`: min AvgTok=`41,124.3` (`PACT_TriView_t0.3_TPCS`, Acc=`0.9422`, Risk@80%=`0.00500`)
  - `PACT_p_adapt`: *Infeasible*
  - `Ungated_SC`: *Infeasible*
- **Target Risk@80% ≤ `0.010`**:
  - `ASC`: min AvgTok=`45,773.2` (`ASC_p0.90_Hetero`, Acc=`0.9438`, Risk@80%=`0.00848`)
  - `ESC`: min AvgTok=`60,102.1` (`ESC_W4_Hetero`, Acc=`0.9434`, Risk@80%=`0.00581`)
  - `Fixed_Verifier`: min AvgTok=`83,528.5` (`Fixed_Hetero_K8_Tri`, Acc=`0.9400`, Risk@80%=`0.00000`)
  - `LLM_Jury`: min AvgTok=`54,805.5` (`Jury_3Fam_K6`, Acc=`0.9509`, Risk@80%=`0.00127`)
  - `ModelSwitch`: min AvgTok=`63,102.0` (`ModelSwitch_Q38toDS_k4_g0.75`, Acc=`0.9500`, Risk@80%=`0.00538`)
  - `ModelSwitch+Verifier`: min AvgTok=`33,839.2` (`ModelSwitch_Q38toDS_k2_g1.0+p_adapt`, Acc=`0.9504`, Risk@80%=`0.00950`)
  - `PACT_Dual`: min AvgTok=`41,124.3` (`PACT_Dual_t0.3_TPCS`, Acc=`0.9522`, Risk@80%=`0.00937`)
  - `PACT_TriView`: min AvgTok=`41,124.3` (`PACT_TriView_t0.3_TPCS`, Acc=`0.9422`, Risk@80%=`0.00500`)
  - `PACT_p_adapt`: *Infeasible*
  - `Ungated_SC`: *Infeasible*
- **Target Risk@80% ≤ `0.015`**:
  - `ASC`: min AvgTok=`36,160.6` (`ASC_p0.85_Hetero`, Acc=`0.9441`, Risk@80%=`0.01436`)
  - `ESC`: min AvgTok=`40,043.5` (`ESC_W2_Hetero`, Acc=`0.9437`, Risk@80%=`0.01436`)
  - `Fixed_Verifier`: min AvgTok=`83,528.5` (`Fixed_Hetero_K8_Tri`, Acc=`0.9400`, Risk@80%=`0.00000`)
  - `LLM_Jury`: min AvgTok=`54,805.5` (`Jury_3Fam_K6`, Acc=`0.9509`, Risk@80%=`0.00127`)
  - `ModelSwitch`: min AvgTok=`63,102.0` (`ModelSwitch_Q38toDS_k4_g0.75`, Acc=`0.9500`, Risk@80%=`0.00538`)
  - `ModelSwitch+Verifier`: min AvgTok=`33,839.2` (`ModelSwitch_Q38toDS_k2_g1.0+p_adapt`, Acc=`0.9504`, Risk@80%=`0.00950`)
  - `PACT_Dual`: min AvgTok=`41,124.3` (`PACT_Dual_t0.3_TPCS`, Acc=`0.9522`, Risk@80%=`0.00937`)
  - `PACT_TriView`: min AvgTok=`41,124.3` (`PACT_TriView_t0.3_TPCS`, Acc=`0.9422`, Risk@80%=`0.00500`)
  - `PACT_p_adapt`: min AvgTok=`41,124.3` (`PACT_p_adapt_t0.3_TPCS`, Acc=`0.9472`, Risk@80%=`0.01081`)
  - `Ungated_SC`: min AvgTok=`41,124.3` (`Adap_Ungated_SC`, Acc=`0.9437`, Risk@80%=`0.01436`)
- **Target Risk@80% ≤ `0.020`**:
  - `ASC`: min AvgTok=`36,160.6` (`ASC_p0.85_Hetero`, Acc=`0.9441`, Risk@80%=`0.01436`)
  - `ESC`: min AvgTok=`40,043.5` (`ESC_W2_Hetero`, Acc=`0.9437`, Risk@80%=`0.01436`)
  - `Fixed_Verifier`: min AvgTok=`83,528.5` (`Fixed_Hetero_K8_Tri`, Acc=`0.9400`, Risk@80%=`0.00000`)
  - `LLM_Jury`: min AvgTok=`54,805.5` (`Jury_3Fam_K6`, Acc=`0.9509`, Risk@80%=`0.00127`)
  - `ModelSwitch`: min AvgTok=`63,102.0` (`ModelSwitch_Q38toDS_k4_g0.75`, Acc=`0.9500`, Risk@80%=`0.00538`)
  - `ModelSwitch+Verifier`: min AvgTok=`33,839.2` (`ModelSwitch_Q38toDS_k2_g1.0+p_adapt`, Acc=`0.9504`, Risk@80%=`0.00950`)
  - `PACT_Dual`: min AvgTok=`41,124.3` (`PACT_Dual_t0.3_TPCS`, Acc=`0.9522`, Risk@80%=`0.00937`)
  - `PACT_TriView`: min AvgTok=`41,124.3` (`PACT_TriView_t0.3_TPCS`, Acc=`0.9422`, Risk@80%=`0.00500`)
  - `PACT_p_adapt`: min AvgTok=`41,124.3` (`PACT_p_adapt_t0.3_TPCS`, Acc=`0.9472`, Risk@80%=`0.01081`)
  - `Ungated_SC`: min AvgTok=`41,124.3` (`Adap_Ungated_SC`, Acc=`0.9437`, Risk@80%=`0.01436`)

---

## Module 3 (WP-8)：严格 2×2 解耦消融、PACT-Lite 锁定与分层校准

### Hard-201 · 2×2 消融（控制生成器池与验证信号）

#### 验证信号：`p_adapt`
| 格子 (Gate × Vote) | Avg Tok | Acc | AURC | E-AURC | Risk@80% | FC-ESR |
|---|---:|---:|---:|---:|---:|---:|
| `A_NoGate_NoVote` | 61,729.2 | 0.8348 | 0.08904 | 0.07416 | 0.08447 | 0.0828 |
| `B_NoGate_VerVote` | 61,729.2 | 0.8519 | 0.06399 | 0.05206 | 0.06621 | 0.0831 |
| `C_VerGate_NoVote` | 79,194.2 | 0.8369 | 0.06454 | 0.05003 | 0.07766 | 0.0365 |
| `D_VerGate_VerVote` | 79,194.2 | 0.8549 | 0.06183 | 0.05039 | 0.05907 | 0.0365 |

#### 验证信号：`Dual_zs_adapt`
| 格子 (Gate × Vote) | Avg Tok | Acc | AURC | E-AURC | Risk@80% | FC-ESR |
|---|---:|---:|---:|---:|---:|---:|
| `A_NoGate_NoVote` | 61,729.2 | 0.8348 | 0.08904 | 0.07416 | 0.08447 | 0.0828 |
| `B_NoGate_VerVote` | 61,729.2 | 0.8550 | 0.05386 | 0.04242 | 0.07559 | 0.0828 |
| `C_VerGate_NoVote` | 69,122.5 | 0.8360 | 0.07752 | 0.06286 | 0.08082 | 0.0715 |
| `D_VerGate_VerVote` | 69,122.5 | 0.8578 | 0.05253 | 0.04153 | 0.07205 | 0.0715 |

#### 验证信号：`Tri_View`
| 格子 (Gate × Vote) | Avg Tok | Acc | AURC | E-AURC | Risk@80% | FC-ESR |
|---|---:|---:|---:|---:|---:|---:|
| `A_NoGate_NoVote` | 61,729.2 | 0.8348 | 0.08904 | 0.07416 | 0.08447 | 0.0828 |
| `B_NoGate_VerVote` | 61,729.2 | 0.8572 | 0.05632 | 0.04523 | 0.07447 | 0.0828 |
| `C_VerGate_NoVote` | 71,430.2 | 0.8365 | 0.07291 | 0.05834 | 0.07861 | 0.0617 |
| `D_VerGate_VerVote` | 71,430.2 | 0.8596 | 0.05425 | 0.04354 | 0.06789 | 0.0617 |

### frozen200 · 2×2 消融（控制生成器池与验证信号）

#### 验证信号：`p_adapt`
| 格子 (Gate × Vote) | Avg Tok | Acc | AURC | E-AURC | Risk@80% | FC-ESR |
|---|---:|---:|---:|---:|---:|---:|
| `A_NoGate_NoVote` | 41,124.3 | 0.9437 | 0.01613 | 0.01437 | 0.01436 | 0.0169 |
| `B_NoGate_VerVote` | 41,124.3 | 0.9472 | 0.00618 | 0.00462 | 0.01081 | 0.0169 |
| `C_VerGate_NoVote` | 41,634.4 | 0.9437 | 0.01373 | 0.01197 | 0.01179 | 0.0153 |
| `D_VerGate_VerVote` | 41,634.4 | 0.9472 | 0.00610 | 0.00455 | 0.01081 | 0.0153 |

#### 验证信号：`Dual_zs_adapt`
| 格子 (Gate × Vote) | Avg Tok | Acc | AURC | E-AURC | Risk@80% | FC-ESR |
|---|---:|---:|---:|---:|---:|---:|
| `A_NoGate_NoVote` | 41,124.3 | 0.9437 | 0.01613 | 0.01437 | 0.01436 | 0.0169 |
| `B_NoGate_VerVote` | 41,124.3 | 0.9522 | 0.00529 | 0.00401 | 0.00937 | 0.0169 |
| `C_VerGate_NoVote` | 41,166.1 | 0.9437 | 0.01613 | 0.01437 | 0.01436 | 0.0169 |
| `D_VerGate_VerVote` | 41,166.1 | 0.9522 | 0.00528 | 0.00400 | 0.00931 | 0.0169 |

#### 验证信号：`Tri_View`
| 格子 (Gate × Vote) | Avg Tok | Acc | AURC | E-AURC | Risk@80% | FC-ESR |
|---|---:|---:|---:|---:|---:|---:|
| `A_NoGate_NoVote` | 41,124.3 | 0.9437 | 0.01613 | 0.01437 | 0.01436 | 0.0169 |
| `B_NoGate_VerVote` | 41,124.3 | 0.9422 | 0.00524 | 0.00339 | 0.00500 | 0.0169 |
| `C_VerGate_NoVote` | 41,580.6 | 0.9437 | 0.01615 | 0.01439 | 0.01439 | 0.0169 |
| `D_VerGate_VerVote` | 41,580.6 | 0.9422 | 0.00522 | 0.00337 | 0.00494 | 0.0169 |

### PACT-Lite 开发集（Hard-201）选型与 7 组配置汇总

| 数据集 | 候选方案 | Avg Tok | Acc | AURC | E-AURC | Risk@80% |
|---|---|---:|---:|---:|---:|---:|
| `Hard-201` | `PACT_1Pass_p_adapt_TPCS` | 79,194.2 | 0.8549 | 0.06183 | 0.05039 | 0.05907 |
| `Hard-201` | `PACT_1Pass_p_adapt_Kvalid` | 79,194.2 | 0.8549 | 0.06170 | 0.05026 | 0.05907 |
| `Hard-201` | `PACT_Dual_TPCS` | 69,122.5 | 0.8578 | 0.05253 | 0.04153 | 0.07205 |
| `Hard-201` | `PACT_Dual_Kvalid` | 69,122.5 | 0.8578 | 0.05230 | 0.04130 | 0.07137 |
| `Hard-201` | `PACT_TriView_TPCS` | 71,430.2 | 0.8596 | 0.05425 | 0.04354 | 0.06789 |
| `BeyondAIME-100` | `PACT_1Pass_p_adapt_TPCS` | 68,428.8 | 0.8561 | 0.04069 | 0.02906 | 0.05887 |
| `BeyondAIME-100` | `PACT_1Pass_p_adapt_Kvalid` | 68,428.8 | 0.8561 | 0.04047 | 0.02885 | 0.05700 |
| `BeyondAIME-100` | `PACT_Dual_TPCS` | 64,476.8 | 0.8531 | 0.04484 | 0.03271 | 0.07875 |
| `BeyondAIME-100` | `PACT_Dual_Kvalid` | 64,476.8 | 0.8531 | 0.04455 | 0.03242 | 0.07812 |
| `BeyondAIME-100` | `PACT_TriView_TPCS` | 66,742.1 | 0.8566 | 0.04447 | 0.03293 | 0.06987 |
| `frozen200` | `PACT_1Pass_p_adapt_TPCS` | 41,634.4 | 0.9472 | 0.00610 | 0.00455 | 0.01081 |
| `frozen200` | `PACT_1Pass_p_adapt_Kvalid` | 41,634.4 | 0.9472 | 0.00573 | 0.00418 | 0.01025 |
| `frozen200` | `PACT_Dual_TPCS` | 41,166.1 | 0.9522 | 0.00528 | 0.00400 | 0.00931 |
| `frozen200` | `PACT_Dual_Kvalid` | 41,166.1 | 0.9522 | 0.00487 | 0.00359 | 0.00775 |
| `frozen200` | `PACT_TriView_TPCS` | 41,580.6 | 0.9422 | 0.00522 | 0.00337 | 0.00494 |
| `DS_GLM_frozen200` | `PACT_1Pass_p_adapt_TPCS` | 32,351.9 | 0.9341 | 0.00480 | 0.00241 | 0.00031 |
| `DS_GLM_frozen200` | `PACT_1Pass_p_adapt_Kvalid` | 32,351.9 | 0.9341 | 0.00378 | 0.00140 | 0.00006 |
| `DS_GLM_frozen200` | `PACT_Dual_TPCS` | 32,351.1 | 0.9390 | 0.00521 | 0.00316 | 0.00550 |
| `DS_GLM_frozen200` | `PACT_Dual_Kvalid` | 32,351.1 | 0.9390 | 0.00463 | 0.00258 | 0.01000 |
| `DS_GLM_frozen200` | `PACT_TriView_TPCS` | 32,389.5 | 0.9341 | 0.00589 | 0.00350 | 0.00600 |
| `fresh2025` | `PACT_1Pass_p_adapt_TPCS` | 39,235.6 | 0.9833 | 0.00039 | 0.00011 | 0.00000 |
| `fresh2025` | `PACT_1Pass_p_adapt_Kvalid` | 39,235.6 | 0.9833 | 0.00031 | 0.00003 | 0.00000 |
| `fresh2025` | `PACT_Dual_TPCS` | 42,020.1 | 0.9833 | 0.00126 | 0.00098 | 0.00271 |
| `fresh2025` | `PACT_Dual_Kvalid` | 42,020.1 | 0.9833 | 0.00107 | 0.00079 | 0.00250 |
| `fresh2025` | `PACT_TriView_TPCS` | 42,820.6 | 0.9833 | 0.00120 | 0.00092 | 0.00271 |
| `GPQA-Diamond` | `PACT_1Pass_p_adapt_TPCS` | 80,964.6 | 0.9199 | 0.02828 | 0.02479 | 0.03241 |
| `GPQA-Diamond` | `PACT_1Pass_p_adapt_Kvalid` | 80,964.6 | 0.9199 | 0.03002 | 0.02653 | 0.03873 |
| `GPQA-Diamond` | `PACT_Dual_TPCS` | 68,850.3 | 0.9106 | 0.02454 | 0.02019 | 0.03551 |
| `GPQA-Diamond` | `PACT_Dual_Kvalid` | 68,850.3 | 0.9106 | 0.02664 | 0.02229 | 0.04241 |
| `GPQA-Diamond` | `PACT_TriView_TPCS` | 66,696.1 | 0.9106 | 0.02792 | 0.02357 | 0.03918 |
| `Llama_frozen200` | `PACT_1Pass_p_adapt_TPCS` | 47,125.6 | 0.9422 | 0.00429 | 0.00244 | 0.00344 |
| `Llama_frozen200` | `PACT_1Pass_p_adapt_Kvalid` | 47,125.6 | 0.9422 | 0.00414 | 0.00229 | 0.00328 |
| `Llama_frozen200` | `PACT_Dual_TPCS` | 48,302.1 | 0.9421 | 0.00595 | 0.00410 | 0.00719 |
| `Llama_frozen200` | `PACT_Dual_Kvalid` | 48,302.1 | 0.9421 | 0.00554 | 0.00368 | 0.00688 |
| `Llama_frozen200` | `PACT_TriView_TPCS` | 48,174.4 | 0.9422 | 0.00548 | 0.00363 | 0.00575 |

### Tier-Conditioned 后校准（Hard-201 拟合 → frozen200 零调参迁移）

| 方案 | 校准模式 | AURC | E-AURC | Risk@80% | ECE | Brier |
|---|---|---:|---:|---:|---:|---:|
| `PACT_1Pass_p_adapt_TPCS` | `raw` | 0.00610 | 0.00455 | 0.01081 | 0.06511 | 0.04119 |
| `PACT_1Pass_p_adapt_TPCS` | `global_platt_transfer` | 0.00610 | 0.00455 | 0.01081 | 0.03063 | 0.03338 |
| `PACT_1Pass_p_adapt_TPCS` | `tier_conditioned_platt_transfer` | 0.00618 | 0.00463 | 0.01069 | 0.04739 | 0.03392 |
| `PACT_Dual_TPCS` | `raw` | 0.00528 | 0.00400 | 0.00931 | 0.07915 | 0.04258 |
| `PACT_Dual_TPCS` | `global_platt_transfer` | 0.00528 | 0.00400 | 0.00931 | 0.03462 | 0.03106 |
| `PACT_Dual_TPCS` | `tier_conditioned_platt_transfer` | 0.00533 | 0.00405 | 0.00900 | 0.03485 | 0.03069 |
| `PACT_TriView_TPCS` | `raw` | 0.00522 | 0.00337 | 0.00494 | 0.15690 | 0.06000 |
| `PACT_TriView_TPCS` | `global_platt_transfer` | 0.00522 | 0.00337 | 0.00494 | 0.03859 | 0.03551 |
| `PACT_TriView_TPCS` | `tier_conditioned_platt_transfer` | 0.00524 | 0.00339 | 0.00481 | 0.03346 | 0.03603 |

---

## Module 4 (WP-9)：ReasonFlux-PRM-1.5B & 7B 同轨迹同硬件实测对照

- **同硬件延迟基准**：`{"gpu_name": "NVIDIA GeForce RTX 4080 SUPER", "dtype": "bfloat16", "attn_impl": "sdpa", "max_len": 4096, "rf7b_64": {"n": 64, "mean_ms": 68.19}, "rf7b_frozen200": {"n": 1563, "mean_ms": 101.88}, "rf7b_hard201": {"n": 1599, "mean_ms": 177.6}, "rf15b_64": {"n": 64, "mean_ms": 23.72}, "rf15b_frozen200": {"n": 1563, "mean_ms": 26.79}, "rf15b_hard201": {"n": 1599, "mean_ms": 43.43}, "qwen7b_64": {"n": 64, "mean_ms": 69.46}}`

### frozen200

#### 单轨迹判别与延迟
| 验证器 | N | AUROC | ECE | Brier | Mean Latency (ms) |
|---|---:|---:|---:|---:|---:|
| `RF_1.5B_last` | 1563 | 0.6799 | 0.23305 | 0.12473 | 26.79 |
| `RF_1.5B_mean` | 1563 | 0.6799 | 0.23305 | 0.12473 | 26.79 |
| `RF_7B_last` | 1563 | 0.644 | 0.05965 | 0.06205 | 101.88 |
| `RF_7B_mean` | 1563 | 0.6723 | 0.03278 | 0.05825 | 101.88 |
| `Qwen7B_p_zs` | 1563 | 0.6532 | 0.09021 | 0.08866 | None |
| `Qwen7B_p_adapt` | 1563 | 0.8303 | 0.01713 | 0.04679 | None |
| `PACT_Dual` | 1563 | 0.8081 | 0.01893 | 0.05568 | None |
| `PACT_TriView` | 1563 | 0.7665 | 0.11052 | 0.06698 | None |

#### 接入 PACT 路由器端到端对比
| 验证器 | Avg K | Avg Tok | Acc | AURC | E-AURC | Risk@80% |
|---|---:|---:|---:|---:|---:|---:|
| `RF_1.5B_last` | 3.11 | 48,430.7 | 0.9472 | 0.00755 | 0.00599 | 0.01581 |
| `RF_1.5B_mean` | 3.11 | 48,430.7 | 0.9472 | 0.00755 | 0.00599 | 0.01581 |
| `RF_7B_last` | 2.55 | 41,137.1 | 0.9522 | 0.00981 | 0.00853 | 0.01256 |
| `RF_7B_mean` | 2.55 | 41,151.7 | 0.9522 | 0.00829 | 0.00701 | 0.00712 |
| `Qwen7B_p_zs` | 2.81 | 43,945.6 | 0.9521 | 0.00964 | 0.00835 | 0.01212 |
| `Qwen7B_p_adapt` | 2.56 | 41,634.4 | 0.9472 | 0.00610 | 0.00455 | 0.01081 |
| `PACT_Dual` | 2.55 | 41,166.1 | 0.9522 | 0.00528 | 0.00400 | 0.00931 |
| `PACT_TriView` | 2.57 | 41,580.6 | 0.9422 | 0.00522 | 0.00337 | 0.00494 |

### Hard-201

#### 单轨迹判别与延迟
| 验证器 | N | AUROC | ECE | Brier | Mean Latency (ms) |
|---|---:|---:|---:|---:|---:|
| `RF_1.5B_last` | 1599 | 0.6873 | 0.19438 | 0.18134 | 43.43 |
| `RF_1.5B_mean` | 1599 | 0.6873 | 0.19438 | 0.18134 | 43.43 |
| `RF_7B_last` | 1599 | 0.6158 | 0.17921 | 0.19092 | 177.6 |
| `RF_7B_mean` | 1599 | 0.5539 | 0.15677 | 0.18590 | 177.6 |
| `Qwen7B_p_zs` | 1599 | 0.6107 | 0.17236 | 0.19757 | None |
| `Qwen7B_p_adapt` | 1599 | 0.8125 | 0.10265 | 0.14145 | None |
| `PACT_Dual` | 1599 | 0.7839 | 0.05480 | 0.13516 | None |
| `PACT_TriView` | 1599 | 0.7792 | 0.10158 | 0.13608 | None |

#### 接入 PACT 路由器端到端对比
| 验证器 | Avg K | Avg Tok | Acc | AURC | E-AURC | Risk@80% |
|---|---:|---:|---:|---:|---:|---:|
| `RF_1.5B_last` | 3.77 | 77,871.2 | 0.8629 | 0.06893 | 0.05872 | 0.07733 |
| `RF_1.5B_mean` | 3.77 | 77,871.2 | 0.8629 | 0.06893 | 0.05872 | 0.07733 |
| `RF_7B_last` | 3.00 | 62,242.2 | 0.8393 | 0.07218 | 0.05810 | 0.08398 |
| `RF_7B_mean` | 2.99 | 62,169.2 | 0.8393 | 0.08951 | 0.07543 | 0.08484 |
| `Qwen7B_p_zs` | 3.39 | 69,172.9 | 0.8444 | 0.07513 | 0.06195 | 0.08901 |
| `Qwen7B_p_adapt` | 3.77 | 79,194.2 | 0.8549 | 0.06183 | 0.05039 | 0.05907 |
| `PACT_Dual` | 3.28 | 69,122.5 | 0.8578 | 0.05253 | 0.04153 | 0.07205 |
| `PACT_TriView` | 3.36 | 71,430.2 | 0.8596 | 0.05425 | 0.04354 | 0.06789 |
