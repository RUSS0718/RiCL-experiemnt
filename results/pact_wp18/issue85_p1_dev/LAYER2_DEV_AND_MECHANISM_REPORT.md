# Layer 2 (`P1.1–P1.2`, `M1–M4`, `P1.5`) DevMath-711 复现与机制报告

- **Git HEAD**：`fdd6874226e90f6f564b214996fcd9eb3f5a22c7` · **UTC**：`2026-12-15T04:46:55.583996+00:00`
- **DevMath-711**：`711` 题 / `711` 独立 GID / `or_conflict_clusters = 0`

## 一、`DevMath-711` 双口径 (`M=80` / `M=320`) 复现与原型归因

- 原型哈希匹配：`True`；`S` 容差 (`1e-11, 0.0` vs `1e-10, 1e-10`) 逐条差异数 = `0`；规范判分 vs OR 合并差异 = `{'Stable': 0, 'P': 0, 'K6': 0, 'ReASC_LTT': 0, 'F2R2_LTT': 0, 'F2R3_LTT': 0}`。

### `a0.15_cap0.65_m80`（逐次拆分差异总数 = `0`）

| 对比臂 | P0 可行轮 (/20) | P0 `Stable C100` | P0 对手 `C100` | P0 `ΔC100` | P0 `Tok比 (S/O)` | P0 胜场 | 原型 `ΔC100` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Stable` | 20 | `81.45` | `81.45` | `+0.00` | `1.0000` | 0 | +0.00 |
| `P` | 20 | `81.45` | `79.82` | `+1.63` | `1.0324` | 20 | +1.63 |
| `K2_then_Exact8` | 20 | `81.45` | `81.33` | `+0.11` | `0.9530` | 7 | +0.11 |
| `K6` | 20 | `81.45` | `80.51` | `+0.94` | `0.8197` | 15 | +0.94 |
| `ReASC_LTT` | 19 | `81.42` | `81.31` | `+0.10` | `0.8001` | 9 | +0.10 |
| `DualThr_LTT` | 20 | `81.45` | `77.36` | `+4.09` | `1.1631` | 20 | +4.09 |
| `K2_then_Exact6` | 20 | `81.45` | `80.28` | `+1.17` | `1.1140` | 18 | +1.17 |
| `K4` | 20 | `81.45` | `78.58` | `+2.86` | `1.0046` | 20 | +2.86 |
| `K8` | 18 | `81.41` | `41.40` | `+40.01` | `0.8433` | 18 | +40.01 |
| `ASC_LTT` | 0 | NA | NA | NA | NA | 0 | NA |
| `ESC_LTT` | 20 | `81.45` | `79.34` | `+2.11` | `1.0437` | 17 | +2.11 |
| `F2R2_LTT` | 20 | `81.45` | `76.29` | `+5.15` | `1.3157` | 20 | +5.15 |
| `F2R3_LTT` | 20 | `81.45` | `80.13` | `+1.32` | `0.8235` | 18 | +1.32 |
| `Random_K_mixture` | 20 | `81.45` | `79.71` | `+1.74` | `0.8362` | 19 | +1.74 |

### `a0.15_cap0.65_m320`（逐次拆分差异总数 = `0`）

| 对比臂 | P0 可行轮 (/20) | P0 `Stable C100` | P0 对手 `C100` | P0 `ΔC100` | P0 `Tok比 (S/O)` | P0 胜场 | 原型 `ΔC100` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Stable` | 20 | `80.24` | `80.24` | `+0.00` | `1.0000` | 0 | +0.00 |
| `P` | 20 | `80.24` | `79.25` | `+0.98` | `1.0472` | 15 | +0.98 |
| `K2_then_Exact8` | 20 | `80.24` | `79.86` | `+0.38` | `0.9674` | 8 | +0.38 |
| `K6` | 20 | `80.24` | `79.38` | `+0.86` | `0.8476` | 16 | +0.86 |
| `ReASC_LTT` | 19 | `80.19` | `80.04` | `+0.15` | `0.8267` | 10 | +0.15 |
| `DualThr_LTT` | 20 | `80.24` | `77.21` | `+3.03` | `1.1350` | 20 | +3.03 |
| `K2_then_Exact6` | 20 | `80.24` | `79.00` | `+1.24` | `1.1454` | 18 | +1.24 |
| `K4` | 20 | `80.24` | `77.32` | `+2.92` | `1.0372` | 20 | +2.92 |
| `K8` | 14 | `80.18` | `41.43` | `+38.74` | `0.8524` | 14 | +38.74 |
| `ASC_LTT` | 0 | NA | NA | NA | NA | 0 | NA |
| `ESC_LTT` | 19 | `80.26` | `77.00` | `+3.27` | `1.0744` | 16 | +3.27 |
| `F2R2_LTT` | 19 | `80.26` | `74.66` | `+5.60` | `1.3552` | 19 | +5.60 |
| `F2R3_LTT` | 20 | `80.24` | `78.95` | `+1.29` | `0.8501` | 16 | +1.29 |
| `Random_K_mixture` | 20 | `80.24` | `78.41` | `+1.83` | `0.8627` | 18 | +1.83 |

### `a0.1_cap0.65_m80`（逐次拆分差异总数 = `0`）

| 对比臂 | P0 可行轮 (/20) | P0 `Stable C100` | P0 对手 `C100` | P0 `ΔC100` | P0 `Tok比 (S/O)` | P0 胜场 | 原型 `ΔC100` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Stable` | 5 | `65.45` | `65.45` | `+0.00` | `1.0000` | 0 | +0.00 |
| `P` | 7 | `65.45` | `68.20` | `-2.75` | `1.0391` | 4 | -2.75 |
| `K2_then_Exact8` | 5 | `65.45` | `64.44` | `+1.02` | `1.0148` | 4 | +1.02 |
| `K6` | 10 | `65.45` | `70.11` | `-4.66` | `0.9058` | 4 | -4.66 |
| `ReASC_LTT` | 3 | `76.13` | `75.28` | `+0.85` | `0.8929` | 3 | +0.85 |
| `DualThr_LTT` | 3 | `76.13` | `72.57` | `+3.56` | `1.4925` | 3 | +3.56 |
| `K2_then_Exact6` | 9 | `65.45` | `66.07` | `-0.61` | `1.1418` | 4 | -0.61 |
| `K4` | 4 | `76.13` | `72.66` | `+3.47` | `1.1062` | 3 | +3.47 |
| `K8` | 3 | `58.80` | `36.98` | `+21.82` | `0.9057` | 2 | +21.82 |
| `ASC_LTT` | 0 | NA | NA | NA | NA | 0 | NA |
| `ESC_LTT` | 1 | `77.25` | `71.63` | `+5.62` | `1.1180` | 1 | +5.62 |
| `F2R2_LTT` | 2 | `76.97` | `64.33` | `+12.64` | `1.4037` | 2 | +12.64 |
| `F2R3_LTT` | 3 | `76.13` | `70.04` | `+6.09` | `0.9029` | 3 | +6.09 |
| `Random_K_mixture` | 4 | `75.64` | `70.22` | `+5.41` | `0.9970` | 4 | +5.41 |

### `a0.1_cap0.65_m320`（逐次拆分差异总数 = `0`）

| 对比臂 | P0 可行轮 (/20) | P0 `Stable C100` | P0 对手 `C100` | P0 `ΔC100` | P0 `Tok比 (S/O)` | P0 胜场 | 原型 `ΔC100` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Stable` | 1 | `76.12` | `76.12` | `+0.00` | `1.0000` | 0 | +0.00 |
| `P` | 3 | `76.12` | `75.84` | `+0.28` | `1.0557` | 1 | +0.28 |
| `K2_then_Exact8` | 2 | `76.12` | `75.00` | `+1.12` | `0.9820` | 1 | +1.12 |
| `K6` | 3 | `76.12` | `76.12` | `+0.00` | `0.8692` | 0 | +0.00 |
| `ReASC_LTT` | 2 | `76.12` | `75.84` | `+0.28` | `0.8785` | 1 | +0.28 |
| `DualThr_LTT` | 3 | `76.12` | `74.72` | `+1.40` | `1.1064` | 1 | +1.40 |
| `K2_then_Exact6` | 3 | `76.12` | `75.00` | `+1.12` | `1.1754` | 1 | +1.12 |
| `K4` | 1 | `76.12` | `71.91` | `+4.21` | `1.0698` | 1 | +4.21 |
| `K8` | 1 | `76.12` | `38.20` | `+37.92` | `0.9381` | 1 | +37.92 |
| `ASC_LTT` | 0 | NA | NA | NA | NA | 0 | NA |
| `ESC_LTT` | 1 | `76.12` | `68.26` | `+7.86` | `1.1324` | 1 | +7.86 |
| `F2R2_LTT` | 1 | `76.12` | `69.38` | `+6.74` | `1.4021` | 1 | +6.74 |
| `F2R3_LTT` | 1 | `76.12` | `73.60` | `+2.52` | `0.8850` | 1 | +2.52 |
| `Random_K_mixture` | 3 | `76.12` | `72.47` | `+3.65` | `0.8787` | 1 | +3.65 |

## 二、6-Fold 留一题源（LOSO）外推与 `p_zs` 敏感性

### LOSO `a0.15_cap0.65_m80`

| 臂 | 可行折 (/6) | 均值 `C100` | 均值 Risk% | Worst-Group `C100` | 失败分布 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Stable` | 6 | `85.32` | `9.762` | P1_Blind120 (`73.33`) | `{}` |
| `P` | 6 | `83.675` | `9.272` | P1_Blind120 (`72.50`) | `{}` |
| `K2_then_Exact8` | 6 | `85.672` | `9.635` | P1_Blind120 (`73.33`) | `{}` |
| `K6` | 5 | `86.14` | `9.226` | P1_Blind120 (`73.33`) | `{'BlindDeepMath-100': 'EVAL_OVER_BUDGET'}` |
| `ReASC_LTT` | 3 | `86.587` | `12.367` | P1_Blind120 (`73.33`) | `{'Hard-201': 'EVAL_OVER_BUDGET', 'BlindDeepMath-100': 'EVAL_OVER_BUDGET', 'Blind2026-90': 'EVAL_OVER_BUDGET'}` |
| `DualThr_LTT` | 5 | `82.874` | `10.158` | Hard-201 (`69.65`) | `{'BlindDeepMath-100': 'EVAL_OVER_BUDGET'}` |
| `F2R2_LTT` | 6 | `81.422` | `9.415` | BlindDeepMath-100 (`70.00`) | `{}` |
| `F2R3_LTT` | 4 | `90.025` | `4.832` | Hard-201 (`78.11`) | `{'BlindDeepMath-100': 'EVAL_OVER_BUDGET', 'P1_Blind120': 'EVAL_OVER_BUDGET'}` |
| `K4` | 6 | `83.372` | `9.56` | P1_Blind120 (`72.50`) | `{}` |
| `K8` | 4 | `27.325` | `3.92` | BlindDeepMath-100 (`7.00`) | `{'fresh2025': 'EVAL_OVER_BUDGET', 'B1_New140': 'EVAL_OVER_BUDGET'}` |
| `Random_K_mixture` | 6 | `83.767` | `9.568` | P1_Blind120 (`73.33`) | `{}` |

### LOSO `a0.15_cap0.65_m320`

| 臂 | 可行折 (/6) | 均值 `C100` | 均值 Risk% | Worst-Group `C100` | 失败分布 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Stable` | 6 | `84.738` | `8.805` | P1_Blind120 (`73.33`) | `{}` |
| `P` | 6 | `83.037` | `8.98` | P1_Blind120 (`71.67`) | `{}` |
| `K2_then_Exact8` | 6 | `84.635` | `8.778` | P1_Blind120 (`73.33`) | `{}` |
| `K6` | 5 | `85.72` | `8.754` | P1_Blind120 (`73.33`) | `{'BlindDeepMath-100': 'EVAL_OVER_BUDGET'}` |
| `ReASC_LTT` | 3 | `86.587` | `12.15` | P1_Blind120 (`73.33`) | `{'Hard-201': 'EVAL_OVER_BUDGET', 'BlindDeepMath-100': 'EVAL_OVER_BUDGET', 'Blind2026-90': 'EVAL_OVER_BUDGET'}` |
| `DualThr_LTT` | 5 | `83.206` | `7.802` | P1_Blind120 (`70.00`) | `{'BlindDeepMath-100': 'EVAL_OVER_BUDGET'}` |
| `F2R2_LTT` | 6 | `80.202` | `9.092` | BlindDeepMath-100 (`68.00`) | `{}` |
| `F2R3_LTT` | 4 | `88.29` | `4.75` | Hard-201 (`75.62`) | `{'BlindDeepMath-100': 'EVAL_OVER_BUDGET', 'P1_Blind120': 'EVAL_OVER_BUDGET'}` |
| `K4` | 6 | `82.79` | `9.21` | P1_Blind120 (`72.50`) | `{}` |
| `K8` | 4 | `27.325` | `3.92` | BlindDeepMath-100 (`7.00`) | `{'fresh2025': 'EVAL_OVER_BUDGET', 'B1_New140': 'EVAL_OVER_BUDGET'}` |
| `Random_K_mixture` | 6 | `83.268` | `9.027` | P1_Blind120 (`73.33`) | `{}` |

### LOSO `a0.1_cap0.65_m80`

| 臂 | 可行折 (/6) | 均值 `C100` | 均值 Risk% | Worst-Group `C100` | 失败分布 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Stable` | 4 | `81.278` | `7.898` | Hard-201 (`69.15`) | `{'BlindDeepMath-100': 'EVAL_OVER_BUDGET', 'Blind2026-90': 'EVAL_OVER_BUDGET'}` |
| `P` | 4 | `72.133` | `7.855` | Hard-201 (`51.74`) | `{'BlindDeepMath-100': 'EVAL_OVER_BUDGET', 'Blind2026-90': 'EVAL_OVER_BUDGET'}` |
| `K2_then_Exact8` | 4 | `80.235` | `7.762` | Hard-201 (`69.15`) | `{'BlindDeepMath-100': 'EVAL_OVER_BUDGET', 'Blind2026-90': 'EVAL_OVER_BUDGET'}` |
| `K6` | 5 | `64.59` | `6.726` | Blind2026-90 (`51.11`) | `{'fresh2025': 'EVAL_OVER_BUDGET'}` |
| `ReASC_LTT` | 3 | `84.21` | `8.9` | P1_Blind120 (`71.67`) | `{'Hard-201': 'EVAL_OVER_BUDGET', 'BlindDeepMath-100': 'EVAL_OVER_BUDGET', 'Blind2026-90': 'UNCERTIFIED_RISK'}` |
| `DualThr_LTT` | 5 | `70.73` | `5.732` | Hard-201 (`50.75`) | `{'BlindDeepMath-100': 'EVAL_OVER_BUDGET'}` |
| `F2R2_LTT` | 1 | `66.67` | `23.08` | P1_Blind120 (`66.67`) | `{'Hard-201': 'UNCERTIFIED_RISK', 'fresh2025': 'UNCERTIFIED_RISK', 'BlindDeepMath-100': 'UNCERTIFIED_RISK', 'Blind2026-90': 'UNCERTIFIED_RISK', 'B1_New140': 'UNCERTIFIED_RISK'}` |
| `F2R3_LTT` | 0 | `None` | `None` | NA | `{'Hard-201': 'UNCERTIFIED_RISK', 'fresh2025': 'UNCERTIFIED_RISK', 'BlindDeepMath-100': 'UNCERTIFIED_RISK', 'Blind2026-90': 'UNCERTIFIED_RISK', 'P1_Blind120': 'EVAL_OVER_BUDGET', 'B1_New140': 'UNCERTIFIED_RISK'}` |
| `K4` | 5 | `66.18` | `5.95` | Blind2026-90 (`47.78`) | `{'Hard-201': 'UNCERTIFIED_RISK'}` |
| `K8` | 3 | `23.167` | `4.413` | BlindDeepMath-100 (`7.00`) | `{'Hard-201': 'CAL_BUDGET_INFEASIBLE', 'fresh2025': 'CAL_BUDGET_INFEASIBLE', 'B1_New140': 'CAL_BUDGET_INFEASIBLE'}` |
| `Random_K_mixture` | 6 | `68.597` | `6.005` | Blind2026-90 (`51.11`) | `{}` |

### LOSO `a0.1_cap0.65_m320`

| 臂 | 可行折 (/6) | 均值 `C100` | 均值 Risk% | Worst-Group `C100` | 失败分布 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Stable` | 2 | `77.56` | `13.45` | P1_Blind120 (`70.83`) | `{'Hard-201': 'CAL_BUDGET_INFEASIBLE', 'fresh2025': 'CAL_BUDGET_INFEASIBLE', 'BlindDeepMath-100': 'CAL_BUDGET_INFEASIBLE', 'Blind2026-90': 'CAL_BUDGET_INFEASIBLE'}` |
| `P` | 3 | `55.597` | `8.607` | BlindDeepMath-100 (`25.00`) | `{'Hard-201': 'UNCERTIFIED_RISK', 'fresh2025': 'EVAL_OVER_BUDGET', 'Blind2026-90': 'EVAL_OVER_BUDGET'}` |
| `K2_then_Exact8` | 1 | `70.0` | `20.75` | P1_Blind120 (`70.00`) | `{'Hard-201': 'CAL_BUDGET_INFEASIBLE', 'fresh2025': 'CAL_BUDGET_INFEASIBLE', 'BlindDeepMath-100': 'CAL_BUDGET_INFEASIBLE', 'Blind2026-90': 'CAL_BUDGET_INFEASIBLE', 'B1_New140': 'CAL_BUDGET_INFEASIBLE'}` |
| `K6` | 4 | `53.485` | `6.217` | BlindDeepMath-100 (`39.00`) | `{'fresh2025': 'EVAL_OVER_BUDGET', 'B1_New140': 'EVAL_OVER_BUDGET'}` |
| `ReASC_LTT` | 1 | `70.83` | `20.56` | P1_Blind120 (`70.83`) | `{'Hard-201': 'UNCERTIFIED_RISK', 'fresh2025': 'UNCERTIFIED_RISK', 'BlindDeepMath-100': 'UNCERTIFIED_RISK', 'Blind2026-90': 'UNCERTIFIED_RISK', 'B1_New140': 'UNCERTIFIED_RISK'}` |
| `DualThr_LTT` | 2 | `50.915` | `10.1` | BlindDeepMath-100 (`36.00`) | `{'Hard-201': 'UNCERTIFIED_RISK', 'fresh2025': 'UNCERTIFIED_RISK', 'Blind2026-90': 'EVAL_OVER_BUDGET', 'B1_New140': 'UNCERTIFIED_RISK'}` |
| `F2R2_LTT` | 1 | `65.83` | `21.0` | P1_Blind120 (`65.83`) | `{'Hard-201': 'UNCERTIFIED_RISK', 'fresh2025': 'UNCERTIFIED_RISK', 'BlindDeepMath-100': 'UNCERTIFIED_RISK', 'Blind2026-90': 'UNCERTIFIED_RISK', 'B1_New140': 'UNCERTIFIED_RISK'}` |
| `F2R3_LTT` | 0 | `None` | `None` | NA | `{'Hard-201': 'UNCERTIFIED_RISK', 'fresh2025': 'UNCERTIFIED_RISK', 'BlindDeepMath-100': 'UNCERTIFIED_RISK', 'Blind2026-90': 'UNCERTIFIED_RISK', 'P1_Blind120': 'EVAL_OVER_BUDGET', 'B1_New140': 'UNCERTIFIED_RISK'}` |
| `K4` | 2 | `73.035` | `13.265` | P1_Blind120 (`67.50`) | `{'Hard-201': 'UNCERTIFIED_RISK', 'fresh2025': 'UNCERTIFIED_RISK', 'BlindDeepMath-100': 'UNCERTIFIED_RISK', 'Blind2026-90': 'UNCERTIFIED_RISK'}` |
| `K8` | 1 | `49.17` | `13.24` | P1_Blind120 (`49.17`) | `{'Hard-201': 'CAL_BUDGET_INFEASIBLE', 'fresh2025': 'CAL_BUDGET_INFEASIBLE', 'BlindDeepMath-100': 'CAL_BUDGET_INFEASIBLE', 'Blind2026-90': 'CAL_BUDGET_INFEASIBLE', 'B1_New140': 'CAL_BUDGET_INFEASIBLE'}` |
| `Random_K_mixture` | 4 | `68.802` | `5.915` | BlindDeepMath-100 (`42.00`) | `{'Hard-201': 'UNCERTIFIED_RISK', 'Blind2026-90': 'UNCERTIFIED_RISK'}` |

- **`p_zs` 敏感性**（覆盖 `5/6` 队列共 `571` 题；缺失 `wmaps['p_zs']` 队列：`['B1_New140']`）：见 [`loso_extrapolation.json`](loso_extrapolation.json)。

## 三、P1.2 结构消融、10% 失败归因与 P1.5 奇数层证书 (`Odd8`)

- **固定 `tP` 20 折对比 (`15%/0.65×/M=80`)**：`P={'c100': 79.8174, 'w100': 7.2472, 'risk_pct': 8.2582, 'mean_tok': 60034.2013}` · `S={'c100': 79.1994, 'w100': 6.3483, 'risk_pct': 7.3638, 'mean_tok': 65753.627}` · `S_lead_gap_only={'c100': 79.986, 'w100': 6.8118, 'risk_pct': 7.7961, 'mean_tok': 60863.7154}` · `S_denom_only={'c100': 79.1292, 'w100': 6.4747, 'risk_pct': 7.4958, 'mean_tok': 65498.2125}` · `S_het_k2_off={'c100': 79.1994, 'w100': 6.3483, 'risk_pct': 7.3638, 'mean_tok': 65753.627}`。
- **10% / `0.65×` 失败标签**：`M=80` = `{'Stable': {'UNCERTIFIED_RISK': 12, 'CAL_BUDGET_INFEASIBLE': 3}, 'P': {'UNCERTIFIED_RISK': 13}, 'K2_then_Exact8': {'UNCERTIFIED_RISK': 15}, 'K6': {'UNCERTIFIED_RISK': 10}, 'ReASC_LTT': {'UNCERTIFIED_RISK': 16, 'EVAL_OVER_BUDGET': 1}, 'F2R3_LTT': {'UNCERTIFIED_RISK': 17}, 'DualThr_LTT': {'UNCERTIFIED_RISK': 17}}`；`M=320` = `{'Stable': {'UNCERTIFIED_RISK': 17, 'CAL_BUDGET_INFEASIBLE': 2}, 'P': {'UNCERTIFIED_RISK': 17}, 'K2_then_Exact8': {'UNCERTIFIED_RISK': 17, 'CAL_BUDGET_INFEASIBLE': 1}, 'K6': {'UNCERTIFIED_RISK': 17}, 'ReASC_LTT': {'UNCERTIFIED_RISK': 18}, 'F2R3_LTT': {'UNCERTIFIED_RISK': 19}, 'DualThr_LTT': {'UNCERTIFIED_RISK': 17}}`。
- **P1.5 `Odd8` 全局校验**：输出三项失配 = `0`、认证早退总次数 = `3646`（早答 `354` / 早拒 `3292`）、节省调用 = `3646`；`15%/0.65×/M=80` `P` 校准点实测 token 节省 = `min 4.3982%` / `mean 5.7044%` / `max 7.8002%`。

## 四、M1–M4 因果机制与 H1 三环诊断

- **M1 四格分解 (`15%/0.65×/M=80`)**：`C100` 总差 `+1.629` = 固定门槛规则差 `-0.618` + 校准门槛释放差 `+2.247`；`W100` 固定门槛差 `-0.899`、净变化 `+0.239`。
- **M1 四格分解 (`15%/0.65×/M=320`)**：`C100` 总差 `+0.983` = 固定门槛规则差 `-0.646` + 校准门槛释放差 `+1.629`；`W100` 固定门槛差 `-0.786`、净变化 `+0.056`。
- **M2 固定 K4 反事实（有效领先者子群 `n=711`，`tau=0.40`）**：`ContinueThen_S - SubmitNow`: `ΔY=-8.58 pp`、`ΔW=-10.55 pp`、`Δtok=+38756.0`。
- **M3 `ActStop/ActFreeze/ActPrefix/ActGlobal` 与 J 边界**：`DevMath-711` 望远镜失配 = `0`、`tau=0.50` 不可达违例 = `0`；`in_J_n = 157`（`>=60`: `True`），`newly_added_keep_orig` 95% Wilson = `[79.01, 99.23]%`。
- **H1 三环总判**：Link 1 (`PASS`) · Link 2 (`PASS`) · Link 3 (`PASS`) · 全通 = **`True`**。
