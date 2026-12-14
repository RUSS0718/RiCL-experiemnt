# WP-17 Round 0 · 共用基础重建与三组核心对照逐题核对报告

- **耗时**：`6.9s` · **无重叠基础源池**：`1109` 题（`1109` 独立 GID，`0` 跨池重复）
- **可用未测资源**：`B1_New140` 剩余未在线测试 `104` 题；本地 `Omni-MATH` 干净去重余量 `2905` 题

## 1. 数据来源清单

| 队列 | 角色 | 题数 | 唯一 GID | 指纹数 | 可用评分器 | 只读保护 |
| :--- | :--- | ---: | ---: | ---: | :--- | :---: |
| `Hard-201` | `diagnostic_round1_only` | 201 | 201 | 201 | Dual, Dual_zs_adapt, RF_1.5B_last, RF_7B_last, RF_7B_mean, Tri_View, p_adapt, p_stat, p_zs | 否 |
| `frozen200` | `diagnostic_round1_only` | 200 | 200 | 200 | Dual, Dual_zs_adapt, OnePass_S2B_Tri, RF_1.5B_last, RF_7B_last, RF_7B_mean, Tri_View, p_adapt, p_stat, p_zs | 是 |
| `GPQA-Diamond` | `diagnostic_round1_only` | 198 | 198 | 198 | Dual, Dual_zs_adapt, OnePass_S2B_Tri, Tri_View, p_adapt, p_stat, p_zs | 否 |
| `fresh2025` | `diagnostic_round1_only` | 60 | 60 | 60 | Dual, Dual_zs_adapt, OnePass_S2B_Tri, Tri_View, p_adapt, p_stat, p_zs | 否 |
| `BlindDeepMath-100` | `diagnostic_round1_only` | 100 | 100 | 100 | Dual, Dual_zs_adapt, RF_1.5B_last, RF_7B_last, RF_7B_mean, p_adapt, p_zs | 否 |
| `Blind2026-90` | `diagnostic_round1_only` | 90 | 90 | 90 | Dual, Dual_zs_adapt, RF_1.5B_last, RF_7B_last, RF_7B_mean, p_adapt, p_zs | 否 |
| `P1_Blind120` | `diagnostic_round1_only` | 120 | 120 | 120 | p_adapt, p_zs | 否 |
| `B1_New140` | `diagnostic_round1_only` | 140 | 140 | 140 | p_adapt | 否 |

## 2. 对照 1 · `Exact-Stop` vs `VoteLock` (`2→4→6→8`, `τ=0.6368`, `m=1.0`)

| 队列 | 题数 | 终层作答 (`n/N`) | `VoteLock` 节省 | `Exact-Stop` 节省 | 净节省差 (`pp`) | 提前拒省 (`pp`) | 延迟等过门 (`pp`) | 决策失配 |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Hard-201` | 201 | 116/201 (57.7%) | 16.03% | 25.72% | **+9.69** | +18.36 | -8.67 | 0 |
| `frozen200` | 200 | 175/200 (87.5%) | 18.30% | 22.96% | **+4.65** | +13.16 | -8.51 | 0 |
| `GPQA-Diamond` | 198 | 22/198 (11.1%) | 11.14% | 43.74% | **+32.60** | +33.69 | -1.09 | 0 |
| `fresh2025` | 60 | 52/60 (86.7%) | 24.46% | 10.89% | **-13.57** | +2.10 | -15.67 | 0 |
| `BlindDeepMath-100` | 100 | 40/100 (40.0%) | 13.52% | 34.39% | **+20.88** | +26.74 | -5.86 | 0 |
| `Blind2026-90` | 90 | 42/90 (46.7%) | 19.63% | 20.39% | **+0.76** | +12.27 | -11.50 | 0 |
| `P1_Blind120` | 120 | 74/120 (61.7%) | 15.96% | 30.79% | **+14.83** | +21.45 | -6.61 | 0 |
| `B1_New140` | 140 | 111/140 (79.3%) | 18.71% | 22.74% | **+4.03** | +14.46 | -10.43 | 0 |
| `Pooled-Math-911` | 911 | 610/911 (67.0%) | 17.51% | 24.93% | **+7.42** | +16.47 | -9.05 | 0 |

## 3. 对照 2 · `Pooled-Math-911` (`2→4→8`, `α=0.10`, 联合 `M=80`, `455/456`)

- **`Full-PACT`** (`τ=0.625983`): C100 = **`70.18`** (`320/456` 正确, `337` 接受, 风险 `5.04%`, tok `61,792.7` ≤ `0.65×` 上限 `73,384.9`)
- **`0.65×` 筛选 `Exact-Stop`**: C100 = **`51.54`** (`235/456` 正确, `242` 接受, 评测 tok `80,059.7` > 上限超支) -> `ΔC100` = **`+18.64`**
- **事后等成本上凹前沿** (`Exact_K4->Exact_K6`): 参考 C100 = `72.72` -> `Full-PACT − Hull` = **`-2.55`**

## 4. 对照 3 · `B3 v3` 在线五臂并发逐块复核 (`36` 题 × `5` 臂 = `180` 行)

- **`Full-PACT` 计费总 token**：`1,621,507` vs `Fixed-K8` `3,329,779` (**省 `51.30%`**)
- **并发 `C=4`**（18 题）：`Full-PACT` `24.34` vs `K8` `15.21` 题/h (**`+60.05%`**)
- **并发 `C=8`**（18 题）：`Full-PACT` `23.34` vs `K8` `26.94` 题/h (**`-13.36%`**)
