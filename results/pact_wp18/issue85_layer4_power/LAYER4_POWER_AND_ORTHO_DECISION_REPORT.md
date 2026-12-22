# Layer 4 联合功效门禁 (`10,000` 次模拟) 与 `G1.1` 正交前沿决策报告

- **Git HEAD (Layer 3 已本地提交)**：`a549a44e8f5c8624a48617dd8b9b9760ad00a628` · **UTC**：`2026-12-15T06:40:33.868124+00:00`
- **执行口径**：严格 **0 API / 0 GPU**，全部读取已冻结缓存与 `DevMath-711` / 5-队列 `p_zs`。
- **Layer 3 严格匹配 `M=80/320` 修正后锚点**：`A = Stable`（配无损 `S_Odd8`）；`M=80` 与 `M=320` 榜首均为 `B = B2_DifficultyOnly`（非学习流式强基线均为 `K2_then_Exact8`）。

## 一、`G1.1` 探索性正交组合结果（`candidate_stage = G1.1_exploratory`）

> 声明：本节 `S_Odd8_DifficultyOnly` / `S_Odd8_SC` 等均标记为 `G1.1_exploratory`，开发集仅用于机制与前沿筛选，若晋升为主宣称须在全新盲测池上验证。

| 策略臂 | `p_adapt M=80` 可行 | `M=80 C100` | `M=80 Tok` | `M=320 C100` | `LOSO M=80` (/6) | `p_zs M=80` (/20) | `p_zs M=320` (/20) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Stable` | 20/20 | `81.45` | `61904` | `80.24` (20/20) | 6/6 (`85.32`) | 18/20 (`61.43`, `62539`) | 9/20 (`32.95`, `32529`) |
| `S_Odd8` | 20/20 | `81.45` | `59746` | `80.24` (20/20) | 6/6 (`85.32`) | 20/20 (`74.86`, `69944`) | 17/20 (`61.05`, `63703`) |
| `P` | 20/20 | `79.82` | `60034` | `79.26` (20/20) | 6/6 (`83.68`) | 18/20 (`66.19`, `58239`) | 13/20 (`45.68`, `42612`) |
| `K2_then_Exact8` | 20/20 | `81.33` | `65022` | `79.86` (20/20) | 6/6 (`85.67`) | 19/20 (`71.17`, `67546`) | 12/20 (`44.72`, `43075`) |
| `K6` | 20/20 | `80.51` | `75581` | `79.38` (20/20) | 5/6 (`71.78`) | 19/20 (`70.14`, `75792`) | 15/20 (`52.88`, `59453`) |
| `B2_DifficultyOnly` | 20/20 | `81.56` | `50799` | `80.53` (20/20) | 6/6 (`85.80`) | 19/20 (`74.07`, `51229`) | 13/20 (`47.74`, `39540`) |
| `B2_DifficultyOnly_Odd8_lossless` | 20/20 | `81.56` | `50058` | `80.53` (20/20) | 6/6 (`85.80`) | 20/20 (`77.01`, `54198`) | 18/20 (`65.93`, `59044`) |
| `S_Odd8_DifficultyOnly` | 20/20 | `81.53` | `51805` | `80.11` (20/20) | 6/6 (`85.89`) | 20/20 (`75.44`, `58300`) | 18/20 (`66.61`, `57480`) |
| `S+C` | 20/20 | `80.86` | `50635` | `80.03` (20/20) | 6/6 (`85.45`) | 19/20 (`72.13`, `57354`) | 16/20 (`58.29`, `50428`) |
| `SC_Odd8_lossless` | 20/20 | `80.86` | `49910` | `80.03` (20/20) | 6/6 (`85.45`) | 20/20 (`75.07`, `60257`) | 18/20 (`64.88`, `57627`) |
| `S_Odd8_SC` | 20/20 | `81.10` | `51322` | `79.83` (20/20) | 6/6 (`84.88`) | 20/20 (`75.00`, `58857`) | 18/20 (`64.93`, `57533`) |
| `S_Odd8_TruncOnly_K4` | 20/20 | `81.04` | `51741` | `79.85` (20/20) | 6/6 (`84.80`) | 20/20 (`72.59`, `64567`) | 17/20 (`58.39`, `59573`) |

### Out-of-Fold (OOF) 冻结策略一致性审计

- `p_adapt_m80::B2_DifficultyOnly`：OOF `C100=81.33` vs 20-Split `C100=81.56` (差 `-0.225 pp`) · Tok `57883` vs `50799`
- `p_adapt_m80::S_Odd8_DifficultyOnly`：OOF `C100=81.29` vs 20-Split `C100=81.53` (差 `-0.239 pp`) · Tok `54250` vs `51805`
- `p_adapt_m80::S+C`：OOF `C100=80.98` vs 20-Split `C100=80.86` (差 `+0.126 pp`) · Tok `56280` vs `50635`
- `p_adapt_m80::S_Odd8_SC`：OOF `C100=80.67` vs 20-Split `C100=81.10` (差 `-0.421 pp`) · Tok `54906` vs `51322`
- `p_adapt_m320::B2_DifficultyOnly`：OOF `C100=80.79` vs 20-Split `C100=80.53` (差 `+0.253 pp`) · Tok `58468` vs `51522`
- `p_adapt_m320::S_Odd8_DifficultyOnly`：OOF `C100=80.55` vs 20-Split `C100=80.11` (差 `+0.435 pp`) · Tok `58103` vs `51518`
- `p_adapt_m320::S+C`：OOF `C100=79.49` vs 20-Split `C100=80.03` (差 `-0.534 pp`) · Tok `51723` vs `50853`
- `p_adapt_m320::S_Odd8_SC`：OOF `C100=79.94` vs 20-Split `C100=79.83` (差 `+0.112 pp`) · Tok `56641` vs `50660`
- `p_zs_m80::B2_DifficultyOnly`：OOF `C100=68.16` vs 20-Split `C100=74.07` (差 `-5.909 pp`) · Tok `56087` vs `51229`
- `p_zs_m80::S_Odd8_DifficultyOnly`：OOF `C100=75.38` vs 20-Split `C100=75.44` (差 `-0.052 pp`) · Tok `63436` vs `58300`
- `p_zs_m80::S+C`：OOF `C100=71.91` vs 20-Split `C100=72.13` (差 `-0.227 pp`) · Tok `60452` vs `57354`
- `p_zs_m80::S_Odd8_SC`：OOF `C100=75.35` vs 20-Split `C100=75.00` (差 `+0.350 pp`) · Tok `62492` vs `58857`

## 二、Layer 4 `10,000` 次联合功效门禁汇总（`p_adapt`, 门禁：`>=90%` 可行且 `>=80%` 功效）

| 对比臂对 (`A vs B`) | 族类 | `M=80` `N>=400` 联合可行率 | `M=80` 均值差 `dC100` / `rho` | 最早过 `80% H_sup` `N` | 最早过 `80% Pareto 0.90x` `N` | 最早过 `80% Pareto 0.95x` `N` | 最早过 `80% Pareto <=1.0x(>0pp)` `N` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S_Odd8_vs_P` | F1_CoreMechanism | `86.0%` | `+2.23 pp` / `1.020x` | FAIL(>1000) | FAIL(>1000) | FAIL(>1000) | FAIL(>1000) |
| `S_Odd8_vs_K6` | F2_External | `87.8%` | `+1.02 pp` / `0.826x` | FAIL(>1000) | 800 | FAIL(>1000) | FAIL(>1000) |
| `S_Odd8_vs_F2R3_LTT` | F2_External | `74.1%` | `+2.61 pp` / `0.811x` | FAIL(>1000) | 800 | FAIL(>1000) | FAIL(>1000) |
| `S_Odd8_vs_ReASC_LTT` | F2_External | `54.0%` | `+0.26 pp` / `0.797x` | FAIL(>1000) | FAIL(>1000) | FAIL(>1000) | FAIL(>1000) |
| `S_Odd8_vs_NextSample_StreamMarginal_LTT` | F2_External | `84.8%` | `+1.78 pp` / `0.992x` | FAIL(>1000) | FAIL(>1000) | FAIL(>1000) | FAIL(>1000) |
| `S_Odd8_vs_K2_then_Exact8` | F3_StrongControl | `85.2%` | `+0.81 pp` / `0.940x` | FAIL(>1000) | FAIL(>1000) | FAIL(>1000) | FAIL(>1000) |
| `S_Odd8_vs_B2_DifficultyOnly_OOF` | F3_StrongControl | `84.0%` | `+0.52 pp` / `1.017x` | FAIL(>1000) | FAIL(>1000) | FAIL(>1000) | FAIL(>1000) |
| `S_Odd8_DifficultyOnly_OOF_vs_P` | F4_G1_1_Ortho | `86.0%` | `+2.36 pp` / `0.956x` | FAIL(>1000) | FAIL(>1000) | FAIL(>1000) | FAIL(>1000) |
| `S_Odd8_DifficultyOnly_OOF_vs_Stable` | F4_G1_1_Ortho | `84.1%` | `+0.39 pp` / `0.894x` | FAIL(>1000) | FAIL(>1000) | FAIL(>1000) | FAIL(>1000) |
| `S_Odd8_DifficultyOnly_OOF_vs_K2_then_Exact8` | F4_G1_1_Ortho | `85.5%` | `+0.81 pp` / `0.881x` | FAIL(>1000) | FAIL(>1000) | FAIL(>1000) | FAIL(>1000) |
| `S_Odd8_DifficultyOnly_OOF_vs_K6` | F4_G1_1_Ortho | `88.2%` | `+1.14 pp` / `0.777x` | FAIL(>1000) | FAIL(>1000) | FAIL(>1000) | FAIL(>1000) |
| `S_Odd8_DifficultyOnly_OOF_vs_F2R3_LTT` | F4_G1_1_Ortho | `73.8%` | `+2.71 pp` / `0.757x` | FAIL(>1000) | FAIL(>1000) | FAIL(>1000) | FAIL(>1000) |
| `S_Odd8_DifficultyOnly_OOF_vs_B2_DifficultyOnly_OOF` | F4_G1_1_Ortho | `84.0%` | `+0.49 pp` / `0.951x` | FAIL(>1000) | FAIL(>1000) | FAIL(>1000) | FAIL(>1000) |

### `M=320` 保守口径下通过任意功效门禁的对比臂

- `S_Odd8_vs_K6` (`M=320`)：`H_sup N=None` · `Pareto 0.90x N=1000` · `Pareto 0.95x N=None` · `Pareto <=1.0x(>0pp) N=None`
- `S_Odd8_vs_F2R3_LTT` (`M=320`)：`H_sup N=None` · `Pareto 0.90x N=1000` · `Pareto 0.95x N=None` · `Pareto <=1.0x(>0pp) N=None`
- `S_Odd8_DifficultyOnly_OOF_vs_K6` (`M=320`)：`H_sup N=None` · `Pareto 0.90x N=1000` · `Pareto 0.95x N=None` · `Pareto <=1.0x(>0pp) N=None`
- `S_Odd8_DifficultyOnly_OOF_vs_F2R3_LTT` (`M=320`)：`H_sup N=None` · `Pareto 0.90x N=1000` · `Pareto 0.95x N=None` · `Pareto <=1.0x(>0pp) N=None`

### `p_zs` 零样本敏感性功效摘要 (`M=80`, `N_total = 300 / 500 / 700`)

- `S_Odd8_vs_Stable_pzs`：N=300: feas=30.9%, H_sup=5.5%, P90=0.0%; N=500: feas=69.7%, H_sup=13.1%, P90=0.0%; N=700: feas=90.1%, H_sup=11.0%, P90=0.0%
- `S_Odd8_SC_OOF_vs_Stable_pzs`：N=300: feas=31.8%, H_sup=9.9%, P90=6.3%; N=500: feas=72.2%, H_sup=25.2%, P90=28.0%; N=700: feas=92.2%, H_sup=30.2%, P90=50.3%
- `S_Odd8_DifficultyOnly_OOF_vs_Stable_pzs`：N=300: feas=30.3%, H_sup=8.6%, P90=7.3%; N=500: feas=70.5%, H_sup=24.3%, P90=25.4%; N=700: feas=90.5%, H_sup=32.6%, P90=41.6%
- `S_Odd8_SC_OOF_vs_K2_then_Exact8_pzs`：N=300: feas=38.5%, H_sup=11.7%, P90=8.9%; N=500: feas=79.4%, H_sup=27.3%, P90=30.7%; N=700: feas=95.4%, H_sup=30.8%, P90=49.6%

## 三、图表产出

- [`fig5_orthogonal_frontier_g1_1.pdf`](figures/fig5_orthogonal_frontier_g1_1.pdf) / [`fig5_orthogonal_frontier_g1_1.png`](figures/fig5_orthogonal_frontier_g1_1.png)
- [`fig6_layer4_power_curves_10k.pdf`](figures/fig6_layer4_power_curves_10k.pdf) / [`fig6_layer4_power_curves_10k.png`](figures/fig6_layer4_power_curves_10k.png)
