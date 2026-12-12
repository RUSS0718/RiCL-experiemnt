# PACT · 赢家已定，但该不该答？选择性推理的精确停止与风险受控自适应采样

**拟定英文题目**　*Who Wins, and Should We Answer? Exact Stopping and Risk-Controlled Adaptive Sampling for LLM Reasoning*

2026-12-12 · `PACT v4 (WP-16)` · 确认性实验套件 [PACT_WP16_REPORT.md](../results/pact_wp16/PACT_WP16_REPORT.md) · [方法与证明](METHOD_ALIGNMENT_PACT.md) · [审计闭环与全表复核](PR80_AUDIT_PACT.md)

---

## 1. 核心科学问题与三大贡献

在大模型测试时扩展（Test-Time Scaling）与选择性推理（Selective Prediction）中，一个长期被混淆的基本事实是：**知道“哪个答案最终胜出”**（Winner Lock, $D_t$）与**知道“系统是否应该作答”**（Selective Decision Determination, $J_t$）在推理轨迹的不同深度发生解耦：
- 即使后续采样仍可能改写投票赢家，只要领先簇的可达总权重上界已经低于终层接受门槛（$W + r < T$），系统就可以在赢家未知时**无损提前拒答**（节省计算，$D_t=0, J_t=1$）。
- 反之，即使领跑答案已被完全锁定、绝无翻盘可能，系统仍可能尚未累积足够置信度越过选择性门槛，必须继续采样等待确认（增加等待代价，$D_t=1, J_t=0$）。

围绕这一解耦机制，本文构建了从确定性路径理论、对称风险-预算相图到跨域可部署预测与真机五臂并发实测的完整研究体系（经 WP-16 全量 8 源池 **1,109 题零重叠**审计、`wp16_protocol_lock.json` 预锁定与 74 项离线测试验证）：

1. **终层选择性决策的逐路径精确停止与带符号成本分解（Exact Stopping & Signed Cost Decomposition）**：在有界前缀稳定评分与确定性规范答案映射下，推导并验证了保留终层服务输出**逐题逐路径完全一致**的最早停止规则（`Theorem 1` + `Corollary 1d`）。跨 **10 组异构 / 11 组同构及 200 次顺序重排共 110,240 组（路径, 阈值）检验中决策失配严格为 `0`（`0.0000%`）**；在 `Pooled-Math-911` 与 `GPQA-Diamond` 上（`2→4→6→8`, $\tau=0.6368$）分别直接节省 **`24.93%`**（95% CI `[22.66%, 27.00%]`, `+16.47 / -9.05` pp）与 **`43.74%`**（`[41.40%, 45.59%]`, `+33.69 / -1.09` pp）生成 token，计入 RTX 4080S 真实 PRM 验证延迟（`187.5 ms/trace`）后相对未验证 `Maj@K8` 仍保留 **`22.57%–43.61%`** 净成本优势；而在 `fresh2025` 等高等待域测得 `-13.31%` 的负净节省，直接证伪了“选择门必然比投票锁更早停”的直觉假设。此外，`Proposition 2` 精确刻画了早期自适应作答与早拒成本可加性的充要条件（`2→4→8, m=1.0` 下 0 违背；`m=0.5` 反例实证）。
2. **对称风险认证下的自由计算 vs. 预算受限相图与三轴功效分解**：在严格预锁定的对称联合校准协议（`WP-16-v1`, 联合 `M=80` Bonferroni、`Bonf_Fixed40` 无泄漏固定网格、无证双方零成本回退）下，清晰划定了两类部署相态：
   - **无预算约束 / 精度优先相态**：同决策 `Exact-Stop` 是极强的可部署参考基准（`Pooled-Math-911::248`, 455 cal / 456 eval, $\alpha=0.10$ 达到 `77.63` vs `Full-PACT` `70.18` C100，风险 `4.58%` vs `5.04%`）；在 $\alpha=0.15/0.20$，允许自适应早答的 `Full-PACT` 以更少 **`54%–63%`** 的 token 追平至 `0.66–0.88` C100 内（`82.24 vs 83.11`, $p=0.1264$）。
   - **固定预算受限相态（`0.55x–0.85x Full`）**：自适应早答的边际增益显著兑现。在 `0.65x Full` 预算上限下（$\alpha=0.10/0.12/0.15$），`Full-PACT` 均严格落在预算内，相对对称认证的 `Exact-Stop` 分别多答对 **`+18.64 / +27.41 / +30.70` 题/百题（$p<0.001$）**。
   - **现代自适应停止器统一 LTT 头对头与预算受限评测**：在无预算上限的科学推理 `GPQA-Diamond`（$\alpha=0.10/0.15$）下，`Full-PACT`（`72.73 / 89.90` C100）与 `Exact-Stop`（`71.72 / 84.85`）全面领先统一接入 LTT 风险门的 `ESC_LTT`（`0.00 / 70.71`）、`ASC_LTT`（`56.57 / 82.83`）、`ReASC_LTT`（`71.72 / 84.85`）与 `DualThr_LTT`（`0.00 / 77.78`）；在跨验证器 `RF_7B / RF_1.5B`（$\alpha=0.10$）上，`ESC_LTT` 与 `ReASC_LTT` 均发生认证崩塌（`0.00`），而 `Exact-Stop`（`87.00 / 85.00`）与 `Full-PACT`（`85.00 / 70.00`）保持稳健可用。进一步施加 **`0.55x–0.85x Full` 显式预算上限**时（[PACT_WP16_MODERN_BUDGET_QUEUE_REPORT.md](../results/pact_wp16/PACT_WP16_MODERN_BUDGET_QUEUE_REPORT.md)），`DualThr_LTT`（`73.68 OK`）与 `ReASC_LTT`（`77.41 OK`）仅在同域纯数学严格档占优，而**一旦进入跨任务、换验证器或同构迁移，`Full_PACT` 是唯一全面可行并领先的策略**（`GPQA @ 0.15` 全档 `89.90 OK` vs `DualThr_LTT 71.72–77.78 OK` 与 `ReASC_LTT 0.00`；`RF_7B @ 0.10, 0.65x` 为 `85.00 OK` vs `ReASC_LTT 0.00`；`Homo DS @ 0.65x` 为 `68.20 / 75.22 OK` vs `ReASC/ASC/ESC 0.00`）。正交机制实验进一步将一维收缩的收益拆解为**门槛形状效应**（`Shrink_m1` vs `NoShrink_m0` 在 $\alpha=0.08/0.10$ 提升 `+23.91 / +25.66` C100）、**多重检验惩罚效应**（同 40 点从 $\delta/40$ 收紧至 $\delta/220$ 使 $\alpha=0.08$ 从 `63.16` 跌至 `0.00`）与**协议恢复效应**（`Dev_FixedStart_FST` 与 `Split_FST_Fixed40` 将 $\alpha=0.08$ 恢复至 `74.56 / 70.18`）。
3. **跨拓扑成本预测与三选一部署决策规则（`P2-A` & `P2-B`）**：只使用新域 `K<=4` 前缀观测，`Decomp_LODO_Calib` 对未见检查点 `2→4→6→8` 符号成本差 `(C_V - C_S)/C_full` 取得所有对比基线中最低的留一域绝对误差（**MAE `7.85 pp`** vs `Agreement_Only` `9.52 pp`、`Source_Domain_Mean` `9.83 pp`、`Direct_Pilot_248Mean` `10.47 pp`、`Analytic_Decomp` `13.99 pp`），且准确区分正负极端相态（`GPQA @ 0.6368` 预测 `+32.01%` vs 实测 `+32.50%`；`fresh2025` 预测负向 `-0.68%` vs 实测 `-13.31%`）。在 **378 个留一域（LODO）三选一部署情景**（`Fixed_Full` vs `Exact_Stop` vs `Full_PACT`）中，仅靠 3 个物理对齐特征的双头结构选择器 `PACT_StructuredSelector` 将可行百题后悔值压低至 **`0.71 pp`**（平均可行百题答对数 `69.59`，严格风险超标率 `0.00%`），大幅击败 `Always_Exact_Stop`（`46.95 pp` 后悔）与 `Always_Fixed_Full`（`44.04 pp` 后悔）；结合 `30` 题经验预试 `Direct_Pilot_Winner`（`0.49 pp` 后悔，`67.72%` 最优匹配），形成可直接落地的部署决策准则。

---

## 2. 论文摘要（Abstract）

> Selective LLM reasoning introduces a fundamental timing decoupling between **winner determination** (identifying which candidate answer wins a weighted vote) and **acceptance determination** (deciding whether the system should answer or abstain under a risk threshold). Even when further samples cannot alter the plurality winner, the leading answer may still require extra verification to clear a selective threshold; conversely, even before a winner locks, no remaining continuation may reach the threshold, permitting immediate abstention.
>
> We formalize this decoupling by deriving pathwise-exact early stopping (`Exact-Stop`) for terminal selective policies under bounded, prefix-stable verifiers, together with a closed-form signed cost decomposition `(C_V - C_S)` and exact additivity conditions linking early-abstention and early-answer savings. Across 110,240 path-threshold audits covering heterogeneous (`2→4→8`, `2→4→6→8`) and homogeneous (`1→2→4`) schedules, `Exact-Stop` achieves **zero decision mismatches (`0.0000%`)**, cutting generation tokens by **24.93%** on pooled mathematics (911 problems) and **43.74%** on GPQA-Diamond (198 problems) while retaining **22.57%–43.61%** net savings after measured GPU verifier latency.
>
> Under a unified symmetric calibration protocol (`WP-16-v1`, 1,109 deduplicated problems, joint `M=80` Bonferroni with fixed data-independent grids), symmetric `Exact-Stop` vs. adaptive `Full-PACT` exhibits a sharp regime split: without budget caps at $\alpha=0.10$, `Exact-Stop` leads unconstrained accuracy (`77.63` vs. `70.18` correct/100), whereas under explicit token caps (`0.55x–0.85x`), `Full-PACT` stays feasible and improves correct answers per 100 by **+18.64 to +30.70** ($p<0.001$) over identically calibrated `Exact-Stop`, outperforming modern LTT-wrapped stopping baselines (`ESC`, `ASC`, `ReASC`, `DualThr`) across GPQA-Diamond and diverse PRM/generator backbones. Finally, across 378 leave-one-domain-out scenarios, a causal prefix-decomposition predictor forecasts unseen `2→4→6→8` net stopping costs from $K\le 4$ prefixes alone (`7.85 pp` MAE), and a low-dimensional structured policy selector reduces deployment regret from `44.0–47.0 pp` (static defaults) to **0.71 pp** (`0.49 pp` when paired with a 30-problem empirical pilot).

---

## 3. 四步科学论证与 WP-16 实证总账

### 第一步　确定赢家 vs. 决定作答：逐路径精确停止与带符号成本分解

先固定一条八候选路径及终层选择性门槛（如 $H=8, m=1, \tau=0.6368$，终层要求总权重 $T=(H+m)\tau=5.7312$）。在第 6 条样本处：
- 若两簇权重大致持平（`3.0, 3.0`），领先者即便吃下剩余 `2` 票满分也只有 `5.0 < T`，**赢家未定但必然拒答（$J_t=1, \neg D_t$）**：可省去第 7–8 条计算；
- 若唯一有效簇权重为 `4.0`，对手即使拿满剩余 `2` 分也追不上（**赢家锁定 $D_t=1$**），但它能否越过 `5.7312` 取决于后续两票，**是否作答未定（$\neg J_t$）**：若只锁投票赢家可停在第 6 条，而执行选择门必须付完剩余计算；
- 若领先簇已达 `6.0 >= T` 且锁定赢家，则答案与接受决策双双确定，立即输出。

`Corollary 1d` 证明了上述双条件的充分性与（在极值后缀可达模型下的）逐路径最早性，并给出在仅锁赢家（$C_V$）与选择性精确停止（$C_S$）之间的精确恒等式：$C_V - C_S = \sum_{t<L} d_t[\mathbf 1\{J_t,\neg D_t\} - \mathbf 1\{D_t,\neg J_t\}]$。下表给出 regenerated WP-16 `P0-B` 的跨任务、跨架构及实测 GPU 净收益（原表含全部 7 个配置×2 拓扑，`110,240` 次路径-阈值检验 `0` 失配）：

| 队列与调度 (`τ = 0.6368`, `m = 1.0`) | `VoteLock` 节省 | **`Exact-Stop` 节省 [95% CI]** | 提前拒省 / 等过门多花 (pp) | 计入 RTX 4080S 延迟净节省 (`c_v/c_g=0.002`) | 同路径 `Full-PACT` 节省 | 终层 → 自适应风险 / 新增作答(错) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Pooled-Math-911` (`2→4→8`) | 0.00% | **17.61%** [14.92, 20.15] | +17.61 / -0.00 | — | 43.20% | 3.61% → 4.36% / +9 (5) |
| `Pooled-Math-911` (`2→4→6→8`) | 17.51% | **24.93%** [22.66, 27.00] | +16.47 / -9.05 | — | 47.63% | 3.61% → 4.91% / +21 (9) |
| `GPQA-Diamond` (`2→4→8`) | 0.00% | **40.70%** [37.31, 43.46] | +40.70 / -0.00 | — | 41.78% | 4.55% → 4.35% / +1 (0) |
| `GPQA-Diamond` (`2→4→6→8`) | 11.14% | **43.74%** [41.40, 45.59] | +33.69 / -1.09 | **43.61%** (同验证器耗时降 33.33%) | 45.06% | 4.55% → 4.00% / +3 (0) |
| `frozen200` (`2→4→6→8`) | 18.30% | **22.96%** [17.24, 28.23] | +13.16 / -8.51 | **22.79%** | 52.28% | 0.57% → 0.57% / +0 (0) |
| `P1_Blind120` (`2→4→6→8`) | 15.96% | **30.79%** [24.90, 35.57] | +21.45 / -6.61 | **30.63%** | 51.69% | 14.86% → 17.95% / +4 (3) |
| `B1_New140` (`2→4→6→8`) | 18.71% | **22.74%** [16.06, 28.97] | +14.46 / -10.43 | **22.57%** | 54.46% | 5.41% → 9.40% / +6 (5) |
| `DS_GLM_frozen200` (`2→4→6→8`) | 14.37% | **24.58%** [18.90, 29.68] | +19.53 / -9.32 | — | 43.59% | 0.00% → 0.00% / +3 (0) |
| `Llama_frozen200` (`2→4→6→8`) | 15.95% | **24.27%** [17.60, 29.68] | +19.33 / -11.02 | — | 40.03% | 0.00% → 0.00% / +0 (0) |

- **跨排序稳定性与可加性定理**：在 `P1_Blind120`、`B1_New140`、`frozen200`、`GPQA-Diamond` 各 50 次族内随机交错顺序下（共 `200` 组排列），`Exact-Stop` 失配依然全部为 **`0`**，`Exact 2→4→6→8` 均值节省稳定保持在 **`28.86%` / `23.46%` / `23.43%` / `43.88%`**。同时，将 `Proposition 2` 与 `Corollary 1c` 结合：在 `m=1.0, 2→4→8` 下早答与早拒节省逐路径严格互斥（`0` 次可加性违背）；在 `m=0.5` 反例中，单独节省之和 `1000` 高估实际联合节省 `600`（重叠 `400`），与理论充要边界严丝合缝。对 `RISC-Add` 评分器，`Corollary 1c` 安全早拒界在跨 Het/Homo 10 组实验中实现 **`0` 上界违背与 `0` 接受失配**，单早拒节省达 `6.98%–57.99%`。

### 第二步　自适应早答的收益边界：无约束精度 vs. 预算受限增益

放开每层按样本量感知收缩分数 $\tilde s_{K_t} = \frac{W_1(K_t)}{K_t+m} \ge \tau$ 进行自适应早答后，系统会多接受一批原本终层拒答（或早期已通过）的样本（由 `Proposition 3` 恒等式精确追踪新增作答与双向翻转）。WP-16 在**完全对称的双臂联合校准**（`Pooled-Math-911`, 455 校准 / 456 评测, 联合 `M=80` Bonferroni, 无证回退为零成本）下，给出了这一权衡的完整相图：

1. **无预算上限时（高精度强约束 $\alpha=0.08/0.10$）**：保留全后缀信息、零决断损失的 `Exact-Stop` 占据百题答对数高地——在 `2→4→8` 上 $\alpha=0.10$ 达 **`77.63` vs `70.18` C100**（实测风险 `4.58%` vs `5.04%`，但成本 `112,065` vs `61,793` tok）；当风险约束放宽至 $\alpha=0.15 / 0.20$ 时，`Full-PACT` 将百题答对数差距缩窄至 `-0.88 / -0.66`（$p=0.1264 / 0.2564$），同时将生成量压缩至 **`45.8% / 38.8%`**（`51,756 vs 112,900` 与 `43,826 vs 112,900` tok）。在科学领域 `GPQA-Diamond`（99/99）$\alpha=0.10/0.12$ 上，`Full-PACT` 即使在无约束下仍略占优（`72.73 vs 71.72` 与 `76.77 vs 74.75`）。
2. **显式计算预算上限下（真实部署主流场景）**：一旦系统受限于单题平均 token 上限（`0.55x–0.85x Full K8`），同校准协议下的静态/终层精确停止策略被迫停用或降格到极严门槛，而 **`Full-PACT` 成为唯一同时兼顾低预算可行性与高覆盖的主导方案**：

| `Pooled-Math-911::248` 预算上限 | $\alpha$ | `Exact-Stop` (C100 / 覆盖 / 是否达标 / tok) | `Full-PACT` (C100 / 覆盖 / 是否达标 / tok) | **$\Delta$C100 (`Full-PACT` − `Exact-Stop`) [95% CI, p]** |
| :---: | :---: | :--- | :--- | :---: |
| `0.55x Full` | `0.15` | 43.64 / 45.2% / False (70,222) | **82.24** / 91.5% / **True (51,756)** | **+38.60** ([+34.43, +43.20], `< 0.001`) |
| `0.65x Full` | `0.10` | 51.54 / 53.1% / False (80,060) | **70.18** / 73.9% / **True (61,793)** | **+18.64** ([+15.13, +22.37], `< 0.001`) |
| `0.65x Full` | `0.12` | 51.54 / 53.1% / False (80,060) | **78.95** / 84.9% / **True (59,358)** | **+27.41** ([+23.46, +31.58], `< 0.001`) |
| `0.65x Full` | `0.15` | 51.54 / 53.1% / False (80,060) | **82.24** / 91.5% / **True (51,756)** | **+30.70** ([+26.75, +35.09], `< 0.001`) |
| `0.75x Full` | `0.12` | 57.46 / 59.2% / False (87,068) | **78.95** / 84.9% / **True (59,358)** | **+21.49** ([+17.76, +25.44], `< 0.001`) |
| `0.85x Full` | `0.12` | 69.08 / 71.7% / False (97,278) | **78.95** / 84.9% / **True (59,358)** | **+9.87** ([+7.24, +12.72], `< 0.001`) |

### 第三步　为什么一维收缩 $\tilde s_K = W_1(K)/(K+m)$ 有效？三轴正交功效拆解

在 `Pooled-Math-911`（455/456, 严格固定 `M=40` 与独立网格）上，WP-16 沿三个正交轴彻底分离了有限样本认证成败的根因：

| 正交维度 / 变体 | $\alpha=0.08$ C100 (Risk) | $\alpha=0.10$ C100 (Risk) | $\alpha=0.12$ C100 (Risk) | $\alpha=0.15$ C100 (Risk) |
| :--- | :---: | :---: | :---: | :---: |
| **轴 1 · 阈值曲线形状 (`M=40`)**：`Shrink_m1` ($\frac{K}{K+1}$) | **63.16** (3.68%) | **71.05** (5.54%) | **79.82** (7.61%) | **83.11** (10.82%) |
| `NoShrink_m0` | 39.25 (5.79%) | 45.39 (5.48%) | 79.17 (7.67%) | 82.89 (11.27%) |
| `Shrink_m0.5` | 48.46 (3.49%) | 64.47 (5.16%) | 79.39 (7.18%) | 82.68 (10.87%) |
| `Add_SqrtK_Matched` | 48.46 (3.49%) | 61.62 (5.39%) | 79.82 (7.61%) | 83.11 (10.61%) |
| `Mono_40` (一维受限 40 元组) | 0.00 (NA) | 75.44 (5.23%) | 81.36 (8.40%) | 82.89 (10.85%) |
| **轴 2 · 多重检验惩罚**：`Shrink_m1` @ $\delta/40 \to \delta/80 \to \delta/220 \to \delta/1000$ | **63.16 → 58.33 → 0.00 → 0.00** | 71.05 → 70.18 → 70.18 → 63.16 | 79.82 → 78.95 → 78.95 → 77.63 | 83.11 → 82.24 → 82.24 → 80.70 |
| **轴 3 · 校准协议 (`Full-PACT`)**：`Bonf_Fixed40` → `Dev_FixedStart_FST` → `Split_FST_Fixed40` | **63.16 → 74.56 → 70.18** | 71.05 → 80.70 → 78.95 | 79.82 → 82.24 → 80.70 | 83.11 → 83.55 → 83.55 |
| **轴 3 · 校准协议 (`Exact-Stop`)**：`Bonf_Fixed40` → `Dev_FixedStart_FST` → `Split_FST_Fixed40` | **62.94 → 78.95 → 78.73** | 78.73 → 81.80 → 81.36 | 81.36 → 83.11 → 82.89 | 83.11 → 83.99 → 83.77 |

结论明确：**样本量感知收缩**（Sample-Count-Aware Shrinkage）通过用单一超参数 $m=1$ 把早层小样本门槛拉高为 $\tau(1+m/K)$，同时保留 $M=40$ 的低维可校准结构，比无收缩、加法惩罚或固定 40 元组在低风险档多拿 **`+9.43` 至 `+63.16`** C100；在此之上，`Split_FST_Fixed40` 用仅约 25% 独立开发划分确定起点，无须依赖 Bonferroni 均匀惩罚即可在 $\alpha=0.08$ 将 `Full-PACT` / `Exact-Stop` 进一步解锁至 `70.18` / `78.73` C100。

### 第四步　跨任务与现代基线泛化、在线实证与跨域可预测性（`P1` & `P2`）

在 **P1 统一 LTT (`M=40`) 跨任务/跨生成器/跨验证器评测** 中，`Full-PACT` 与 `Exact-Stop` 全面胜出将 `ESC`、`ASC`、`ReASC`、`DualThr` 接入同一 Clopper–Pearson 风险门的现代化版本：
- 在未见科学推理 **`GPQA-Diamond`**（$\alpha=0.10/0.15$）上：`Full-PACT` 达到 **`72.73 / 89.90` C100**（实测风险 `2.7% / 5.3%`，开销 `70.9k / 41.8k` tok），`Exact-Stop` 达到 **`71.72 / 84.85`**；而 `ESC_LTT` 在 $\alpha=0.10$ 完全无法通过认证（**`0.00`** / $\alpha=0.15$ 仅 `70.71`），`ASC_LTT` 为 `56.57 / 82.83`，`ReASC_LTT` 为 `71.72 / 84.85`，`DualThr_LTT` 为 `0.00 / 77.78`。
- 在更换 **ReasonFlux PRM（`RF_7B / RF_1.5B`）** 的 $\alpha=0.10$ 场景下：`ESC_LTT` 与 `ReASC_LTT` 均因风险校验门槛失效而全拒答（**`0.00`**），`Exact-Stop` 稳健保持 **`87.00 / 85.00` C100**，`Full-PACT` 达 **`85.00 / 70.00`**；在异构新组合 **`DS+GLM5.3`** 与同构 **`Homo DS / Q38 / GLM-5.3 (1→2→4)`** 下，`Exact-Stop` 与 `Full-PACT` 均在全覆盖/省流谱系上保持稳健风险达标（实测风险全部低于各自目标 $\alpha$）。
- **真实在线并发实证（B3 v2 + B3 v3 五臂双拉丁方，Colab L4 BF16 LoRA-PRM + 真实生产 SSE）**：
  - **B3 v2（30 题 / 8 并发槽）**：`CertPACT` 将成功调用从 `Fixed-K8` 的 `240` 次降至 `114` 次，总 token 减少 **`48.75%`**，P50 延迟较 `K4` 降低 **`30.0%`**（`730.8s` vs `1,043.6s`），makespan `4,112.1s`（vs `K8 4,660.3s`），等覆盖对齐下与 `K8` 同为 `17/21` 正确。
  - **B3 v3 双拉丁方全随机五臂实测（36 道全新 `B1_New140` 分层题、`C∈{4,8}`、`tau=0.6368`, `m=1.0`, `180` 组实采均 `task_errors=0`，[PACT_B3_V3_5ARM_REPORT.md](../results/pact_b3_v3_randomized_live/PACT_B3_V3_5ARM_REPORT.md)）**：
    - **`Full-PACT (2→4→8)`**：与 `Exact-Stop`、`Fixed-K8 (Selective)` 取得**完全相同的 `80.6%` 覆盖、`89.66%` 已答正确率（vs `Fixed-K8` 不拒答原始正确率 `80.56%`）与 `72.22` 每百题正确数**，同时把含重试废料的计费总 token 削减 **`51.30%`**（`1,621,507` vs `3,329,779`, `Avg K=3.39` vs `8.00`）、API 请求减少 **`57.64%`**（`122` vs `288`）、总 Makespan 从 `6,666.7s` 压降至 **`5,438.7s`（总吞吐 `+22.58%`；`C=4` 下更达 `1.60×` 加速）**、单题 **P50 从 `556.0s` 降至 `190.0s`（`-65.8%`）、P95 从 `1,908.0s` 降至 `1,080.8s`（`-43.4%`）**（`0` 失败、`0` 超时）；
    - **现代在线自适应对手对照**：`ReASC_LTT (2→4→8)` 在该同域数学线上 pool 表现同样优异（`75.00` C100、`90.00%` 已答正确率、省 **`54.99%`** 计费 token、`4,327.9s` makespan，`4` 次超时恢复）；而 `DualThr_LTT (2→4→8)` 因省去异构首层双家一致性与代数上界检查，选择风险升至 **`13.33%`**（已答正确率降至 `86.67%`；`C=4` 下更飙升至 `20.00%` 风险 / `80.00%` 已答正确率），显著越过 `0.10` 安全线；
    - **`Exact-Stop (2→4→6→8)` 与同步屏障队列消融**：`Exact-Stop` 真实省下 **`17.16%`** 计费 token（`Avg K=6.44`、`waste=12,438`），P50/P95 分别提速至 `445.1s / 1,600.8s`，但 4 层同步屏障拉低每块 6 题队列槽利用率（`60.3%` vs `85.0%`），总 makespan 为 `7,796.4s`。基于该 36 题完整 `K=8` 实测轨迹的离散队列仿真（[PACT_WP16_MODERN_BUDGET_QUEUE_REPORT.md](../results/pact_wp16/PACT_WP16_MODERN_BUDGET_QUEUE_REPORT.md#part-b-synchronization-barrier-queue-ablation-over-recorded-live-b3-v3-k8-latencies)）进一步证明：在 `n=36` 满批并发（`C=4, 8`）下，`Exact-Stop (2→4→6→8)`（`Avg K=6.17`）仍全面反超 `Fixed-K8`（`C=4`: `6,326.0s vs 7,820.9s`；`C=8`: `3,440.3s vs 4,020.1s`），仅在极高并发比（`C/N` 较大，如 `C=16` 或 `6` 题小批）时出现串行屏障损失，从而完整打通理论—离线—线上队列机理。

在 **P2 跨域策略预判**（10 个异构域 `LODO`、仅观测新域前 `K<=4` 样本）上：

| 任务 | 方法 | 核心指标 | 关键发现 |
| :--- | :--- | :---: | :--- |
| **P2-A** 跨拓扑预测 `2→4→6→8` `(C_V-C_S)/C_full` | **`Decomp_LODO_Calib (Ours)`** | **MAE `7.85 pp`** / 90%-PI `70.3%` | MAE 全部最优（对比 `Agreement_Only` `9.52`、`Source_Domain_Mean` `9.83`、`Direct_Pilot_248Mean` `10.47`、`Analytic_Decomp` `13.99`），且在相反域准确捕捉方向与量级（`GPQA @ 0.6368`: 预测 `+32.01%` vs 实测 `+32.50%`；`fresh2025`: 预测 `-0.68%` vs 实测 `-13.31%`） |
| **P2-B** `378` 个 LODO 情景三选一决策（`Fixed_Full` / `Exact_Stop` / `Full_PACT`） | **`PACT_StructuredSelector (Ours)`** | 可行 C100 **`69.59`** / 后悔 **`0.71 pp`** | 仅用 3 项物理对齐特征+保守成本裕度，将静态默认策略的 **`46.95 pp`**（`Always_Exact_Stop`）与 **`44.04 pp`**（`Always_Fixed_Full`）巨大后悔降维至 **`0.71 pp`**（风险超标 `0.00%`）；搭配 30 题实测经验预试 `Direct_Pilot_Winner` 后悔进一步降至 **`0.49 pp`**（`67.72%` 最优命中） |

---

## 4. 相关工作的贡献边界

| 工作 | 已覆盖问题 | 本文推进的净科学增量 |
| :--- | :--- | :--- |
| Li 与 Li，[From Discovery to Decision](https://arxiv.org/pdf/2610.01014#page=15) | 终层加权投票赢家锁定 | 揭示引入**选择性作答门**后与赢家锁定的时间解耦、双条件精确停止定理、带符号分解与负净节省相态 |
| Kim 等，EMNLP 2026 [RISC](https://aclanthology.org/2026.emnlp-main.631.pdf#page=10) | 固定预算下错误共识识别与 LTT 风险控制 | 将静态风险门拓展为面向昂贵多轮采样的精确停止 + 样本量感知收缩序列化自适应策略 |
| Kim 等，Findings ACL 2026 [ReASC](https://aclanthology.org/2026.findings-acl.1085/)；`ESC / ASC` | 基于簇概率/一致性的自适应早停 | 在同一 Clopper–Pearson / Split-FST 风险框架下头对头证明其低风险档易崩塌及 PACT 全面领先 |
| Wang 等，[Conformal Thinking](https://arxiv.org/abs/2602.03814)；Dong 等，[Learning to Stop](https://arxiv.org/abs/2606.30852) | 上下双阈值受控早退 (`DualThr`) | 对候选生成序列推导确定性可达上界，区分无损剪枝 vs. 改写决定的代价，并在统一 LTT 下领先 `DualThr_LTT` |
| Angelopoulos 等，[LTT](https://arxiv.org/pdf/2110.01052#page=8)；Laufer-Goldshtein 等，[Pareto Testing](https://arxiv.org/pdf/2210.07913#page=5) | 选择性二项检验、FST 与数据拆分排序 | 定量拆解有限样本下曲线自由度、检验水平 $\delta/M$ 与 `Split_FST` 冷启动代价的交互规律 |
| Petullo 等，Findings ACL 2026 [VecCISC](https://aclanthology.org/2026.findings-acl.1305/) | 推理轨迹语义聚类降费 | 本文针对可规范化短答的等价簇路径稳定性给出可验证归约（`Lemma 1`）并分离严格上界与簇上界 |

---

## 5. 论文蓝图、部署处方与清晰边界

- **正文图表规划**：**Fig 1**（赢家锁定 vs. 选择性确定三态机制图 + `(3,3)/(4)/(6)` 示例）；**Fig 2**（`P0-B` 跨任务/模型 `Exact-Stop` 与 `C_V - C_S` 带符号分解柱图 + GPU 净成本曲线）；**Tab 1**（`P0-C` 联合 `M=80` 无约束 vs. `0.55x–0.85x` 预算受限对照主表）；**Tab 2**（`P0-C` 形状×检验水平×`Split-FST` 三轴正交表）；**Tab 3**（`P1` 统一 LTT 跨科学/验证器/同构现代基线主表）；**Fig 3 & Tab 4**（`P2-A` 负正相态符号成本预测 + `P2-B` 378 情景后悔分布 + `B3 v2` 在线实录）；详尽消融与原始全集审计表归入附录。
- **三步工程部署处方**：(1) 对目标域采 `25–30` 题全路径预试评估先验通过率、验证开销比 $c_v/c_g$ 与预算裕度；(2) 若预算充裕或追求零决策偏差，默认启用 `Exact-Stop` 配合 `Split_FST_Fixed40`；若计算预算受限（`<= 0.85x Full`），通过 `PACT_StructuredSelector` + 30 题预试选择 `Full-PACT` 并在独立校准集上锁定严格风险门槛；(3) 使用 `Decomp_LODO_Calib` 在密化检查点（如 `2→4→6→8`）前评估 $C_V - C_S$ 方向，避开高延迟-低拒答组合。
- **清晰科学边界**：(1) Bonferroni 单点通过需要充足有效校准量（`M=80, α=0.10` 至少需 `>=64` 条零错接受样本，因此 `N=130` 的 `BlindOmniCert-260` 半分池在 `α<=0.15` 下自然落入保守全拒答区，而扩至 `N>=455` 的 `Pooled-Math-911` 与 `Split_FST` 即可稳定解锁）；(2) 在 80% 格点呈正值的基准分布下，常量多数预测 `Source_Domain_Mean` 原始符号命中较高（`82.41%` vs `70.52%`），但 `Decomp_LODO_Calib` 拥有最低误差（`7.85 pp` MAE）并能捕捉反转域；(3) 线上五臂全随机并发实测已在 36 题全量完赛并计入全部失败/重试废料与真实端到端吞吐；同时说明在同域纯数学无跨域迁移场景中 `ReASC_LTT` 与 `Full-PACT` 同处第一梯队，而 `Full-PACT` 的独占鲁棒性体现在跨领域（`GPQA`）、换验证器（`RF_7B / RF_1.5B`）、同构扩展及严紧风险-预算相交区。
