# SharpPar · Parallelism Without Overshoot for Selective LLM Reasoning

**拟定英文题目（ACL 8 页正文 + 第 9 页 `Limitations`）**　*SharpPar: Parallelism Without Overshoot for Selective LLM Reasoning*

**核心定位（路径一 · 通用无损并行编译器 + 选择性信息几何深度）**　在自适应与选择性多轨迹推理中，串行早停规则（`Serial-Exact`）面临高墙钟延迟，而固定批并发（`Naive-Batch`）导致 `70%–95%` 题目过冲与高达 `88.7%` 的批决策失配。本文建立 **Sharp Bound on Overshoot-Free Parallelism**，刻画每个活跃前缀处的安全前瞻半径 `Safe Lookahead Radius` $d^*(h_k)$ 与最大安全批大小 `Maximum Safe Batch Size` $b^*(h_k) = \min(B, d^*(h_k))$。**`SharpPar`** 通过逐检查点 $O(1)$ 极值覆盖探测（总复杂度 $O(|D|)$）在严格**零决策失配、零多余调用**下达到**动态规划（DP）最少同步轮次**，即插即用编译 `Seq-Select`、`Exact-Select`、`VoteLock`、`ASC`、`ESC-Sliding`、`ReASC`、`CISC` 等主流停止器并与白盒轨内剪枝 `DeepConf` 正交复合；同时以赢家—作答解耦（$D_t \neq J_t$）及三层因果信息格相变剖析该问题的内在信息下界：
$$\underbrace{\text{Static-Safe}}_{\text{Depth}} \;\leq\; \underbrace{\text{Leader-Safe}}_{\text{Depth + Leader}} \;\leq\; \underbrace{\mathbf{SharpPar}}_{\text{Sharp Bound}}.$$

---

## 1. 论文摘要（Abstract）

> Adaptive and selective test-time scaling relies on sequential early-stopping rules to cut reasoning compute, yet deploying these rules with parallel batch execution exposes a fundamental lossless-parallelization gap. Executing `1-by-1` sequentially (`Serial-Exact`) incurs prohibitive wall-clock latency, whereas naive fixed-batch parallelism (`Naive-Batch`) triggers irrevocable overshoot waste and alters up to `88.7%` of batch-level stopping decisions.
>
> We derive a sharp bound on how many reasoning trajectories can be sampled in parallel without overshooting the serial stopping point. We introduce **`SharpPar`**, a prefix-adaptive scheduler that attains this bound at every active prefix. Formalized as the **Sharp Bound on Overshoot-Free Parallelism**, the `Maximum Safe Batch Size` is governed by the `Safe Lookahead Radius` $d^*(h_k) = t_{\min}(h_k) - k$ via $b^*(h_k) = \min(B, d^*(h_k))$, where $t_{\min}(h_k)$ is the earliest halting depth reachable across all valid continuations. Using $O(1)$ extremal-coverage probes per checkpoint ($O(|D|)$ total), **`SharpPar`** dispatches the largest irrevocable parallel batch guaranteed to match `Serial-Exact` with **zero decision mismatches** and **zero overshoot calls**—with an explicit overshooting witness whenever one more call is issued—while achieving **DP-optimal synchronization rounds** over the discrete suffix tree.
>
> On **`AIME-Frontier-80`** live `H=32` execution (`2,560` complete trajectories), **`SharpPar`** maintains `0` overshoots and `0` mismatches, cutting synchronization rounds by **53.7%** (`5.51 → 2.55`) and live per-problem wall-clock wait by **526.2s (-36.9%)** over depth-only safe scheduling (`Static-Safe`, $\mathcal L_0$), while saving **28.8%** billed tokens (**27.6%** actual USD) over `Naive-Batch`. Without modifying any stopping criterion, **`SharpPar`** compiles external rules (`VoteLock`, `ASC`, `ESC-Sliding`, `ReASC`, `CISC`) into overshoot-free parallel executors—cutting `ReASC` rounds by `7.36` (`-925.7s`) and `ESC-Sliding (w=4)` wait by `-1037.1s`—and composes orthogonally with white-box intra-trace pruning (`Qwen3-8B-FP8 × DeepConf` on `MATH-500 Level 5` and `AIME 2024–2025`), saving **65.3%–69.9%** total tokens at **2.45×–6.40×** serial speedup.
>
> To explain why overshoot-free parallelism is informationally non-trivial, we analyze selective test-time scaling where winner lock ($D_t$) and selective determination ($J_t$) decouple in time, inducing a signed waiting cost ($C_V - C_S$) along realized paths while shifting the minimal one-step readout state from 1D vote margin $(k, W_1 - W_2)$ to the irreducible 2D leader–runner-up state $(k, W_1, W_2)$ (whereas multi-step recursive tracking breaks under any fixed Top-$L$ truncation via latent-cluster ambush). Across the causal readout lattice $\text{Static-Safe} (\mathcal L_0) \le \text{Leader-Safe} (\mathcal L_1) \le \mathbf{SharpPar} (\mathcal L_2)$, a pointwise analytical phase-transition criterion separates unilateral truncation states ($\mathcal L_1 = \mathcal L_2$) from competitive runner-up states ($\mathcal L_1 < \mathcal L_2$, unlocking up to `+5` safe slots per step).

---

## 2. 论文正式命名体系（脱离内部研发代号）

正文中统一使用以下标准学术术语与公开基准命名（与代码及冻结数据字段的精确映射见 [METHOD_ALIGNMENT_SHARPPAR.md §5](METHOD_ALIGNMENT_SHARPPAR.md)）：

- **核心概念与并行调度器**：
  - **`SharpPar`**（论文方法，亦居信息格顶层 $\mathcal L_2$，`Sharp Bound`）：在每个活跃前缀达到紧致零过冲上界的前缀自适应调度器（自然引入，不做生硬缩写展开）。
  - **`Sharp Bound on Overshoot-Free Parallelism`**（核心定理）：零过冲并行可派发条数的充要紧致界定理。
  - **`Maximum Safe Batch Size`** $b^*(h_k)$：给定单轮并发上限 $B$ 与活跃前缀 $h_k$ 时的最大安全并行批大小。
  - **`Safe Lookahead Radius`** $d^*(h_k)$：当前活跃前缀距一切可达停机边界的最早距离 $t_{\min}(h_k) - k$。
  - **`Serial-Exact`**（$B=1$）：逐条串行执行已加停止证书的母策略（零浪费基准，高延迟）。
  - **`Static-Safe`**（$\mathcal L_0(k)$，`Depth`）：仅依赖当前深度 $k$ 的最坏情况零过冲静态分批日程。
  - **`Leader-Safe`**（$\mathcal L_1(k, W_1)$，`Depth + Leader`）：仅读取深度与第一名权重 $(k, W_1)$ 的一维历史可达安全并发界。
  - **`Naive-Batch`**（Fixed-$B$ Early-Stop）：按固定批大小 $B$ 并发生成、仅在批边界检查早停的朴素并行基线。
  - **`Full-Horizon`**（Full-$H$）：不早停、满额并发采满 $H$ 条候选轨迹的基线。
- **母停止策略（Parent Stopping Policies）**：
  - **外部主流停止器**：**`VoteLock`**（加权/多数派赢家锁定，Li & Li, 2026）、**`ASC`**（Dirichlet 后验自适应自洽，Aggarwal 等, EMNLP 2023）、**`ESC-Sliding`**（滑动窗口早停自洽，Li 等, ICLR 2024）、**`ReASC`**（奖励引导自适应自洽，Kim 等, Findings ACL 2026）、**`CISC`**（置信度加权自洽，Taubenfeld 等, Findings ACL 2025）及白盒轨内剪枝 **`DeepConf`**（Fu 等, 2025）。
  - **选择性停止策略**：**`Exact-Select`**（终层选择性决策逐路径精确早停）、**`Seq-Select`**（多检查点 `2,4,6,12,18,24,32`）/ **`Dyadic-Select`**（二进检查点 `2,4,8,16,32`）。
- **评分器（Verifiers）**：**`Unweighted`**（`0/1` 等权投票）、**`Qwen2.5-PRM-7B`**（基础步末过程奖励分）、**`Qwen2.5-PRM-7B-Cal`**（独立集 LoRA 标定过程奖励分）、**`Llama-3.1-PRM-8B`**。
- **标准评测基准（Benchmarks，全部零题目重叠、零填充槽位）**：
  - **`AIME-Frontier-80`**（$N=80, H=32$ 在线旗舰盲测：`44` BeyondAIME + `18` AIME 2024 + `18` AIME 2025）；
  - **`AIME-Frontier-60`**（$N=60, H=32$ 独立在线复现集：`42` BeyondAIME + `9` AIME 2024 + `9` AIME 2025）；
  - **`Omni-Horizon-60`**（$N=60, H=32$ 难度分层长视界集：`30` 高难 + `30` 基础 Omni-MATH 竞赛题）；
  - **`CompMath-911`**（$N=911, H=8$ 去重竞赛数学总池）与 **`AIME-HMMT'25`**（$N=60, H=8$ 时序新赛题：`30` AIME 2025 + `30` HMMT Feb 2025）；
  - **`MathMix-300`**（$N=300, H=8$ 混合数学集：`207` Omni-MATH + `50` OlympiadBench + `43` MATH-500）与 **`Olympiad-100`**（$N=100, H=32$）；
  - **跨学科与开源白盒基准**：**`GPQA-Diamond`**（$N=198, H=8$）、**`MMLU-Pro-STEM`**（$N=200, H=8$）、白盒 `Qwen3-8B-FP8` **`MATH-500 (Level 5)`**（$N=60, H=16$）与 **`AIME 2024–2025`**（$N=60, H=32$ 全集），以及供 `Limitations` 诊断的 **`HotpotQA-200`**（$N=200, H=8$）。

---

## 3. ACL 8 页正文主线四节点与实证总账

全文严格采用**路径一**叙事结构：以通用无损并行编译器为绝对主轴，以选择性解耦与信息格相变为理论深度支点，所有正文主表仅采用 100% 完整视界轨迹（[零填充审计](../results/pact_wp21/stage4_7_p1_rigor/wp21_p1_rigor_summary.json)）。

### 节点 1（§2 核心定律 · `Theorem 1` & `Theorem 2`）　`Sharp Bound on Overshoot-Free Parallelism` 与 DP 轮次最优性

对任意满足前缀代表元稳定（`Lemma 1`）与极值后缀覆盖的母策略执行器 $T_D$，在未停机前缀 $h_k$ 处按深度扫描 $t \in D \cap (k, H]$ 并于每步执行 $O(1)$ 双极值探测（全零拒答探测 $R_{\text{rej}}$ 与领先簇满分探测 $R_{\text{acc}}$，总复杂度 $O(|D|)$），即可闭式求得最早可达停机深度 $t_{\min}(h_k)$、`Safe Lookahead Radius` $d^*(h_k) = t_{\min}(h_k) - k$ 与 `Maximum Safe Batch Size` $b^*(h_k) = \min(B, d^*(h_k))$：
- **定理 1（`Sharp Bound on Overshoot-Free Parallelism`）**：派发 $b \le b^*(h_k)$ 条不可撤回并发请求严格保持逐路径 `(accepted, canonical_answer, total_calls)` 与 `Serial-Exact` 完全一致；凡 $d^*(h_k) < B$ 处多发 `1` 条，即存在显式合法后缀发生过冲（`320` 组离散树穷举 Oracle `56,448` 节点 **`0` 失配**，跨日程与跨基准回放逾 **`290` 万格 `0` 失配 / `0` 过冲**，见 [安全并行离线验证](../results/pact_wp19/p2_safe_parallel/P2_SAFE_PARALLEL_REPORT.md)）。
- **定理 2（DP 同步轮次最优与调用—轮次—墙钟三分界）**：由边缘单调性 $k_1 + b^*(h_{k_1}) \le k_2 + b^*(h_{k_2})$，贪心执行 **`SharpPar`** 在离散后缀树上精确达到后向归纳 DP 最少同步轮次（`144` 棵树最坏与期望轮次差距均为 **`0.0`**）；同时以四步反例 $L=[1, 10, 10, 1], B=2, T_D=4$（贪心 `[2,2]` 2 轮 `20s` vs 非贪心 `[1,2,1]` 3 轮 `12s`）严格界定在线未知单条耗时下的同步轮次最优性。

---

### 节点 2（§3 理论深度 · `Proposition 1` & `Theorem 3`）　选择性解耦与三层信息格相变

揭示为何零过冲并行并非“只需数票”的平凡工程技巧（[带符号分解实证](../results/pact_wp17/dir_a/DIR_A_REPORT.md)、[信息格与最小性统一验证](../results/pact_wp21/stage4_8_theory_unification/wp21_theory_unification_summary.json)）：
1. **赢家—作答解耦与带符号等待成本（`Proposition 1`）**：引入选择性门槛 $T = (H+m)\tau$ 后，仅锁赢家成本 $C_V$（`VoteLock`）与选择性精确停止成本 $C_S$（`Exact-Select`）满足逐路径恒等式：
   $$C_V - C_S = \sum_{t<L} d_t\big[\mathbf 1\{J_t,\neg D_t\} - \mathbf 1\{D_t,\neg J_t\}\big].$$
   跨 `126,880` 组（路径, 阈值）审计，公式误差与决策失配严格为 **`0.0`**。**等待成本**衡量沿实际路径还要走多远，而**无损并发空间**取决于一切可达后缀最早可能停在哪里（如 `Exact-Select` $H=7, k=4, T=5$ 前 `4` 票全投 $A$ 时，后续无效轨造成 `3` 轮锁后等待，但每步下一条有效 $A$ 即可停机，致 $b^*(h_4)=b^*(h_5)=b^*(h_6)=1$）。

**表 1（选择性解耦起点表 · 同一固定门槛 `2→4→6→8, τ=0.6368, m=1.0`）**

| 评测基准（题数） | 机制相态特征 | `VoteLock` 节省 | `Exact-Select` 节省 | 早拒省 / 锁后等过门 (pp) | 净停机差 $(C_V - C_S)/C_H$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `GPQA-Diamond` (`198`) | 高早拒相态（赢家未定先拒答） | 11.14% | **43.74%** | +33.69 / -1.09 | **+32.60 pp** |
| `CompMath-911` (`911`) | 均衡混合相态 | 17.51% | **24.93%** | +16.47 / -9.05 | **+7.42 pp** |
| `AIME-HMMT'25` (`60`) | 高等待相态（赢家早锁仍需攒票过门） | — | — | 锁后等待占主导 | **-13.57 pp** |

2. **族内单步读出最小充分性（`Theorem 3.1`，`297,420` 状态 `0` 失配）**：在置换不变的累积支持度策略族内，纯 `VoteLock` 坍缩至 1D 领先裕度 $(k, W_1 - W_2)$（碰撞数 `0`）；引入选择性门槛后，1D 领先裕度产生 **`120–264` 次碰撞**，丢弃 $W_2$（退化为 `Leader-Safe` $\mathcal L_1$）产生 **`546` 次碰撞**，丢弃 $W_1$ 产生 **`1,820` 次碰撞**，丢弃 $k$ 产生 **`5,804` 次碰撞**——证明二维领先—次席统计量 $(k, W_1, W_2)$ 是单步读出 $b^*(h_k)$ 的**充要且坐标不可约表示**。顺序敏感的外部规则（如 `ESC-Sliding` 依赖尾部连续一致长度 $\ell_{\text{tail}}$，同票数 `AABB` 与 `ABAB` 在窗口 $w=3$ 下 $b^*$ 分别为 `1` 与 `2`）复用同一紧致界原理并保留各自前缀状态。
3. **多步递归更新的潜伏簇伏击（`Theorem 3.2`，Myhill–Nerode 右同余分离）**：对任意固定截断阶 $L \in \{1,2,3,4\}$，跨步仅维护 Top-$L$ 簇权重会被第 $L+1$ 潜伏簇反超伏击而破坏右同余；完整排序簇权重直方图构成无损跨步更新的右同余表示。
4. **三层信息格与逐状态解析相变（`Theorem 3.3`）**：
   $$\underbrace{\text{Static-Safe}}_{\text{Depth}} \;\leq\; \underbrace{\text{Leader-Safe}}_{\text{Depth + Leader}} \;\leq\; \underbrace{\mathbf{SharpPar}}_{\text{Sharp Bound}}.$$
   基于历史相容最小存活次席下界 $W_2^{\min}(k, W_1)$ 的逐状态解析判别式在全部测试基准上实现 **`100%` 状态命中（`sep_match = 1.0`）**，精准解释 `Seq-Select (τ=0.45)` 观测路径为何处于单边截断相态（$\mathcal L_1 = \mathcal L_2$），而低门槛 `τ=0.35`、`Exact-Select` 与 `VoteLock` 高频进入竞争相态（$\mathcal L_1 < \mathcal L_2$，单步最高解锁 `+5` 个安全并发槽位）。

---

### 节点 3（§4 核心主实验）　`AIME-Frontier` 在线盲测 + 外部主流停止器通用编译

将实机在线并发盲测与 5 类主流外部停止器通用无损编译并列作为正文核心实证主柱。

**表 2（旗舰在线盲测表 · `AIME-Frontier-80` 与 `AIME-Frontier-60` 实机 `H=32, B=8` 并发盲测）**
数据源：[`AIME-Frontier-80` 实测总账](../results/pact_wp21/stage4_reserve80/wp21_stage4_master_summary.json)（`2,560` 条完整 `H=32` 轨迹 + 在线实跑）与 [`AIME-Frontier-60` 复现总账](../results/pact_wp20/wp20_phase3_master_summary.json)。

| 在线盲测基准与并行调度器 (`H=32, B=8`) | 均派发调用 (过冲调用) | 过冲违例 / 串行失配 | 同步轮次 ↓ | 单题墙钟等待 Mean / P50 / P95 (s) ↓ | 含重试计费总 Token | 实际总计费 USD ↓ | 覆盖 / 风险 / C100 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`AIME-Frontier-80` (`n=80`, 母策略 `Seq-Select τ=0.45`)** | | | | | | | |
| `Full-Horizon (8×4)` | 32.00 (0.00) | 0 / 0 | 4.00 | 1218.6 / 1147.3 / 2572.4 | 27.54M | \$40.30 | 87.5% / 11.43% / 77.5 |
| `Naive-Batch (B=8)` | 11.80 (**+5.31**) | **71 题过冲** / **88.7% 批失配** | 1.48 | 542.3 / 314.0 / 2129.3 | 13.79M | \$21.04 | 87.5% / 11.43% / 77.5 |
| `Static-Safe` ($\mathcal L_0$) | 7.49 (0.00) | 0 / 0 | 5.51 | 1426.5 / 139.0 / 6965.8 | 10.79M | \$17.17 | 88.8% / 11.27% / 78.8 |
| **`SharpPar` ($\mathcal L_2 = b^*$, Ours)** | **6.53 (0.00)** | **0 / 0** | **2.55** | **900.3 / 128.7 / 3851.6** | **9.82M** | **\$15.24** | 88.8% / 12.68% / 77.5 |
| *配对净收益 (`SharpPar` vs `Static-Safe` / `Naive-Batch`)* | *零额外浪费* | *消除 181/204 批畸变* | **`-2.96` 轮** (`p=1.3e-5`) | **`-526.2s` (`-36.9%`, `p=0.0026`)** | **`-28.8%` vs `Naive-Batch`** (`p=1.8e-5`) | **`-27.6%` vs `Naive-Batch`** (`-62.2%` vs `Full`) | *严格同协议输出* |
| **`AIME-Frontier-60` (`n=60`, 母策略 `Dyadic-Select τ=0.40`)** | | | | | | | |
| `Static-Safe` ($\mathcal L_0$) | 5.70 (0.00) | 0 / 0 | 4.03 | 1251.9 / — / 7035.5 | 5.98M | \$9.81 | 88.3% / 3.77% / 85.0 |
| **`SharpPar` ($\mathcal L_2 = b^*$, Ours)** | **5.65 (0.00)** | **0 / 0** | **2.08** | **739.1 / — / 3014.6** | **5.79M** | **\$9.34** | 88.3% / 3.77% / **85.0** |
| *配对净收益 (`SharpPar` vs `Static-Safe` / `Naive-Batch`)* | *`0.00` vs `+5.20`* | **0 / 0** (朴素失配 `88.8%`) | **`-1.95` 轮** (`-48.4%`) | **`-512.8s` (`-41.0%`, `p=0.0118`)** | **`-29.9%` vs `Naive-Batch`** (`p=8.0e-6`) | **`-29.4%` vs `Naive-Batch`** | *+3.33 C100 vs `H=8`* |

- **零过冲帕累托占优（Fig 2a，[帕累托前沿数据](../results/pact_wp21/stage4_reserve80/wp21_stage4_p2a_pareto.tsv)）**：在 `0%` 过冲约束下，**`SharpPar`** 严格击败事后全知（Hindsight Oracle）搜索出的最优固定静态日程（`Seq-Select(0.45)`: `2.49` vs `2.80` 轮 / `796.9s` vs `942.9s`；`Exact-Select(0.35)`: `3.29` vs `5.20` 轮 / `941.7s` vs `1253.3s`）；任何静态日程若想追平 **`SharpPar`** 的等待延迟，必须付出 `2%–10%+` 的过冲税。

**表 3（通用编译主表 · 主流外部停止规则即插即用无损加速）**
数据源：[长视界外部策略表](../results/pact_wp21/stage4_reserve80/wp21_stage4_p2a_external.tsv)、[跨基准外部策略表](../results/pact_wp21/stage4_5_offline/wp21_stage4_5_baselines.tsv)。

| 外部停止策略（公开文献） | 评测基准 (`H`, `B`) | `Naive-Batch` 过冲题率 (均多发) | `Static-Safe` ($\mathcal L_0$) 轮次 | **`SharpPar` ($\mathcal L_2$) 轮次** | $\Delta r(\mathcal L_0 - \mathcal L_2)$ [95% CI] | 省时 $\Delta\text{Wait}$ (s) | `SharpPar` 过冲 / 失配 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `VoteLock` (Li & Li, 2026, `Qwen2.5-PRM-7B`) | `AIME-Frontier-80` (`32, 8`) | 92.5% (+4.19) | 7.313 | **4.100** | **3.213** [2.600, 3.875] | **-436.3s** | **0 / 0** |
| `ASC` (Aggarwal 等, EMNLP'23, `p=0.95`) | `Omni-Horizon-60` (`32, 8`) | — | 2.183 | **2.000** | **0.183** [0.083, 0.283] | **-49.1s** (逐路径全优) | **0 / 0** |
| `ASC` (Aggarwal 等, EMNLP'23, `p=0.95`) | `MathMix-300` (`8, 4`) | — | 1.433 | **1.293** | **0.140** [0.103, 0.180] | **-18.3s** (逐路径全优) | **0 / 0** |
| `ESC-Sliding` (Li 等, ICLR'24, `w=3`) | `AIME-Frontier-80` (`32, 8`) | 85.0% (+3.93) | 6.675 | **3.400** | **3.275** [2.000, 4.713] | **-491.0s** | **0 / 0** |
| `ESC-Sliding` (Li 等, ICLR'24, `w=4`) | `AIME-Frontier-80` (`32, 8`) | 70.0% (+2.86) | 9.638 | **3.438** | **6.200** [4.388, 8.163] | **-1037.1s** | **0 / 0** |
| `ReASC` (Kim 等, Findings ACL'26, `Qwen2.5-PRM-7B`) | `AIME-Frontier-80` (`32, 8`) | 70.0% (+3.70) | 11.300 | **3.938** | **7.363** [5.138, 9.675] | **-925.7s** | **0 / 0** |
| `CISC` (Taubenfeld 等, Findings ACL'25, Causal) | `Olympiad-100` (`32, 8`) | — | 1.440 | **1.370** | **0.070** (因果在线权重) | — | **0 / 0** |

---

### 节点 4（§5 机制正交、信息格相变与跨学科验证）　白盒 `DeepConf` 复合 + $\mathcal L_0 \le \mathcal L_1 \le \mathcal L_2$ 消融

**表 4（白盒 `Qwen3-8B-FP8 × DeepConf` 正交复合汇总表，`B=8`）**
数据源：[`MATH-500 Level 5` 白盒实测](../results/pact_wp21/whitebox_aime/qwen3_8b_fp8_math500_l5_16k/wp21_whitebox_deepconf_summary.json)、[`AIME 2024–2025` 白盒实测](../results/pact_wp21/whitebox_aime/qwen3_8b_fp8/wp21_whitebox_deepconf_summary.json)。证明**轨内局部置信度截断（`DeepConf`）**与**轨间零过冲并行（`SharpPar`）**完全正交。

| 白盒基准与轨内流模式 (`Qwen3-8B-FP8`) | 母停止策略 | `Naive-Batch (B=8)` 过冲率 (额外 Token 浪费) | `Serial-Exact` 轮次 / 耗时 | `Static-Safe` ($\mathcal L_0$) 轮次 / 耗时 | **`SharpPar` ($\mathcal L_2$) 轮次 / 耗时 (串行加速比)** | 总 Token 节省 (`vs Full-H`) | `SharpPar` 过冲 / 失配 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `MATH-500 (Level 5)` (`60` 题, `H=16`, Unpruned) | `Seq-Select(0.45)` | 91.7% (+79.3%) | 4.20 / 1325.7s | 1.83 / 603.5s | **1.62 / 510.5s (`2.60×`)** | **63.54%** (`DeepConf` 单项 `0.0%`) | **0 / 0** |
| `MATH-500 (Level 5)` (`60` 题, `H=16`, `DeepConf η=0.9`) | `Seq-Select(0.45)` | 91.7% (+80.6%) | 4.20 / 1263.6s | 1.83 / 590.3s | **1.62 / 497.3s (`2.54×`)** | **65.25%** (`DeepConf` 单项 `5.11%`) | **0 / 0** |
| `MATH-500 (Level 5)` (`60` 题, `H=16`, `DeepConf η=0.9`) | `Seq-Select(0.35)` | 95.0% (+92.2%) | 3.63 / 1093.4s | 1.67 / 527.9s | **1.48 / 447.0s (`2.45×`)** | **69.93%** (`DeepConf` 单项 `5.11%`) | **0 / 0** |
| `MATH-500 (Level 5)` (`60` 题, `H=16`, `DeepConf η=0.9`) | `Exact-Select(0.35)` | 60.0% (+31.2%) | 9.90 / 2262.8s | 2.90 / 795.5s | **2.22 / 591.2s (`3.83×`)** | **37.77%** (vs $\mathcal L_0$ **-204.4s**) | **0 / 0** |
| `AIME 2024–2025` (`60` 题, `H=32`, Unpruned) | `Seq-Select(0.45)` | 83.3% (+29.4%) | 15.90 / 3654.4s | 4.38 / 1009.4s | **3.62 / 831.6s (`4.40×`)** | **48.20%** (vs $\mathcal L_0$ **-177.8s**) | **0 / 0** |
| `AIME 2024–2025` (`60` 题, `H=32`, Unpruned) | `Exact-Select(0.35)` | 88.3% (+14.2%) | 20.78 / 4615.1s | 6.78 / 1551.2s | **3.17 / 721.7s (`6.40×`)** | **34.59%** (vs $\mathcal L_0$ **-829.5s**) | **0 / 0** |

**表 5（三层信息格消融与解析相变实证表 · `AIME-Frontier-80` & `Omni-Horizon-60` 全 32 轨回放，`B=8`）**
数据源：[信息格回放表](../results/pact_wp21/stage4_reserve80/wp21_stage4_p2a_lattice.tsv)、[外部策略回放表](../results/pact_wp21/stage4_reserve80/wp21_stage4_p2a_external.tsv) 与 [受控干预分析](../results/pact_wp21/stage4_7_p1_rigor/wp21_p1_rigor_summary.json)。

| 评测基准、母策略与评分器 (`H=32, B=8`) | 主导相态（逐状态判据） | `Static-Safe` ($\mathcal L_0$) 轮次 | `Leader-Safe` ($\mathcal L_1$) 轮次 | **`SharpPar` ($\mathcal L_2$) 轮次** | $\Delta r(\mathcal L_0 - \mathcal L_2)$ [95% CI] | $\Delta r(\mathcal L_1 - \mathcal L_2)$ [95% CI] | 单步最大解锁增益 / 省时 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `AIME-Frontier-80` · `Seq-Select (τ=0.45, Unweighted)` | 单边截断主导（观测路径 $\mathcal L_1=\mathcal L_2$） | 4.613 | 2.488 | **2.488** | **2.125** [1.275, 3.088] | **0.000** [0.000, 0.000] | `+0` 槽 / vs $\mathcal L_0$ **-469.8s** |
| `AIME-Frontier-80` · `Seq-Select (τ=0.45, Qwen2.5-PRM-7B)` | 单边截断主导（观测路径 $\mathcal L_1=\mathcal L_2$） | 8.325 | 3.913 | **3.913** | **4.413** [3.213, 5.688] | **0.000** [0.000, 0.000] | `+0` 槽 / vs $\mathcal L_0$ **-784.8s** |
| `AIME-Frontier-80` · `Seq-Select (τ=0.35, Unweighted)` | 低门槛竞争激活（触发 $W_2$ 分离） | 3.725 | 2.425 | **2.338** | **1.388** [0.775, 2.088] | **0.088** [0.025, 0.175] | **`+2` 槽** / vs $\mathcal L_0$ **-269.1s** |
| `AIME-Frontier-80` · `Exact-Select (τ=0.35, Unweighted)` | 终层锁票+过门双竞争 | 5.338 | 3.613 | **3.288** | **2.050** [1.463, 2.675] | **0.325** [0.188, 0.488] | **`+5` 槽** / vs $\mathcal L_0$ **-327.6s** |
| `AIME-Frontier-80` · `VoteLock (Unweighted)` | 纯多簇竞速锁票 | 5.163 | 3.600 | **3.188** | **1.975** [1.413, 2.600] | **0.413** [0.263, 0.588] | **`+5` 槽** / vs $\mathcal L_0$ **-308.2s** |
| `Omni-Horizon-60` · `VoteLock (Unweighted)` | 高分歧长视界竞速 | 5.850 | 4.117 | **3.283** | **2.567** (`100%` 功效) | **0.833** (`100%` 功效) | **`+5` 槽** / vs $\mathcal L_0$ **-410.8s** |

- 解析判据按前缀状态逐点生效：在 `Seq-Select (τ=0.45, H=32, B=8)` 下，当路径深入均势竞争（如 $k=22, W_1=11$ 处贪心可达前缀 $(AB)^9ACAC$ 与 $(AB)^{11}$）时，`SharpPar` 仍严格优于 `Leader-Safe`（`2` vs `1`）；在 `AIME-Frontier-80` 实测轨迹上，样本提前由早拒与高门槛截断主导，故观测到 $\Delta r(\mathcal L_1 - \mathcal L_2) = 0$，恰与解析判据 100% 吻合。
- **跨学科非数学泛化与微秒级调度开销**：在 `GPQA-Diamond (198)`、`MMLU-Pro-STEM (200)`、`Omni-MATH-500`（双验证器 `Qwen2.5-PRM-7B` & `Llama-3.1-PRM-8B`）、`Omni-Cross-200`、`Omni-Homo-200` 等全量 `840,280` 格回放中保持 **`0` 失配、`0` 过冲**（[跨基准泛化报告](../results/pact_wp19/p4_generalization/P4_GENERALIZATION_REPORT.md)）；$H=8..128$ 单次 **`SharpPar`** CPU 计算耗时仅 **`0.04–0.26 ms`**（[微基准消融表](../results/pact_wp21/stage4_5_offline/wp21_stage4_5_ablations.tsv)）。

---

## 4. 正文、第 9 页 `Limitations`、附录与剥离边界

| 论文分区 | 收录内容（全部采用论文正式命名） | 篇幅与叙事角色 |
| :--- | :--- | :--- |
| **8 页正文** | 路径一四节点闭环（`Fig 1` 机制与 `Sharp Bound` 图、`Fig 2` 零过冲帕累托与信息格相变图、`Tab 1..Tab 5`） | 以通用零过冲并行调度为核心主轴，选择性解耦与三层信息格支撑理论深度 |
| **第 9 页 `Limitations`**（不占 8 页正文） | 1. **不可撤回同步批模型与异步流式取消的边界**：针对商业 API、批计费接口及无细粒度取消语义的服务，`b*` 给出协议级零浪费下界；若本地开源推理引擎支持在途 straggler 实时 abort，流式取消可进一步缓解长尾等待，并与附录 `Async-SlotPool`（消除批内木桶屏障）天然互补。<br>2. **规范化答案聚类与评分器可分性前提**：`HotpotQA-200` 开放多跳问答上通用 LLM Judge 错对得分重叠 `0.884 vs 0.856`，需回退至无重聚保守界 `Corollary 1a` 或任务专用验证器。<br>3. **严格因果在线评分前提**：全局事后 `min-max` 归一化破坏前缀不变性。<br>4. **同步轮次最优与事后随机墙钟最优的理论区分**：`[1,10,10,1]` 反例。 | 直陈理论前提与系统部署边界，定量细节指向附录 |
| **附录（Appendix A–C）** | **App A**：Clopper–Pearson LTT 独立风险校准背景与有限样本最小接受量边界 $n_{\min}$<br>**App B**：服务系统扩展——异构快慢模型次序统计量搭便车效应（`B=8` 慢模型附加开销降至 `0.58%`）与无屏障跨题异步槽位调度 **`Async-SlotPool`**（`C=8` 批吞吐从 `-43.0%` 提升至 `+52.1%`）<br>**App C**：检查点拓扑消融（`Dense` / `Even` / `Sparse` / `Dyadic`）、容忍非零过冲的 $\alpha$-风险谱与补充外部基线 | 正文仅以 1–2 句话索引 |
| **已剥离（不进论文）** | 跨题源短前缀预算线性预测器与学习选策器；同预算自适应算力分配与固定短视界策略的 `C100` 竞赛；含填充槽位的早期过渡切片 | 封存于历史研发记录与 `_archive_legacy_versions/` |
