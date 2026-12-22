# SharpPar · Parallelism Without Overshoot for Selective LLM Reasoning

**拟定英文题目（ACL 8 页正文 + 第 9 页 `Limitations`）**　*SharpPar: Parallelism Without Overshoot for Selective LLM Reasoning*

**核心科学问题（Research Question）**　*How much parallelism does early stopping actually allow?*

**核心定位（路径一 · 极值停机查询共享归约 + 极值覆盖理论 + 选择性信息几何深度）**　将串行早停规则直接并发部署时，逐条串行（`Serial-Exact`）面临高墙钟延迟，而固定批并发（`Naive-Batch`, `B=8`）在 `AIME-Frontier-80` 上造成 **`78/80` 题（`97.5%`）过冲、总计 `+425` 条冗余调用**（`AIME-Frontier-60` 上 **`57/60` 题、`95.0%`、总计 `+312` 条**）。本文刻画零过冲并行可派发条数的充要紧致界 **`Sharp Bound on Overshoot-Free Parallelism`**（`Safe Lookahead Radius` $d^*(h_k)$、`Maximum Safe Batch Size` $b^*(h_k)=\min(B, d^*(h_k))$），并证明为何指数级未来后缀空间在满足极值覆盖公理（Extremal-Suffix Coverage，统一常数规模 $|\mathcal E(h_k,t)|\le C=O(1)$）的策略族上坍缩为 $O(|D|)$ 极值停机查询共享归约，同时给出三条非平凡失效边界。**`SharpPar`** 在每个活跃前缀达到该紧致界，保持 **`0` 过冲、`0` 串行失配**与 **DP 最少同步轮次**；覆盖原生策略（`VoteLock`、原生 `ASC Beta(1,1)`、`ESC-Block`）与因果/单调适配策略（`ESC-Sliding`、`ReASC-Monotone`、`Causal-CISC`），并与白盒轨内剪枝 `DeepConf` 正交复合；同时通过赢家—作答解耦（$D_t \neq J_t$）、任意 $L \ge 1$ 单步—递归信息分离与三层因果信息格解析相变解释何时必须读取次席统计量 $W_2$（以及规则专属额外状态）：
$$\underbrace{\text{Static-Safe}}_{\text{Depth}} \;\leq\; \underbrace{\text{Leader-Safe}}_{\text{Depth + Leader}} \;\leq\; \underbrace{\mathbf{SharpPar}}_{\text{Sharp Bound}}.$$

---

## 1. 论文摘要（Abstract）

> How much parallelism does early stopping actually allow? Adaptive and selective test-time scaling cuts reasoning compute via sequential early-stopping rules, yet executing them `1-by-1` (`Serial-Exact`) incurs prohibitive wall-clock latency, whereas naive fixed-batch parallelism (`Naive-Batch`, `B=8`) irrevocably overshoots the serial stopping point on **78/80 (97.5%)** problems on `AIME-Frontier-80` (**+425** extra calls) and **57/60 (95.0%)** on `AIME-Frontier-60` (**+312** extra calls).
>
> We derive a sharp bound on how many reasoning trajectories can be sampled in parallel without overshooting the serial stopping point. We introduce **`SharpPar`**, a prefix-adaptive scheduler that attains this bound at every active prefix. While $b^*(h_k) = \min(B, t_{\min}(h_k) - k)$ defines the tight limit via the `Safe Lookahead Radius` $d^*(h_k) = t_{\min}(h_k) - k$, the non-trivial core is **Extremal-Suffix Coverage** (**Sharp Bound on Overshoot-Free Parallelism**): **`SharpPar`** provides a **shared reduction from exact parallel scheduling to extremal stopping queries**, collapsing an exponential continuation tree to $O(1)$ extremal probes per checkpoint ($O(|D|)$ total, sharing the same two closed-form probes across the cumulative-support selective family) with an explicit overshooting witness whenever one more call is issued, alongside three structural failure boundaries (runner-up triggers, non-causal global `min-max` rescaling, and zero-headroom block rules such as `ESC-Block`). Among all overshoot-free online schedulers, **`SharpPar`** achieves **DP-optimal synchronization rounds** over the discrete suffix tree while distinguishing round optimality from hindsight random wall-clock latency.
>
> On **`AIME-Frontier-80`** live `H=32, B=8` execution (`2,560` complete trajectories, `Seq-Select τ=0.45`), **`SharpPar`** maintains `0` overshoots and `0` serial mismatches, cutting synchronization rounds by **53.7%** (`5.51 → 2.55`) and live per-problem wall-clock wait by **526.2s (-36.9%, `p=0.0026`)** over `Static-Safe` ($\mathcal L_0$), while saving **28.8%** billed tokens (**27.6%** actual USD) over `Naive-Batch` (a separate naive binary-counting heuristic `Naive-Count` disagrees with `SharpPar`'s batch size on `181/204 = 88.7%` of batches). Across native external stopping rules (`VoteLock`, published `ASC Beta(1,1)` with per-sample checks, `ESC-Block`) and causal/monotone adaptations (`ESC-Sliding`, `ReASC-Monotone`, `Causal-CISC`), **`SharpPar`** exposes structural parallelism gaps—saving `6.20` rounds (`-1037.1s`) on `ESC-Sliding (w=4)` versus `0.0` on `ESC-Block (w=4)`, and cutting `ReASC-Monotone` at `B=4` by `6.29–6.76` rounds (`-633.0s` to `-746.7s`) vs `67.5%–70.0%` fixed-batch overshoot. Under throughput-modeled wall-clock replay on white-box `Qwen3-8B-FP8` (`H=32, B=8`), composing **`SharpPar`** with intra-trace `DeepConf (w8, η=0.9)` saves **72.0%–79.2%** total tokens on `MATH-500 (Level 5)` (`3.04×–3.43×` serial speedup, `DeepConf` alone `3.68%`), and reaches **51.0%** token savings (`4.18×`) with `DeepConf` or **6.40×** serial speedup (`34.6%` token savings, `Exact-Select 0.35` unpruned) on `AIME 2024–2025`.
>
> Finally, we characterize the exact information geometry of overshoot-free parallelism: in selective test-time scaling, winner lock ($D_t$) and selective determination ($J_t$) decouple in time, creating signed waiting cost ($C_V - C_S$) and lifting minimal one-step readout from 1D vote margin $(k, W_1 - W_2)$ to the irreducible 2D state $(k, W_1, W_2)$. Yet *the information sufficient for exact one-step parallelism can be insufficient for exact recursive state maintenance*: an arbitrary-$L$ labeled ambush construction proves that fixed Top-$L$ truncation and anonymous sorted histograms are insufficient, while the full labeled candidate-weight map $\{c \mapsto S_c\}$ (with arrival order when tie-breaking is order-sensitive) provides a sufficient right-congruent realization. Across $\text{Static-Safe} (\mathcal L_0) \le \text{Leader-Safe} (\mathcal L_1) \le \mathbf{SharpPar} (\mathcal L_2)$, our analytical phase-transition criterion predicts both unilateral truncation (`0/204` live at `2.55` rounds and `0/199` replay at `2.488` rounds on `Seq-Select 0.45`) and competitive runner-up regimes where reading $W_2$ saves up to **`1.633` rounds** (native `ASC Beta(1,1)` on `Omni-Horizon-60`), **`0.833` rounds** (`VoteLock`), and **`0.325` rounds** (`Exact-Select 0.35`); reading `ReASC-LTT`'s rule-specific extra state `(W_tot, n_valid)` yields a further **`3.313` rounds** over `Leader-Safe`.

---

## 2. 论文正式命名体系（脱离内部研发代号）

正文中统一使用以下标准学术术语与公开基准命名（与代码及冻结数据字段的精确映射见 [METHOD_ALIGNMENT_SHARPPAR.md §5](METHOD_ALIGNMENT_SHARPPAR.md)）：

- **核心概念与并行调度器**：
  - **`SharpPar`**（论文方法，亦居信息格顶层 $\mathcal L_2$，`Sharp Bound`）：在每个活跃前缀达到紧致零过冲上界的前缀自适应调度器（自然引入，不做生硬缩写展开）。
  - **`Sharp Bound on Overshoot-Free Parallelism`**（核心定理）：以极值后缀覆盖为核心的零过冲并行紧致界与 $O(|D|)$ 求解定理。
  - **`Maximum Safe Batch Size`** $b^*(h_k)$ / **`Safe Lookahead Radius`** $d^*(h_k)$：给定并发上限 $B$ 与活跃前缀 $h_k$ 时的最大安全批大小与距最早可达停机边界的距离 $t_{\min}(h_k) - k$。
  - **`Serial-Exact`**（$B=1$）：逐条串行执行已加停止证书的母策略（零浪费基准，高延迟）。
  - **`Static-Safe`**（$\mathcal L_0(k)$，`Depth`） / **`Leader-Safe`**（$\mathcal L_1(k, W_1)$，`Depth + Leader`）：仅读取深度或（深度 + 领先者权重）的历史可达安全并行界。
  - **`Naive-Batch`**（Fixed-$B$ Early-Stop）：固定批大小 $B$ 并发生成、仅在批边界早停的朴素并行基线。
  - **`Naive-Count`**（简易二元计数启发式，仅用于诊断对比）：忽略权重与选择性门槛、仅按二元票数估算批大小的启发式规则（在 `AIME-Frontier-80` 上与 `SharpPar` 有 `181/204 = 88.7%` 批大小不同、在 `71/80` 题前缀上会过冲）。
  - **`Full-Horizon`**（Full-$H$）：不早停、满额并发采满 $H$ 条候选轨迹的基线。
- **母停止策略与忠实度分档（严格对齐 `wp21_external_taxonomy.py`）**：
  - **`Native Original`（原版忠实复现）**：**`VoteLock`**（Li & Li, 2026）、**原生 `ASC`（`Beta(1,1), D=1..H, p=0.95`）**（Aggarwal 等, EMNLP 2023）与 **`ESC-Block`**（Li 等, ICLR 2024, Algorithm 1 不重叠窗口）。
  - **`Causal / Monotone Adaptation`（因果/单调协议适配）**：**`ESC-Sliding`**（Li 等, ICLR 2024 滑动窗口变体）、**`ReASC-Monotone`**（单调双阶段 `k=1` 与 `LTT` 变体，基于 Kim 等, Findings ACL 2026 与 `Qwen2.5-PRM-7B`）与 **`Causal-CISC`**（基于 Taubenfeld 等, Findings ACL 2025，在严格因果在线权重上接入早停门控；原版 `CISC` 为无早停门控的全局归一化加权投票）。
  - **选择性停止策略与白盒剪枝**：**`Exact-Select`**、**`Seq-Select`**（`2,4,6,12,18,24,32`）、**`Dyadic-Select`**（`2,4,8,16,32`）与白盒轨内剪枝 **`DeepConf`**（Fu 等, 2025）。
- **评分器与公开基准（正文 `H=32` 主表全部零题目重叠、零填充槽位）**：
  - 评分器：`Unweighted`、`Qwen2.5-PRM-7B`、`Qwen2.5-PRM-7B-Cal`、`Llama-3.1-PRM-8B`。
  - 基准：`AIME-Frontier-80` ($N=80, H=32$ 实机在线)、`AIME-Frontier-60` ($N=60, H=32$ 实机复现)、`Omni-Horizon-60` ($N=60, H=32$)、`CompMath-911` ($N=911, H=8$)、`AIME-HMMT'25` ($N=60, H=8$)、`MathMix-300` ($N=300, H=8$)、`Olympiad-100` ($N=100$，`H=16/8` 零填充；`H=32` 仅 `18/100` 题完整，不入 `H=32` 正文主表)、`GPQA-Diamond` ($N=198, H=8$)、`MMLU-Pro-STEM` ($N=200, H=8$)、白盒 `Qwen3-8B-FP8` **`MATH-500 (Level 5)`** ($N=60, H=32$，附 `H=16` 补充存档) 与 **`AIME 2024–2025`** ($N=60, H=32$)，以及 `HotpotQA-200`（`Limitations` 诊断）。

---

## 3. ACL 8 页正文主线四节点与实证总账

全文采用**双支柱紧凑结构**：理论支柱（极值覆盖坍缩 + 三条非平凡失效边界 + 选择性解耦与信息格相变）与实证支柱（实机盲测 + 原生/适配外部规则对照 + 白盒正交复合），所有正文主表仅采用 100% 完整视界轨迹（[零填充审计](../results/pact_wp21/stage4_7_p1_rigor/wp21_p1_rigor_summary.json)）。

### 节点 1（§2 核心定律 · `Theorem 1` & `Theorem 2`）　极值后缀覆盖坍缩、失效边界与 DP 轮次最优性

尽管 $b^*(h_k) = \min(B, \min_z T_D(h_k \oplus z) - k)$ 在定义上刻画了紧致零过冲上界，**真正的计算难点在于为何指数级未来后缀空间 $\mathcal Z_{H-k}$ 能被闭式求解，以及何时不能**。
- **定理 1（`Sharp Bound on Overshoot-Free Parallelism` · 极值后缀覆盖与共享归约）**：*SharpPar provides a shared reduction from exact parallel scheduling to extremal stopping queries.* 若母策略执行器 $T_D$ 满足前缀代表元稳定（`Lemma 1`）与**统一常数规模极值后缀覆盖（$|\mathcal E(h_k, t)| \le C = O(1)$）**，则无需为每条停止规则单独求解完整指数级后缀搜索与 DP 调度问题：只需向 `ExtremalClosureRule` 提供停止谓词与常数规模极值后缀探针（累积支持度 $(W_1, W_2)$ 规则族直接共用同一对闭式探针——全零拒答 $R_{\text{rej}}$ 与领先簇满分 $R_{\text{acc}}$，总复杂度 $O(|D|)$），即可精确求出 `Safe Lookahead Radius` $d^*(h_k) = t_{\min}(h_k) - k$ 与 `Maximum Safe Batch Size` $b^*(h_k) = \min(B, d^*(h_k))$。凡 $b^*(h_k) < \min(B, H-k)$ 处多发 `1` 条，即存在显式合法后缀发生过冲（`320` 组离散树穷举 Oracle `56,448` 节点 **`0` 失配**，跨基准回放逾 **`290` 万格 `0` 失配 / `0` 过冲**，见 [安全并行离线验证](../results/pact_wp19/p2_safe_parallel/P2_SAFE_PARALLEL_REPORT.md)）。
  - **三条非平凡失效/退化边界**：① **次席触发反例**（单簇单调 $\not\Rightarrow$ 极值覆盖：如“$W_2 \ge 1$ 即停机”在 $H=3$ 上双极值给出 $3$ 而真实 $b^*=2$）；② **非因果全局重标定失效**（全局 `min-max` 归一化拉伸内部得分，破坏端点单调性与前缀不变性，见 `CISC` 反例见证）；③ **块对齐零自适应空间**（如原版 `ESC-Block (w=4)` 的检查点与窗口长度刚性绑定，致 `Static-Safe = SharpPar = 3.475`，自适应增益为 `0.0`）。
  - *Remark（有界因果权重必要性）*：若允许单条后续轨迹赋予无界正权重（$+\infty$）且每步检查，则任意活跃前缀均可能被下一条轨迹一步跨过门槛而停机，此时严格零过冲退化为串行（$b^*(h_k)=1$）。本文全部结论均在有界因果权重 $\tilde v_i \in [0, 1]$ 下成立。
- **定理 2（DP 同步轮次最优与调用—轮次—墙钟三分界）**：由边缘单调性 $k_1 + b^*(h_{k_1}) \le k_2 + b^*(h_{k_2})$，贪心执行 **`SharpPar`** 在离散后缀树上精确达到后向归纳 DP 最少同步轮次（`144` 棵树最坏与期望轮次差均为 **`0.0`**）；同时以 $L=[1, 10, 10, 1], B=2, T_D=4$ 反例（贪心 `[2,2]` 2 轮 `20s` vs 非贪心 `[1,2,1]` 3 轮 `12s`）严格界定在线未知单条耗时下的同步轮次最优性。

---

### 节点 2（§3 理论深度 · `Proposition 1` & `Theorem 3`）　选择性解耦与三层信息格相变

揭示为何零过冲并行并非“只需数票”（[带符号分解实证](../results/pact_wp17/dir_a/DIR_A_REPORT.md)、[信息格与最小性统一验证](../results/pact_wp21/stage4_8_theory_unification/wp21_theory_unification_summary.json)）：
1. **赢家—作答解耦与带符号等待成本（`Proposition 1`）**：选择性门槛 $T = (H+m)\tau$ 使赢家锁定（$D_t$）与选择性停机（$J_t$）解耦，满足逐路径恒等式 $C_V - C_S = \sum_{t<L} d_t[\mathbf 1\{J_t,\neg D_t\} - \mathbf 1\{D_t,\neg J_t\}]$（`126,880` 组审计误差 **`0.0`**）。**等待成本**衡量沿实际路径还要走多远，而**安全前瞻半径 $d^*(h_k)$** 取决于一切可达后缀最早停在哪里（如 `Exact-Select` $H=7, k=4, T=5$ 前 `4` 票全 `A` 时，后续无效轨造成 `3` 轮锁后等待，而每步下一条有效 `A` 即可停机，致 $b^*=1$）。

**表 1（选择性解耦起点表 · 同一固定门槛 `2→4→6→8, τ=0.6368, m=1.0`）**

| 评测基准（题数） | 机制相态特征 | `VoteLock` 节省 | `Exact-Select` 节省 | 早拒省 / 锁后等过门 (pp) | 净停机差 $(C_V - C_S)/C_H$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `GPQA-Diamond` (`198`) | 高早拒相态（赢家未定先拒答） | 11.14% | **43.74%** | +33.69 / -1.09 | **+32.60 pp** |
| `CompMath-911` (`911`) | 均衡混合相态 | 17.51% | **24.93%** | +16.47 / -9.05 | **+7.42 pp** |
| `AIME-HMMT'25` (`60`) | 高等待相态（赢家早锁仍需攒票过门） | — | — | 锁后等待占主导 | **-13.57 pp** |

2. **单步读出最小性与任意 $L$ 带标签伏击（`Theorem 3.1–3.2`）**：累积支持度策略族内（`297,420` 状态 `0` 失配），纯 `VoteLock` 坍缩至 1D 票差 $(k, W_1 - W_2)$（`0` 碰撞）；加入选择性门槛后，1D 票差产生 **`120–264` 次碰撞**、丢弃 $W_2$ 产生 **`546` 次碰撞**、丢弃 $W_1$ 产生 **`1,820` 次**、丢弃 $k$ 产生 **`5,804` 次**——证明 $(k, W_1, W_2)$ 充要且坐标不可约。然而在跨步递推中，**对任意固定正整数 $L \ge 1$**，前缀 $h=(A_1,\dots,A_L,X)$ 与 $h'=(A_1,\dots,A_L,Y)$（`VoteLock`、单位权重、$H=L+8$、$B \ge 3$）共享相同的 Top-$L$ 状态、单步读出 $(L+1, 1, 1, \text{False})$ 与**匿名排序簇权重直方图** $(1,\dots,1)$，却在追加 $(X,X)$ 后精确分裂为 $b^* = (2, 3)$（已验证 $L \in \{1,2,3,4,5,8,13,25,50\}$）。这确立了 *The information sufficient for exact one-step parallelism can be insufficient for exact recursive state maintenance*：固定 Top-$L$ 截断与匿名排序直方图均**不充分**，而**完整带标签候选权重映射 $\{c \mapsto S_c\}$**（平局敏感时附首次出现次序）是一个**充分**的右同余实现（不排除剪枝已淘汰死簇等其它等价无损压缩表示）。
3. **三层信息格与逐状态解析相变（`Theorem 3.3`）**：$\text{Static-Safe} (\mathcal L_0) \le \text{Leader-Safe} (\mathcal L_1) \le \mathbf{SharpPar} (\mathcal L_2)$。基于历史相容最小存活次席下界 $W_2^{\min}(k, W_1)$ 的解析判别式在全部测试基准实现 **`100%` 命中（`sep_match = 1.0`）**，统一解释了单边截断相态（$\mathcal L_1 = \mathcal L_2$）与强次席竞争相态（$\mathcal L_1 < \mathcal L_2$）。

---

### 节点 3（§4 核心主实验）　实机在线盲测 + 原生/适配外部停止器对照

**表 2（旗舰在线盲测表 · `AIME-Frontier-80` 与 `AIME-Frontier-60` 实机 `H=32, B=8` 并发盲测）**
数据源：[`AIME-Frontier-80` 实测总账](../results/pact_wp21/stage4_reserve80/wp21_stage4_master_summary.json)（`2,560` 条完整 `H=32` 轨迹）与 [`AIME-Frontier-60` 复现总账](../results/pact_wp20/wp20_phase3_master_summary.json)。

| 在线盲测基准与并行调度器 (`H=32, B=8`) | 均派发调用 (均多发) | 过冲题数 / 串行失配 | 同步轮次 ↓ | 实机单题墙钟等待 Mean / P50 / P95 (s) ↓ | 含重试计费总 Token | 实际总计费 USD ↓ | 覆盖 / 风险 / C100 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`AIME-Frontier-80` (`n=80`, 母策略 `Seq-Select τ=0.45`)** | | | | | | | |
| `Full-Horizon (8×4)` | 32.00 (0.00) | 0/80 / 0 | 4.00 | 1218.6 / 1147.3 / 2572.4 | 27.54M | \$40.30 | 87.5% / 11.43% / 77.5 |
| `Naive-Batch (B=8)` | 11.80 (**+5.31**) | **78/80 (97.5%, 总 +425)** / — | 1.48 | 542.3 / 314.0 / 2129.3 | 13.79M | \$21.04 | 87.5% / 11.43% / 77.5 |
| `Static-Safe` ($\mathcal L_0$) | 7.49 (0.00) | 0/80 / 0 | 5.51 | 1426.5 / 139.0 / 6965.8 | 10.79M | \$17.17 | 88.8% / 11.27% / 78.8 |
| **`SharpPar` ($\mathcal L_2 = b^*$, Ours)** | **6.53 (0.00)** | **0/80 / 0** | **2.55** | **900.3 / 128.7 / 3851.6** | **9.82M** | **\$15.24** | 88.8% / 12.68% / 77.5 |
| *配对净收益与诊断注记* | *零额外浪费* | *另：`Naive-Count` 与 `b*` 有 `181/204 (88.7%)` 批大小不同（`71/80` 题会过冲）* | **`-2.96` 轮** (`p=1.3e-5`, `-53.7%`) | **`-526.2s` (`-36.9%`, `p=0.0026`)** | **`-28.8%` vs `Naive-Batch`** (`p=1.8e-5`) | **`-27.6%` vs `Naive-Batch`** (`-62.2%` vs `Full`) | *`L1 vs L2` 为 `0/204`（单边截断相态）* |
| **`AIME-Frontier-60` (`n=60`, 母策略 `Dyadic-Select τ=0.40`)** | | | | | | | |
| `Static-Safe` ($\mathcal L_0$) | 5.70 (0.00) | 0/60 / 0 | 4.03 | 1251.9 / — / 7035.5 | 5.98M | \$9.81 | 88.3% / 3.77% / 85.0 |
| **`SharpPar` ($\mathcal L_2 = b^*$, Ours)** | **5.65 (0.00)** | **0/60 / 0** | **2.08** | **739.1 / — / 3014.6** | **5.79M** | **\$9.34** | 88.3% / 3.77% / **85.0** |
| *配对净收益与 `Naive-Batch` 对照* | *`0.00` vs `+5.20`* | *`Naive-Batch`: **57/60 (95.0%, 总 +312)**；`Naive-Count` 批差 `111/125 (88.8%)`* | **`-1.95` 轮** (`-48.4%`) | **`-512.8s` (`-41.0%`, `p=0.0118`)** | **`-29.9%` vs `Naive-Batch`** (`p=8.0e-6`) | **`-29.4%` vs `Naive-Batch`** | *+3.33 C100 vs `H=8`* |

- **零过冲帕累托占优（[帕累托前沿数据](../results/pact_wp21/stage4_reserve80/wp21_stage4_p2a_pareto.tsv)）**：在 `0%` 过冲约束下，**`SharpPar`** 严格击败事后全知（Hindsight Oracle）搜索出的最优静态日程（`Seq-Select(0.45)`: `2.49` vs `2.80` 轮 / `796.9s` vs `942.9s`；`Exact-Select(0.35)`: `3.29` vs `5.20` 轮 / `941.7s` vs `1253.3s`）。

**表 3（外部停止规则共享归约主表 · 显式标明原版忠实度与结构差异）**
数据源：[长视界外部策略表](../results/pact_wp21/stage4_reserve80/wp21_stage4_p2a_external.tsv)、[跨基准外部策略表](../results/pact_wp21/stage4_5_offline/wp21_stage4_5_baselines.tsv)（`ASC Beta(1,1)` 稠密检查已固化进 `scripts/run_wp21_stage4_5_suite.py`）。

| 外部停止规则与文献 | 忠实度分档 | 基准 (`H, B`) | `Naive-Batch` 过冲题率 (均多发) | `Static-Safe` ($\mathcal L_0$) | `Leader-Safe` ($\mathcal L_1$) | **`SharpPar` ($\mathcal L_2$)** | $\Delta r(\mathcal L_0 - \mathcal L_2)$ / $\Delta r(\mathcal L_1 - \mathcal L_2)$ | 省时 $\Delta\text{Wait}$ (vs $\mathcal L_0$) | 过冲 / 失配 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `VoteLock` (Li & Li, 2026, `PRM-7B`) | `Native` | `AIME-Frontier-80` (`32, 8`) | 92.5% (+4.19) | 7.313 | 4.313 | **4.100** | **3.213** / **0.213** | **-436.3s** | **0 / 0** |
| **`ASC` (`Beta(1,1), D=1..H, p=0.95`)** | `Native` | `Omni-Horizon-60` (`32, 8`) | — | 7.183 | 4.717 | **3.083** | **4.100** / **1.633** `[0.717, 2.717]` | **-594.5s** (vs $\mathcal L_1$: **-198.0s**) | **0 / 0** |
| **`ASC` (`Beta(1,1), D=1..H, p=0.95`)** | `Native` | `MathMix-300` (`8, 4`) | — | 1.983 | 1.597 | **1.343** | **0.640** / **0.253** `[0.190, 0.317]` | **-49.9s** (vs $\mathcal L_1$: **-11.1s**) | **0 / 0** |
| **`ESC-Block` (`w=4`)** (Li 等, ICLR'24, Alg. 1) | `Native` | `AIME-Frontier-80` (`32, 8`) | 62.5% (+2.50) | 3.475 | — | **3.475** | **`0.000`**（块对齐零自适应空间） | `0.0s` | **0 / 0** |
| **`ESC-Sliding` (`w=4`)** (Li 等, ICLR'24 变体) | `Adapted` | `AIME-Frontier-80` (`32, 8`) | 70.0% (+2.86) | 9.638 | — | **3.438** | **`6.200`** `[4.388, 8.163]` | **-1037.1s** | **0 / 0** |
| `ESC-Sliding` (`w=3`) (Li 等, ICLR'24 变体) | `Adapted` | `AIME-Frontier-80` (`32, 8`) | 85.0% (+3.93) | 6.675 | — | **3.400** | **3.275** `[2.000, 4.713]` | **-491.0s** | **0 / 0** |
| `ReASC_native_k1` (`PRM-7B`, `B=4`¹) | `Adapted` | `AIME-Frontier-80` (`32, 4`) | **70.0% (+1.73)** | 10.675 | 7.275 | **4.388** | **6.288** / **2.888**⁴ | **-633.0s** | **0 / 0** |
| `ReASC_LTT` (`PRM-7B`, `B=4`¹) | `Adapted` | `AIME-Frontier-80` (`32, 4`) | **67.5% (+1.30)** | 11.300 | 7.525 | **4.538** | **6.763** / **2.988**⁴ | **-746.7s** | **0 / 0** |
| `ReASC_LTT` (`PRM-7B`, `B=8`) | `Adapted` | `AIME-Frontier-80` (`32, 8`) | 70.0% (+3.70) | 11.300 | 7.250 | **3.938** | **7.363** / **3.313**⁴ `[1.775, 5.013]` | **-925.7s** | **0 / 0** |
| `Causal-CISC` (`τ=0.75, D=2..32`, 在线因果权重²) | `Adapted` | `AIME-Frontier-80` (`32, 8`) | **96.3% (+5.43)** | 2.475 | — | **1.763** | **0.713** `[0.075, 1.650]`（`0/80` 填充） | **-29.3s** | **0 / 0** |

> ¹ `B=4` 直接呼应 `ReASC` 原文（Kim 等, ACL Findings 2026）附录 G.6 的批大小 4 并行实验设定，揭示即便在 `B=4` 下固定批仍产生 `67.5%–70.0%` 过冲。  
> ² 原版 `CISC`（Taubenfeld 等, ACL Findings 2025）不含早停门控且使用全批归一化；此处 `Causal-CISC` 仅在其严格因果在线权重上接入早停阈值，并切换到零填充的 `AIME-Frontier-80`（逐样本检查 `D=2..32` 写入 `wp21_stage4_p2a_external.tsv`；稀疏检查点 `D={2,4,6,12,18,24,32}` 同样 `0/80` 填充、`1.438 → 1.413`、`0 / 0`；而 `Olympiad-100` 在 `H=32` 仅 `18/100` 题完整且访问 `1/100` 填充槽位，不入正文 `H=32` 主表）。  
> ³ 针对固定停止器 `ASC Beta(1,1)`，任何正确且紧致的专用概率反演算法在数学上必然与 `SharpPar` 给出完全一致的 $b^*(h_k)$（零松弛唯一性）；`SharpPar` 的优势在于将最优并行调度统一归约为极值停机查询，消除了为每条规则单独求解完整调度问题的开销（且累积支持度 $(W_1, W_2)$ 规则族共用同一对闭式极值探针）。  
> ⁴ `ReASC` 相对 `Leader-Safe` 的 `2.888–3.313` 轮收益源于读取 `ReASC` 规则专属额外状态 `(W_tot, n_valid)`，**而非读取次席统计量 $W_2$**（反例单测 `test_reas_gain_beyond_w2_uses_wtot_and_nvalid`）。

---

### 节点 4（§5 白盒正交复合、信息格相变与跨学科泛化）

**表 4（白盒 `Qwen3-8B-FP8 × DeepConf` 正交复合汇总表，全 `H=32, B=8` 统一口径）**
数据源：[`MATH-500 L5 H=32`](../results/pact_wp21/whitebox_aime/qwen3_8b_fp8_math500_l5_16k/wp21_whitebox_deepconf_summary.json)、[`AIME 2024–2025 H=32`](../results/pact_wp21/whitebox_aime/qwen3_8b_fp8/wp21_whitebox_deepconf_summary.json)（`H=16` 补充切片存放在 [`wave16_eval_archive/whitebox_deepconf_orthogonal_schedulers.tsv`](../results/pact_wp21/whitebox_aime/qwen3_8b_fp8_math500_l5_16k/wave16_eval_archive/whitebox_deepconf_orthogonal_schedulers.tsv)）。  
**口径说明**：本表耗时为基于单流 L4 吞吐率（`effective_output_tokens / stream_tok_s`）的**估算墙钟时间**，区别于表 2 的**实机在线墙钟等待**。

| 白盒基准与轨内流模式 (`Qwen3-8B-FP8, H=32, B=8`) | 母停止策略 | `Naive-Batch` 过冲率 (Token 浪费) | `Serial-Exact` 轮次 / 估算耗时 | `Static-Safe` ($\mathcal L_0$) 轮次 / 估算耗时 | **`SharpPar` ($\mathcal L_2$) 轮次 / 估算耗时 (串行加速比)** | 总 Token 节省 (`vs Full-32`) | 过冲 / 失配 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `MATH-500 (L5)` (`60` 题, Unpruned) | `Seq-Select(0.45)` | 88.3% (+47.5%) | 6.13 / 2156.8s | 1.92 / 652.0s | **1.82 / 608.6s (`3.54×`)** | **70.71%** (`DeepConf` 单项 `0.0%`) | **0 / 0** |
| `MATH-500 (L5)` (`60` 题, `DeepConf w8, η=0.9`) | `Seq-Select(0.45)` | 88.3% (+49.6%) | 6.00 / 2061.9s | 1.90 / 644.0s | **1.80 / 600.6s (`3.43×`)** | **72.00%** (`DeepConf` 单项 `3.68%`) | **0 / 0** |
| `MATH-500 (L5)` (`60` 题, `DeepConf w8, η=0.9`) | `Seq-Select(0.35)` | 93.3% (+68.7%) | 4.60 / 1529.6s | 1.68 / 547.2s | **1.58 / 503.8s (`3.04×`)** | **79.23%** (`DeepConf` 单项 `3.68%`) | **0 / 0** |
| `MATH-500 (L5)` (`60` 题, `DeepConf w8, η=0.9`) | `Exact-Select(0.35)` | 80.0% (+18.2%) | 19.20 / 4564.5s | 5.20 / 1545.9s | **3.38 / 961.9s (`4.75×`)** | **38.01%** (vs $\mathcal L_1$ `3.68` 省 `0.30` 轮) | **0 / 0** |
| `AIME 2024–2025` (`60` 题, Unpruned) | `Seq-Select(0.45)` | 83.3% (+29.4%) | 15.90 / 3654.4s | 4.38 / 1009.4s | **3.62 / 831.6s (`4.40×`)** | **48.20%** (vs $\mathcal L_0$ `-177.8s`) | **0 / 0** |
| `AIME 2024–2025` (`60` 题, `DeepConf w8, η=0.9`) | `Seq-Select(0.45)` | 83.3% (+29.5%) | 15.77 / 3459.6s | 4.37 / 1005.5s | **3.60 / 827.7s (`4.18×`)** | **50.97%** (`DeepConf` 单项 `5.16%`) | **0 / 0** |
| `AIME 2024–2025` (`60` 题, Unpruned) | `Exact-Select(0.35)` | 88.3% (+14.2%) | 20.78 / 4615.1s | 6.78 / 1551.2s | **3.17 / 721.7s (`6.40×`)** | **34.59%** (vs $\mathcal L_0$ `-829.5s`) | **0 / 0** |

**表 5（三层信息格消融与解析相变实证表 · 区分实机 vs 回放，及 $W_2$ vs 规则专属额外状态，`B=8`）**
数据源：[实机总账](../results/pact_wp21/stage4_reserve80/wp21_stage4_master_summary.json)、[信息格回放表](../results/pact_wp21/stage4_reserve80/wp21_stage4_p2a_lattice.tsv)、[外部策略回放表](../results/pact_wp21/stage4_reserve80/wp21_stage4_p2a_external.tsv)、[Stage 4.5 外部表](../results/pact_wp21/stage4_5_offline/wp21_stage4_5_baselines.tsv) 与 [受控干预分析](../results/pact_wp21/stage4_7_p1_rigor/wp21_p1_rigor_summary.json)。

| 评测基准、母策略与评分器 (`H=32, B=8`) | 额外状态机制 / 主导相态 | `Static-Safe` ($\mathcal L_0$) | `Leader-Safe` ($\mathcal L_1$) | **`SharpPar` ($\mathcal L_2$)** | $\Delta r(\mathcal L_0 - \mathcal L_2)$ [95% CI] | $\Delta r(\mathcal L_1 - \mathcal L_2)$ [95% CI] | 单步最大解锁 / 省时 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `AIME-Frontier-80` · `Seq-Select (τ=0.45)` **实机在线** | 单边截断（**`0/204` 分歧**，`900.3s`） | 5.513 | 2.550 | **2.550** | **2.963** (`p=1.3e-5`) | **0.000** | 实机 vs $\mathcal L_0$ **-526.2s** |
| `AIME-Frontier-80` · `Seq-Select (τ=0.45, Unweighted)` **回放** | 单边截断（**`0/199` 分歧**，`796.9s`） | 4.613 | 2.488 | **2.488** | **2.125** [1.275, 3.088] | **0.000** [0.000, 0.000] | `+0` 槽 / vs $\mathcal L_0$ **-469.8s** |
| `AIME-Frontier-80` · `Seq-Select (τ=0.45, PRM-7B)` 回放 | 单边截断（观测路径 $\mathcal L_1=\mathcal L_2$） | 8.325 | 3.913 | **3.913** | **4.413** [3.213, 5.688] | **0.000** [0.000, 0.000] | `+0` 槽 / vs $\mathcal L_0$ **-784.8s** |
| `AIME-Frontier-80` · `Seq-Select (τ=0.35, Unweighted)` | **$W_2$ 激活**：低门槛竞争 | 3.725 | 2.425 | **2.338** | **1.388** [0.775, 2.088] | **0.088** [0.025, 0.175] | **`+2` 槽** / vs $\mathcal L_0$ **-269.1s** |
| `AIME-Frontier-80` · `Exact-Select (τ=0.35, Unweighted)` | **$W_2$ 激活**：终层锁票+过门双竞争 | 5.338 | 3.613 | **3.288** | **2.050** [1.463, 2.675] | **0.325** [0.188, 0.488] | **`+5` 槽** / vs $\mathcal L_0$ **-327.6s** |
| `AIME-Frontier-80` · `VoteLock (Unweighted)` | **$W_2$ 激活**：纯多簇竞速锁票 | 5.163 | 3.600 | **3.188** | **1.975** [1.413, 2.600] | **0.413** [0.263, 0.588] | **`+5` 槽** / vs $\mathcal L_0$ **-308.2s** |
| `Omni-Horizon-60` · `VoteLock (Unweighted)` | **$W_2$ 激活**：高分歧长视界竞速 | 5.850 | 4.117 | **3.283** | **2.567** (`100%` 功效) | **0.833** (`100%` 功效) | **`+5` 槽** / vs $\mathcal L_0$ **-410.8s** |
| **`Omni-Horizon-60` · 原生 `ASC Beta(1,1)`** (`D=1..32`) | **$W_2$ 激活**：稠密后验强次席竞争 | 7.183 | 4.717 | **3.083** | **4.100** [2.300, 6.133] | **1.633** [0.717, 2.717] | vs $\mathcal L_1$ **-198.0s** |
| **`AIME-Frontier-80` · `ReASC_LTT (PRM-7B)`** *(另列)* | **额外状态 `(W_tot, n_valid)`**（非 $W_2$） | 11.300 | 7.250 | **3.938** | **7.363** [5.138, 9.675] | **3.313** [1.775, 5.013] | vs $\mathcal L_0$ **-925.7s** |

- **跨学科非数学泛化与微秒级调度开销**：在 `GPQA-Diamond (198)`、`MMLU-Pro-STEM (200)`、`Omni-MATH-500`（双验证器）、`Omni-Cross-200`、`Omni-Homo-200` 等全量 `840,280` 格回放中保持 **`0` 失配、`0` 过冲**（[跨基准泛化报告](../results/pact_wp19/p4_generalization/P4_GENERALIZATION_REPORT.md)）；`H=8..128` 下 `b_star_S` 单次 CPU 中位耗时仅 **`0.057–0.143 ms`**（P95 `0.147–0.374 ms`，[微基准消融表](../results/pact_wp21/stage4_5_offline/wp21_stage4_5_ablations.tsv)）。

---

## 4. Related Work 核心边界切分（起稿定调）

| 最相关先例 | 核心贡献与重叠 | **`SharpPar` 的四条独立边界** |
| :--- | :--- | :--- |
| **`Li & Li (2026)`** ([arXiv:2610.01014](https://arxiv.org/abs/2610.01014), *From Discovery to Decision*) | 提出纯投票固定预算下的可恢复性阈值、终层赢家锁定证书（`VoteLock`）及微批执行讨论 | ① **保持任意给定串行停止器的首次停机点**（含非终层早停与外部规则），而非仅终层多数赢家；② **选择性拒答解耦**（$D_t \neq J_t$ 与带符号等待税 $C_V - C_S$）；③ **信息充分性与最小性理论**（1D→2D 相变与 Myhill–Nerode 潜伏簇伏击）；④ **极值覆盖失效边界、实机 USD/墙钟盲测与白盒正交复合** |
| **`ReASC`** (Kim 等, [ACL Findings 2026](https://aclanthology.org/2026.findings-acl.1085/), App. G.6) | 可靠性加权自适应自洽，并在附录 G.6 验证批大小 `B=4` 并行生成 | `B=4` 固定批在 `AIME-Frontier-80` 上仍导致 **`67.5%–70.0%` 过冲**；**`SharpPar`** 以紧致零过冲上界消除全部过冲并相对 `Static-Safe` 省 **`6.29–6.76` 轮 / `633–747s`** |
| **`ESC` / `ASC`** (Li 等, ICLR'24; Aggarwal 等, EMNLP'23) | 提出窗口一致早停与 Dirichlet 后验早停 | **`SharpPar`** 将最优零过冲并行调度统一归约为 $O(|D|)$ 极值停机查询并揭示 **`ESC-Block (0.0)` vs `ESC-Sliding (6.20)`** 的结构性差异，同时在原生 `ASC Beta(1,1)` 上严格验证 `Leader-Safe → SharpPar` 增益（`-1.633` 轮） |
| **保守并行离散事件仿真** (Fujimoto, CACM 1990) | 基于最早可能事件的安全前瞻（lookahead）机制先例 | 将保守前瞻重构为随机推理早停规则的**极值后缀覆盖问题**，导出最小充分前缀统计量与 DP 轮次最优性 |

---

## 5. 正文、第 9 页 `Limitations`、附录与剥离边界

| 论文分区 | 收录内容（全部采用论文正式命名） | 篇幅与叙事角色 |
| :--- | :--- | :--- |
| **8 页正文** | 路径一四节点双支柱（`Fig 1` 极值覆盖与失效边界图、`Fig 2` 零过冲帕累托与信息格相变图、`Tab 1..Tab 5`） | 以 *How much parallelism does early stopping actually allow?* 破题，保留 **`SharpPar`** 为绝对主角 |
| **第 9 页 `Limitations`**（不占 8 页正文） | 1. **不可撤回同步批模型与异步流式取消边界**：针对商业 API 与批计费接口给出协议级零浪费下界；若本地开源引擎支持实时 abort straggler，则与附录 `Async-SlotPool` 天然互补。<br>2. **规范化答案聚类与评分器可分性前提**：`HotpotQA-200` 通用 LLM Judge 错对得分重叠 `0.884 vs 0.856`，需回退保守界 `Corollary 1a`。<br>3. **严格因果在线评分前提**：全局事后 `min-max` 归一化破坏前缀不变性。<br>4. **同步轮次最优 vs 事后随机墙钟最优区分**：`[1,10,10,1]` 反例。 | 直陈理论前提与系统部署边界 |
| **附录（Appendix A–C）** | **App A**：Clopper–Pearson LTT 风险校准背景与 $n_{\min}$<br>**App B**：异构快慢模型搭便车效应与跨题异步槽位池 **`Async-SlotPool`**（`C=8` 吞吐 `-43.0% → +52.1%`）<br>**App C**：检查点拓扑消融、$\alpha$-过冲风险谱、白盒 `H=16` 补充存档与 `Naive-Count` 启发式诊断 | 正文仅 1–2 句话索引 |
| **已剥离（不进论文）** | 跨题源短前缀预算线性预测器与学习选策器；同预算 `C100` 竞赛；含填充槽位的早期过渡切片（含 `Olympiad-100` 在 `H=32` 下的结果） | 封存于 `_archive_legacy_versions/` |

---

## 6. Writing-Agent Quick Manifest（论文起稿即插即用索引）

| 论文单元 | 唯一真源（相对 `SharpPar/`） | 必须遵守的口径与禁止混淆项 |
| :--- | :--- | :--- |
| **`Theorem 1` & `2`、`Prop 1`、`Theorem 3`** | [METHOD_ALIGNMENT_SHARPPAR.md](METHOD_ALIGNMENT_SHARPPAR.md) · [`sharp_parallel.py`](../src/sharppar/parallel/sharp_parallel.py) · [`formal_theory_wp21.py`](../src/sharppar/parallel/formal_theory_wp21.py) · [`wp21_theory_unification.py`](../src/sharppar/parallel/wp21_theory_unification.py) | 统一常数规模 $|\mathcal E(h_k,t)| \le C=O(1)$；紧致性见证须限定 $b^*(h_k)<\min(B,H-k)$；任意 $L$ 分离只证 Top-$L$/匿名直方图不充分 + 带标签映射充分（不证不存在等价压缩） |
| **`Tab 1`（选择性解耦）** | [DIR_A_REPORT.md](../results/pact_wp17/dir_a/DIR_A_REPORT.md) | 固定 `2→4→6→8, τ=0.6368, m=1.0`；区分等待距离与安全前瞻半径 $d^*(h_k)$ |
| **`Tab 2`（实机在线盲测）** | [wp21_stage4_master_summary.json](../results/pact_wp21/stage4_reserve80/wp21_stage4_master_summary.json) · [wp20_phase3_master_summary.json](../results/pact_wp20/wp20_phase3_master_summary.json) | 禁止把 `Naive-Count` (`181/204 = 88.7%`) 写成 `Naive-Batch` 停机失配（真实过冲 `78/80 = 97.5%` / `57/60 = 95.0%`）；显式标注为**实机在线墙钟等待** |
| **`Tab 3`（外部停止规则）** | [wp21_stage4_p2a_external.tsv](../results/pact_wp21/stage4_reserve80/wp21_stage4_p2a_external.tsv) · [wp21_stage4_5_baselines.tsv](../results/pact_wp21/stage4_5_offline/wp21_stage4_5_baselines.tsv) · [external_method_taxonomy.tsv](../results/pact_wp21/stage4_8_theory_unification/external_method_taxonomy.tsv) | `ESC-Block` 为 `Native`，`ESC-Sliding` 为 `Adapted`；`Causal-CISC` 必须取零填充 `AIME-Frontier-80`（禁取 `Olympiad-100 H=32`）；`ASC` 正确年份为 **EMNLP 2023** |
| **`Tab 4`（白盒 `DeepConf` 正交复合）** | [MATH-500 L5 `H=32`](../results/pact_wp21/whitebox_aime/qwen3_8b_fp8_math500_l5_16k/wp21_whitebox_deepconf_summary.json) · [AIME 24–25 `H=32`](../results/pact_wp21/whitebox_aime/qwen3_8b_fp8/wp21_whitebox_deepconf_summary.json) | 统一 `H=32, B=8`；禁止跨配置拼接 `6.40×` 与 `65%–70%`；显式标注为**单流吞吐模型估算墙钟** |
| **`Tab 5`（信息格相变）** | [wp21_stage4_p2a_lattice.tsv](../results/pact_wp21/stage4_reserve80/wp21_stage4_p2a_lattice.tsv) · [wp21_theory_unification_summary.json](../results/pact_wp21/stage4_8_theory_unification/wp21_theory_unification_summary.json) · [wp21_p1_rigor_summary.json](../results/pact_wp21/stage4_7_p1_rigor/wp21_p1_rigor_summary.json) | 区分**实机 `0/204` (`2.55` rds, `900.3s`)** 与**回放 `0/199` (`2.488` rds, `796.9s`)**；**禁止将 `ReASC_LTT` 的 `3.313` 轮归因于 $W_2$**（归因于 `(W_tot, n_valid)`） |
| **`Fig 1` / `Fig 2` 支撑数据** | [wp21_stage4_p2a_pareto.tsv](../results/pact_wp21/stage4_reserve80/wp21_stage4_p2a_pareto.tsv) · [wp21_stage4_5_ablations.tsv](../results/pact_wp21/stage4_5_offline/wp21_stage4_5_ablations.tsv) · [P4_GENERALIZATION_REPORT.md](../results/pact_wp19/p4_generalization/P4_GENERALIZATION_REPORT.md) | 零填充审计总账：[wp21_p1_rigor_summary.json](../results/pact_wp21/stage4_7_p1_rigor/wp21_p1_rigor_summary.json) |
