# SharpPar · 形式理论、`Sharp Bound on Overshoot-Free Parallelism` 与信息格相变规格

对应论文叙事：[PAPER_STORY_SHARPPAR.md](PAPER_STORY_SHARPPAR.md) · 核心实现模块：[`src/sharppar/parallel/`](../src/sharppar/parallel/)。

本规格使用可直接写入 ACL 正文的正式数学记号与命名，严格定义：因果有界在线权重与前缀代表元稳定性（§1）、以**极值后缀覆盖（Extremal-Suffix Coverage）与三条非平凡失效边界**为重心的 **`Sharp Bound on Overshoot-Free Parallelism`**（§2）、选择性推理下赢家—作答解耦及带符号等待成本（§3）、三层信息格 $\text{Static-Safe} (\mathcal L_0) \le \text{Leader-Safe} (\mathcal L_1) \le \mathbf{SharpPar} (\mathcal L_2)$ 的充分必要性与解析相变（§4），以及**论文正式命名到代码/冻结数据字段的一对一映射表**（§5）。

---

## 1. 因果在线权重、前缀稳定性与母策略接口

给定单题最大采样视界 $H$、单轮并发上限 $B \ge 1$，以及决策检查点集合 $D \subseteq \{1,\dots,H\}$（$H \in D$，自适应早答检查点为 $C \subseteq D$）。记长度 $k$ 的观测前缀为 $h_k = ((a_1, \tilde v_1), \dots, (a_k, \tilde v_k))$。

1. **因果有界单条权重（Strictly Causal Bounded Weights）**：每条轨迹权重 $\tilde v_i \in [0, 1]$ 仅由第 $i$ 条轨迹自身（及独立参考集固定统计量）因果决定，严禁使用泄漏同题未来后缀 $j > k$ 的全局 `min-max` 归一化，严禁将 `NaN`/`Inf` 钳位为 `1.0`。生成截断、未提取出规范答案（$a_i = \text{None}$）或跳过评分的轨迹对候选簇支持度贡献为 `0`，分母仍全额计入已消耗深度 $k$。
2. **引理 1（前缀代表元稳定性）**：按到达顺序匹配规范答案等价类时，任意前缀 $h_k$ 的既有簇归属与簇累积权重 $S_c(h_k) = \sum_{i \le k:\, a_i = c} \tilde v_i$ 在追加任意未来后缀 $z$ 时保持不变（不回溯合并旧簇、不扣减既得权重）。记第一名领先簇权重为 $W_1(h_k) = \max_c S_c(h_k)$（无有效簇时为 $0$），第二名次席簇权重为 $W_2(h_k) = \max_{c \neq c^*} S_c(h_k)$，全体有效权重和为 $W_{\text{all}}(h_k) = \sum_c S_c(h_k)$。
3. **母停止策略族与忠实度分档（对齐 `wp21_external_taxonomy.py`）**：
   - **选择性停止策略**：`Exact-Select`（终层门槛 $T:=(H+m)\tau$ 逐路径精确早停）、`Dyadic-Select`（代码 `P`，二进检查点）、`Seq-Select`（代码 `S`，多检查点并要求领先差 $W_1-W_2>1+\varepsilon_{\text{gap}}$ 与收缩分母 $\frac{W_1}{k+1+m}\ge\tau+\varepsilon_{\text{denom}}$）。
   - **外部原版策略（`Native Original`）**：`VoteLock`（Li & Li, 2026）、原生 `ASC`（`Beta(1,1), D=1..H, p=0.95`，Aggarwal 等, EMNLP 2023）与 **`ESC-Block`**（Li 等, ICLR 2024, Algorithm 1 不重叠窗口）。
   - **外部因果/单调适配策略（`Causal / Monotone Adaptation`）**：**`ESC-Sliding`**（Li 等, ICLR 2024 的滑动窗口变体）、`ReASC-Monotone`（`ReASC_native_k1` / `ReASC_LTT`，单调双阶段适配，Kim 等, Findings ACL 2026）与 `Causal-CISC`（在严格因果权重上接入早停门控；原版 `CISC` 为无早停门控的全局归一化加权投票，Taubenfeld 等, Findings ACL 2025）。

---

## 2. 核心定理：`Sharp Bound on Overshoot-Free Parallelism` 与失效边界

记逐条母策略执行器（`Serial-Exact`）在完整路径 $h_k \oplus z$ 上的首次停机深度为 $T_D(h_k \oplus z) \in D$。在任意活跃前缀 $h_k$（$T_D(h_k) > k$）处，定义 **`Safe Lookahead Radius`** $d^*(h_k) := \min_{z \in \mathcal Z_{H-k}} [T_D(h_k \oplus z) - k] \ge 1$ 与 **`Maximum Safe Batch Size`** $b^*(h_k) := \min(B, d^*(h_k))$。

### 定理 1　极值后缀覆盖（Extremal-Suffix Coverage）与 $O(|D|)$ 共享归约
虽然 $b^*(h_k) = \min(B, d^*(h_k))$ 直接来自零过冲定义，**决定算法可计算性的核心非平凡条件是极值后缀覆盖**：对任意活跃前缀 $h_k$ 与检查点 $t \in D \cap (k, H]$，若存在可闭式构造且**规模满足统一常数上界 $|\mathcal E(h_k, t)| \le C = O(1)$** 的极值后缀族 $\mathcal E(h_k, t) \subseteq \mathcal Z_{t-k}$，使
$$\big(\exists z \in \mathcal Z_{t-k},\; \text{Halt}_D(h_k \oplus z, t)\big) \iff \big(\exists z^* \in \mathcal E(h_k, t),\; \text{Halt}_D(h_k \oplus z^*, t)\big),$$
则指数级后缀空间 $\mathcal Z_{H-k}$ 坍缩为 $O(|D \cap (k, H]|) \le O(|D|)$ 次极值停机查询：
$$t_{\min}(h_k) = \min\!\big\{t \in D \cap (k, H] : \exists z^* \in \mathcal E(h_k, t),\; \text{Halt}_D(h_k \oplus z^*, t)\big\}$$
（若空则取 $H$），恒有 $d^*(h_k) = t_{\min}(h_k) - k$，同时保证**严格零过冲、零决策失配**与**紧致见证**（凡 $b^*(h_k) < \min(B, H-k)$ 处多发 `1` 条，在 $h_k \oplus z^*$ 上必浪费至少 `1` 次调用）。

- **两层共享归约架构（`ExtremalClosureRule`）**：
  - **跨规则通用层**：*SharpPar provides a shared reduction from exact parallel scheduling to extremal stopping queries.* 通过向 `ExtremalClosureRule` 提供停止谓词 `evaluate_state` 与统一常数规模的极值接受/拒绝后缀探针（并验证极值覆盖条件），**免除为每条停止规则单独求解指数级后缀搜索与最优 DP 调度问题**。
  - **族内共用探针层**：对于累积支持度 $(W_1, W_2)$ 规则族（`Exact-Select`、`Seq-Select`、`Dyadic-Select`、`VoteLock`、原生 `ASC Beta(1,1)`），**直接共用同一对闭式 $(W_1, W_2)$ 极值探针**（无需逐规则重复推导）——$R_{\text{rej}}$ 追加 $s=t-k$ 条 $(\text{None}, 0.0)$ 覆盖单调不增早拒谓词；$R_{\text{acc}}$ 向领先簇 $c^*$（无簇时向新簇并匹配首层异构槽位）追加 $s$ 条 $(c^*, 1.0)$ 同时最大化 $W_1'$ 并最小化对手权重 $W_2'$。
  - **其余外部策略**：`ReASC-Monotone` 在额外状态 `(k, W_1, W_tot, n_valid)` 上施加全投领先者极值延拓（`W_1+s, W_tot+s, n_valid+s`）；`Causal-CISC` 在严格因果 softmax 支持度上向领先簇追加最大置信度轨；`ESC-Block`/`ESC-Sliding` 由沿尾部一致答案追加 $s$ 条有效轨覆盖。
- **三条非平凡失效/退化边界**：
  1. **次席触发反例（单簇单调 $\not\Rightarrow$ 极值覆盖）**：规则“$W_2 \ge 1$ 即停机，否则运行至 $H=3$”在单簇追加下保持单调，但 $(A,A)$ 与 $(\varnothing,\varnothing)$ 均不停机，而 $(A,B)$ 在 $t=2$ 停机——双极值探测误报 $3$ 而真实 $b^*=2$。
  2. **非因果全局重标定失效**：全局事后 `min-max` 归一化会在新样本介入时拉伸内部得分，破坏端点单调性与前缀不变性（如 `CISC` 非单调反例见证，需回退保守包络界）。
  3. **块对齐零自适应空间**：原版 `ESC-Block (w=4)` 将检查点刚性锁定于块边界，使 `Static-Safe` 与 **`SharpPar`** 均停留在 `3.475` 轮（自适应增益为 `0.0`），与 `ESC-Sliding (w=4)` 的 `6.200` 轮增益形成结构性对照。
- *Remark（有界因果权重必要性）*：若允许单条后续轨迹携带无界权重（$+\infty$）且每步检查停机，则任意活跃前缀均存在一步停机后缀，零过冲约束退化为串行（$b^*(h_k)=1$）。

### 定理 2　后向归纳 DP 同步轮次最优性与调用—轮次—墙钟三分界
在所有满足逐路径零过冲的因果在线批调度器类 $\mathcal B_{\text{safe}}(B)$ 中：
1. **边缘单调性与 DP 轮次最优**：极值可达终点满足 $k_1 + b^*(h_{k_1}) \le k_2 + b^*(h_{k_2})$，故贪心执行 **`SharpPar`** 在离散后缀树上同时最小化最坏情况与前缀无关分布下的期望同步轮次数（相对精确 DP 差恒为 `0`）。
2. **调用—轮次—墙钟耗时三分反例**：设 $H=4, T_D \equiv 4, B=2$，$L = [1, 10, 10, 1]$ 秒。贪心 **`SharpPar`** `[2, 2]` 发 `4` 次调用、用最少 `2` 轮（墙钟 `20s`）；非贪心 `[1, 2, 1]` 用 `3` 轮（墙钟 `12s`）。未来单条耗时不可因果预知时，在线无损调度器的可证明最优目标为同步轮次下界。

---

## 3. 理论深度：赢家—作答解耦与带符号等待成本（`Proposition 1`）

### 命题 1　`Exact-Select` 双条件准则与带符号等待成本恒等式
对终层门槛 $T = (H+m)\tau > 0$ 与剩余预算 $r = H - k$，记赢家锁定 $D_k = \mathbf 1\{\forall b \neq c^*,\, W_1 \succ_{\text{tie}} S_b + r \text{ 且 } W_1 \ge r\}$，选择性决定锁定 $J_k = \mathbf 1\{W_1 + r < T \;\lor\; (W_1 \ge T \land D_k = 1)\}$：
1. **逐路径零失配早停**：在首次 $J_k = 1$ 处停机，对每条路径保持 `(accepted, canonical_answer)` 完全不变且不可更早停止。
2. **带符号等待成本分解**：同路径 `VoteLock`（$C_V$）与 `Exact-Select`（$C_S$）满足 $C_V - C_S = \sum_{t<L} d_t[\mathbf 1\{J_t,\neg D_t\} - \mathbf 1\{D_t,\neg J_t\}]$，分别刻画早拒省算力与锁后等待税。
3. **等待距离与安全前瞻半径分离**：等待成本度量沿实际路径还要走多远，而 $d^*(h_k)$ 取决于一切可达后缀最早停在哪里（如 $H=7, k=4, T=5$ 前 `4` 票全 `A` 时，后续无效轨引发 `3` 轮锁后等待，而每步下一条有效 `A` 均可即停，致 $b^*(h_4)=b^*(h_5)=b^*(h_6)=1$）。

> **推论 1a（无重聚类假设保守界，供 `Limitations` 引用）**：若放宽引理 1 允许未来样本触发旧簇合并，将早拒上界替换为 $U_k^{\text{strict}} = \frac{W_{\text{all}}(h_k) + H - k}{H + m} < \tau$ 仍保持 `0` 接受失配。

---

## 4. 三层信息格充分必要性与逐状态解析相变（`Theorem 3`）

在置换不变的累积支持度策略族（`Exact-Select`、`Seq-Select`、`Dyadic-Select`、`VoteLock`、原生 `ASC Beta(1,1)`）上定义：
$$\underbrace{\text{Static-Safe}}_{\text{Depth},\; \mathcal L_0(k)} \;\leq\; \underbrace{\text{Leader-Safe}}_{\text{Depth + Leader},\; \mathcal L_1(k, W_1)} \;\leq\; \underbrace{\mathbf{SharpPar}}_{\text{Sharp Bound},\; \mathcal L_2(k, W_1, W_2)}.$$

### 定理 3　族内单步读出最小性、跨步递归伏击与逐状态解析相变
1. **单步读出充分性与坐标不可约性**：严格无平局 `VoteLock` 仅需 1D 领先裕度 $(k, W_1 - W_2)$；引入选择性门槛 $\tau$ 后，1D 领先裕度与 1D 领先者 $(k, W_1)$ 均严格失效（$H=4, D=\{2,3,4\}, \tau=0.35, k=2$ 反例）。二维统计量 $(k, W_1, W_2)$（平局敏感附次席先现位，首层异构门控在 $k=1$ 附首条标志）构成该族内单步读出 $b^*(h_k)$ 的充要且坐标不可约表示；顺序敏感外部规则（如 `ESC-Sliding` 依赖 $\ell_{\text{tail}}$）保留各自前缀状态。
2. **任意正整数 $L$ 的带标签伏击与单步—递归信息分离（Myhill–Nerode 右同余）**：对**任意固定正整数 $L \ge 1$**，在单位权重、稠密检查点 $D=\{1,\dots,H\}$、$H=L+8$、$B \ge 3$ 的 `VoteLock` 下，前缀 $h=(A_1,\dots,A_L,X)$ 与 $h'=(A_1,\dots,A_L,Y)$ 在 $k=L+1$ 处均存活且共享完全相同的 Top-$L$ 带标签状态、相同的单步读出 $(L+1, 1, 1, \text{False})$ 与相同的**匿名排序簇权重直方图** $(1,\dots,1)$；但追加带标签后缀 $(X,X)$（中间步 $k=L+2$ 两者仍存活，至 $k=L+3, r=5$）后，两者在首次出现优先、`strict_no_tie` 与 `default_eps` 三种语义下均精确分裂为 $b^* = (2, 3)$（已在 `verify_arbitrary_l_labeled_ambush_separation` 上验证 $L \in \{1,2,3,4,5,8,13,25,50\}$；若换用领先者有利平局，取 $H=L+7$ 亦分裂为 $(1,2)$）。由此确立：*The information sufficient for exact one-step parallelism can be insufficient for exact recursive state maintenance.* 该构造严格证明**固定 Top-$L$ 截断与匿名排序簇权重直方图均不足以支撑在线递归维护**；**完整带标签候选权重映射 $\{c \mapsto S_c\}$（平局对到达次序敏感时附带首次出现次序）是一个充分的右同余实现**（本文不宣称不存在剪枝已淘汰死簇等其它等价无损压缩表示）。
3. **`Leader-Safe` 与 `SharpPar` 逐状态解析相变判据**：严格分离 $\mathcal L_2(h_k) > \mathcal L_1(k, W_1)$ 当且仅当
   $$\min\!\big(B,\; t_{\text{rej}}(k, W_1) - k,\; t_{\text{acc}}(h_k) - k\big) \;>\; \min\!\big(B,\; t_{\text{rej}}(k, W_1) - k,\; t_{\text{acc}}^{\text{wc}}(k, W_1) - k\big).$$
   该判别式按前缀状态逐点生效：在 `AIME-Frontier-80` 的 `Seq-Select(0.45)` 上因早拒/高门槛截断主导，**实机执行为 `0/204` 分歧（`2.55` 轮 / `900.3s`），完整轨迹回放为 `0/199` 分歧（`2.488` 轮 / `796.9s`）**。纯读取 $W_2$ 带来的显著压缩由强次席竞争规则支撑：**原生 `ASC Beta(1,1)`（`Omni-Horizon-60` 省 `1.633` 轮、`MathMix-300` 省 `0.253` 轮）、`VoteLock`（`0.833 / 0.413 / 0.213` 轮）、`Exact-Select(0.35)`（`0.325` 轮）与 `Seq-Select(0.35)`（`0.088` 轮）**。**`ReASC_LTT` 相对 `Leader-Safe` 的 `3.313` 轮（`B=8`）/ `2.988` 轮（`B=4`）收益则源于读取 `ReASC` 专属额外状态 `(W_tot, n_valid)`**（见反例单测 `test_reas_gain_beyond_w2_uses_wtot_and_nvalid`：`A B A ∅` 与 `A B A C` 同有 `k=4, W_1=2, W_2=1`，却给出 `b*=2` vs `5`），不得归因于读取 $W_2$。

---

## 5. 论文正式命名与代码/冻结数据字段映射表（Paper-to-Artifact Crosswalk）

| 论文正式命名（Paper Term） | 代码 / JSON / TSV 字段键名 | 权威实现或结果路径（相对 `SharpPar`） |
| :--- | :--- | :--- |
| **`SharpPar`** ($\mathcal L_2(k,W_1,W_2) = b^*(h_k)$) | `p2_safe_b8`, `rounds_bstar`, `rounds_l3`, `L3` | `src/sharppar/parallel/sharp_parallel.py` · `wp21_theory_unification.py` |
| **`Leader-Safe`** ($\mathcal L_1(k, W_1)$) | `level1b_leader_only`, `rounds_l1b`, `L1b` | `src/sharppar/parallel/information_lattice.py` · `wp21_p0_theory_hardening.py` |
| **`Static-Safe`** ($\mathcal L_0(k)$) | `protocol_safe_static_b8`, `rounds_l0`, `L0` | `src/sharppar/parallel/adaptive_parallel_laws.py` |
| **`Naive-Batch`** (Fixed-$B$ Early-Stop) | `full_batch_early_stop`, `fixed_B`, `fixed_b8` | `results/pact_wp21/stage4_reserve80/wp21_stage4_p2b_live.tsv` |
| **`Naive-Count`** (二元计数启发式诊断) | `naive_counting_mismatch_batches` (`181/204`) | `scripts/run_wp21_stage4_reserve80.py:736-738` |
| **`Full-Horizon`** ($H=32$ Full Batch) | `full_32_complete_anchor_all32`, `full_batch_8x4` | `results/pact_wp21/stage4_reserve80/wp21_stage4_p2b_live.tsv` |
| **`Serial-Exact`** ($B=1$) | `serial`, `T_D`, `rounds_serial` | `src/sharppar/parallel/stopping_theory.py` |
| **原生 `ASC Beta(1,1)` (`D=1..H`)** | `ASC_Dirichlet_Native_Beta1` | `scripts/run_wp21_stage4_5_suite.py` · `results/pact_wp21/stage4_5_offline/wp21_stage4_5_baselines.tsv` |
| **外部停止规则归约** (`VoteLock`/`ESC`/`ReASC`/`ASC`/`Causal-CISC`) | `external_parallel` · `wp21_external_taxonomy` | `src/sharppar/parallel/external_parallel.py` · `formal_theory_wp21.py` · `wp21_stage4_p2a_external.tsv`（含零填充 `Causal_CISC`） |
| **任意 $L$ 带标签伏击验证** | `verify_arbitrary_l_labeled_ambush_separation` | `src/sharppar/parallel/wp21_theory_unification.py` · `results/pact_wp21/stage4_8_theory_unification/wp21_theory_unification_summary.json` |
| **`Exact-Select`** / **`Seq-Select`** / **`Dyadic-Select`** | `Exact_Stop` / `S` (`S_sparse`) / `P` (`P_sparse`) | `src/sharppar/parallel/policy_engine.py` |
| **`Unweighted` / `Qwen2.5-PRM-7B` / `Qwen2.5-PRM-7B-Cal`** | `Binary` / `Stage0_PRM` / `Stage2b_PRM` | `scripts/colab_l4_prm_service.py` · `results/pact_wp21/stage4_reserve80/prm/` |
| **`AIME-Frontier-80`** / **`AIME-Frontier-60`** | `reserve_80` / `gate_b_60` | `results/pact_wp21/stage4_reserve80/wp21_stage4_master_summary.json` · `results/pact_wp20/wp20_phase3_master_summary.json` |
| **`Omni-Horizon-60`** / **`MathMix-300`** / **`Olympiad-100`** (`H≤16` 零填充；`H=32` 仅 18 题完整，不入 `H=32` 主表) | `K32_Combined_60` / `Pilot-300` / `main100_hard` | `results/pact_wp17/stage2_confirmatory/` · `results/pact_wp18/pilot300/` · `results/pact_wp19/p2_live_confirm/` |
| **`MATH-500 (L5)`** & **`AIME 2024–2025`** (White-Box `H=32`) | `MATH500_L5_60` & `AIME24_25_60` | `results/pact_wp21/whitebox_aime/qwen3_8b_fp8*/wp21_whitebox_deepconf_summary.json` (`H=16` archive: `wave16_eval_archive/*.tsv`) |
| **`Async-SlotPool`** (Appendix B) | `ProblemAsync_SlotSteal` | `results/pact_wp17/dir_e/DIR_E_LIVE_CROSSOVER.md` |

### 离线零依赖复现入口（在 `D:\project\SharpPar` 执行，`0` API / `0` GPU）

```powershell
$env:OPENBLAS_NUM_THREADS = "1"; $env:OMP_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -B -m pytest -q
.\.venv\Scripts\python.exe -B scripts\run_wp17_dir_a.py
.\.venv\Scripts\python.exe -B scripts\run_wp21_theory_unification.py
.\.venv\Scripts\python.exe -B scripts\run_wp21_p0_hardening.py
.\.venv\Scripts\python.exe -B scripts\run_wp21_p1_rigor.py
.\.venv\Scripts\python.exe -B scripts\run_wp21_stage4_5_suite.py
.\.venv\Scripts\python.exe -B scripts\run_wp21_stage4_reserve80.py --dry-run-mock
.\.venv\Scripts\python.exe -B scripts\run_wp21_whitebox_deepconf_eval.py
```
