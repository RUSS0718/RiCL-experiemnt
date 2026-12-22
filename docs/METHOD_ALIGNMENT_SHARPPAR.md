# SharpPar · 形式理论、`Sharp Bound on Overshoot-Free Parallelism` 与信息格相变规格

对应论文叙事：[PAPER_STORY_SHARPPAR.md](PAPER_STORY_SHARPPAR.md) · 核心实现模块：[`src/sharppar/parallel/`](../src/sharppar/parallel/)。

本规格使用可直接写入 ACL 正文的正式数学记号与命名，严格定义：因果有界在线权重与前缀代表元稳定性（§1）、**`Sharp Bound on Overshoot-Free Parallelism`**（`Safe Lookahead Radius` $d^*$、`Maximum Safe Batch Size` $b^*$）与 DP 同步轮次最优性（§2）、选择性推理下赢家—作答解耦及带符号等待成本（§3）、三层信息格 $\text{Static-Safe} (\mathcal L_0) \le \text{Leader-Safe} (\mathcal L_1) \le \mathbf{SharpPar} (\mathcal L_2)$ 的充分必要性与解析相变（§4），以及**论文正式命名到代码/冻结数据字段的一对一映射表**（§5）。

---

## 1. 因果在线权重、前缀稳定性与母策略接口

给定单题最大采样视界 $H$、单轮并发上限 $B \ge 1$，以及决策检查点集合 $D \subseteq \{1,\dots,H\}$（$H \in D$，自适应早答检查点为 $C \subseteq D$）。记长度 $k$ 的观测前缀为 $h_k = ((a_1, \tilde v_1), \dots, (a_k, \tilde v_k))$。

1. **因果有界单条权重（Strictly Causal Bounded Weights）**：每条轨迹权重 $\tilde v_i \in [0, 1]$ 仅由第 $i$ 条轨迹自身（及独立参考集固定统计量）因果决定，严禁使用泄漏同题未来后缀 $j > k$ 的全局 `min-max` 归一化，严禁将 `NaN`/`Inf` 钳位为 `1.0`。生成截断、未提取出规范答案（$a_i = \text{None}$）或跳过评分的轨迹对候选簇支持度贡献为 `0`，分母仍全额计入已消耗深度 $k$。
2. **引理 1（前缀代表元稳定性）**：按到达顺序匹配规范答案等价类时，任意前缀 $h_k$ 的既有簇归属与簇累积权重 $S_c(h_k) = \sum_{i \le k:\, a_i = c} \tilde v_i$ 在追加任意未来后缀 $z$ 时保持不变（不回溯合并旧簇、不扣减既得权重）。记第一名领先簇权重为 $W_1(h_k) = \max_c S_c(h_k)$（无有效簇时为 $0$），第二名次席簇权重为 $W_2(h_k) = \max_{c \neq c^*} S_c(h_k)$，全体有效权重和为 $W_{\text{all}}(h_k) = \sum_c S_c(h_k)$。
3. **母停止策略族（Parent Stopping Policies）**：
   - **`Exact-Select`（终层选择性精确早停）**：母策略在终层 $H$ 按收缩支持分 $\frac{W_1(h_H)}{H + m} \ge \tau$（等价于 $W_1(h_H) \ge T := (H+m)\tau$）决定作答或拒答，仅当终层输出对一切未来后缀恒定时提前停机。
   - **`Dyadic-Select`（二进检查点选择性策略，代码 `P`）**：在早答层 $k \in C$ 若满足 $\frac{W_1(h_k)}{k+m} \ge \tau$（及可选首层异构一致约束）即接受作答；在任意 $k \in D \setminus \{H\}$ 若终层可达上界 $\frac{W_1(h_k) + H - k}{H + m} < \tau - \varepsilon_{\text{prune}}$ 即提前拒答，并支持在 $k \in D \setminus C$ 上通过前缀证书提前锁答。
   - **`Seq-Select`（多检查点选择性策略，代码 `S`）**：在早答层 $k \in C$ 同时要求领先差 $W_1(h_k) - W_2(h_k) > 1 + \varepsilon_{\text{gap}}$ 与收缩分母 $\frac{W_1(h_k)}{k+1+m} \ge \tau + \varepsilon_{\text{denom}}$（及可选首层异构一致约束）方接受作答；在 $k \in D \setminus \{H\}$ 上的早拒上界与跨检查点证书语义同上。
   - **外部停止策略**：`VoteLock`（多数/加权赢家锁定）、`ASC`（Dirichlet 后验停止）、`ESC-Sliding`（滑动窗口一致停止）、`ReASC`（奖励引导自洽停止）及因果在线权重 `CISC`，各策略通过自身对应的极值后缀构造接入 **`SharpPar`**。

---

## 2. 核心定理：`Sharp Bound on Overshoot-Free Parallelism` 与 DP 轮次最优性

记逐条母策略执行器（`Serial-Exact`）在完整路径 $h_k \oplus z$ 上的首次停机深度为 $T_D(h_k \oplus z) \in D$。在任意活跃前缀 $h_k$（$T_D(h_k) > k$）处，定义 **`Safe Lookahead Radius`** $d^*(h_k)$ 与 **`Maximum Safe Batch Size`** $b^*(h_k)$：
$$d^*(h_k) := \min_{z \in \mathcal Z_{H-k}} \big[T_D(h_k \oplus z) - k\big] \ge 1, \qquad b^*(h_k) := \min\!\big(B,\; d^*(h_k)\big).$$

### 定理 1　`Sharp Bound on Overshoot-Free Parallelism`（极值后缀覆盖与 $O(|D|)$ 闭式计算）
对任意活跃前缀 $h_k$ 与检查点 $t \in D \cap (k, H]$，记 $\text{Halt}_D(h_k \oplus z, t)$ 表示执行器 $T_D$ 在深度 $t$ 触发停机。若母策略满足**极值后缀覆盖（Extremal-Suffix Coverage）**——即存在可闭式构造的有限极值后缀族 $\mathcal E(h_k, t) \subseteq \mathcal Z_{t-k}$，使
$$\big(\exists z \in \mathcal Z_{t-k},\; \text{Halt}_D(h_k \oplus z, t)\big) \iff \big(\exists z^* \in \mathcal E(h_k, t),\; \text{Halt}_D(h_k \oplus z^*, t)\big),$$
则无需枚举指数级后缀空间 $\mathcal Z_{H-k}$：自小到大扫描候选深度 $t \in D \cap (k, H]$，于每个深度对 $\mathcal E(h_k, t)$ 执行 $O(1)$ 探测，即可在总复杂度 **$O(|D \cap (k, H]|) \le O(|D|)$** 内精确求得最早可达停机深度
$$t_{\min}(h_k) = \min\!\big\{t \in D \cap (k, H] : \exists z^* \in \mathcal E(h_k, t),\; \text{Halt}_D(h_k \oplus z^*, t)\big\}$$
（若空则取 $H$），恒有 $d^*(h_k) = t_{\min}(h_k) - k$。

- **分策略极值覆盖构造**：
  - **累积支持度选择性策略族**（`Exact-Select`、`Seq-Select`、`Dyadic-Select`）：任意停机事件分解为早拒谓词（关于簇权重向量逐坐标单调不增）与早答/锁票谓词（关于赢家权重 $W_1$ 单调不降、关于一切竞争簇权重 $S_b\,(b \neq c^*)$ 单调不增，且平局序位与首层异构槽位由极值构造最易触发）。因此双极值族 $\mathcal E(h_k, t) = \{z_{\text{rej}}(h_k, t), z_{\text{acc}}(h_k, t)\}$ 严格满足覆盖公理：
    - **极值拒绝探测 $R_{\text{rej}}(h_k, t)$**：向 $h_k$ 虚拟追加 $s = t - k$ 条零权无效轨迹 $(\text{None}, 0.0)$；
    - **极值接受探测 $R_{\text{acc}}(h_k, t)$**：向当前领先簇 $c^*$（无有效簇时向未见新簇，并匹配首层异构槽位）虚拟追加 $s$ 条满分轨迹 $(c^*, 1.0)$。向 $c^*$ 集中满分同时最大化 $W_1'$ 并最小化最强对手权重 $W_2'$，严格占优向任意次席或新簇追加。
  - **外部策略**：`VoteLock` 与 `ASC` 的单调锁票/后验条件由单侧 $z_{\text{acc}}$ 覆盖；`ESC-Sliding` 由沿尾部一致答案追加 $s$ 条相同有效轨覆盖；`ReASC` 同样满足单侧极大集中覆盖。
  - **覆盖条件必要性**：单簇支持度单调本身不足以推出极值覆盖。例如“次席权重 $W_2 \ge 1$ 即停机，否则运行至 $H=3$”在单簇追加下保持支持度单调，但 $(A, A)$ 与 $(\varnothing, \varnothing)$ 均不停机，而 $(A, B)$ 在 $t=2$ 停机，故双极值探测给出 $3$ 而真实 $b^*=2$。

由 $d^*(h_k) = t_{\min}(h_k) - k$ 直接推出：
1. **严格零过冲与零决策失配**：在线每轮并发派发 $b^*(h_k)$ 条不可撤回请求，最终提交状态、规范答案与总派发调用数逐路径恒等于 `Serial-Exact`（`extra_calls = 0`, `decision_mismatch = 0`）；
2. **紧致性见证**：凡 $b^*(h_k) < \min(B, H-k)$ 处，触发 $t_{\min}(h_k)$ 的极值后缀 $z^*$ 即构成显式见证——若派发 $b^*(h_k)+1$ 条请求，在 $h_k \oplus z^*$ 上必然越过真实停机点至少多浪费 `1` 次调用。

### 定理 2　后向归纳 DP 同步轮次最优性与调用—轮次—墙钟三分界
在所有满足逐路径零过冲（$\forall h_k, z,\, k + b(h_k) \le T_D(h_k \oplus z)$）的因果在线批调度器类 $\mathcal B_{\text{safe}}(B)$ 中：
1. **边缘单调性与 DP 轮次最优**：极值可达终点满足 $k_1 + b^*(h_{k_1}) \le k_2 + b^*(h_{k_2})$（对任意扩展前缀 $h_{k_2} = h_{k_1} \oplus u$），故贪心执行 **`SharpPar`** 在离散后缀树上同时最小化**最坏情况同步轮次数**与**任意前缀无关后缀分布下的期望同步轮次数**（相对精确后向归纳 DP 轮次差恒为 `0`）。
2. **调用—轮次—墙钟耗时三分反例**：设 $H=4, T_D \equiv 4, B=2$，单条轨迹耗时为 $L = [1, 10, 10, 1]$ 秒。贪心 **`SharpPar`** 分批 `[2, 2]` 发 `4` 次调用、用最小的 **`2` 轮**，墙钟等待为 $\max(1,10)+\max(10,1) = 20\text{s}$；非贪心安全分批 `[1, 2, 1]` 同样发 `4` 次调用、用 `3` 轮，墙钟等待为 $1+\max(10,10)+1 = 12\text{s}$。因未来单条生成耗时在线不可因果预知，在线无损调度器的可证明最优目标为同步轮次下界。

---

## 3. 理论深度：赢家—作答解耦与带符号等待成本（`Proposition 1`）

### 命题 1　`Exact-Select` 双条件准则与带符号等待成本恒等式
对终层门槛 $T = (H+m)\tau > 0$ 与剩余预算 $r = H - k$，记**赢家锁定指示** $D_k = \mathbf 1\{\forall b \neq c^*,\, W_1 \succ_{\text{tie}} S_b + r \text{ 且 } W_1 \ge r\}$，记**选择性决定锁定指示** $J_k = \mathbf 1\{W_1 + r < T \;\lor\; (W_1 \ge T \land D_k = 1)\}$：
1. **逐路径零失配早停**：在首次满足 $J_k = 1$ 的检查点停机（当 $W_1 + r < T$ 时无损早拒，此时允许 $D_k = 0$；当 $W_1 \ge T \land D_k = 1$ 时无损早答），对每一条实现路径保持终层 `(accepted, canonical_answer)` 完全不变，且在允许极值后缀类下不可更早停止。
2. **带符号等待成本分解**：设同路径 `VoteLock` 的首次停止成本为 $C_V$，`Exact-Select` 的首次停止成本为 $C_S$，相邻检查点增量代价为 $d_t$。因 $D_t, J_t$ 沿路径单调不降，恒有
   $$C_V - C_S = \sum_{t<L} d_t\big[\mathbf 1\{J_t,\neg D_t\} - \mathbf 1\{D_t,\neg J_t\}\big].$$
   首项为赢家未定即提前拒答节省的无效计算，次项为**赢家已锁定但仍需继续采样跨过门槛 $T$ 所支付的选择性等待税**（当次项占优时 $C_V - C_S < 0$）。
3. **等待距离与安全前瞻半径的分离**：选择性等待成本刻画的是沿实际实现路径**还要走多远**（$T_D(h_k \oplus z_{\text{real}}) - k$），而零过冲并发可利用的批长取决于一切可达后缀中**最早可能停在哪里**（$d^*(h_k) = \min_{z \in \mathcal Z_{H-k}}[T_D(h_k \oplus z) - k]$）。例如在 `Exact-Select`（$H=7, k=4, T=5$）下前 $4$ 票全投 $A$：赢家已锁定且距门槛差 $1$ 票，若后续 $3$ 条均为无效轨迹，串行执行须经历 $3$ 轮等待，而每步的下一条有效 $A$ 均可使其立即停机，故 $b^*(h_4)=b^*(h_5)=b^*(h_6)=1$。

> **推论 1a（无重聚类假设保守界，供 `Limitations` 引用）**：若放宽引理 1 允许未来样本触发旧簇合并，将早拒上界替换为 $U_k^{\text{strict}} = \frac{W_{\text{all}}(h_k) + H - k}{H + m} < \tau$ 仍保持 `0` 接受失配。

---

## 4. 三层信息格充分必要性与逐状态解析相变（`Theorem 3`）

在置换不变的累积支持度策略族（`Exact-Select`、`Seq-Select`、`Dyadic-Select`、`VoteLock`、`ASC`）上，定义三层因果安全批大小格结构：
- **`Static-Safe` $\mathcal L_0(k)$（`Depth`）**：仅读取深度 $k$，取同深度最坏可达前缀安全步长 $\min_{h'_k} b^*(h'_k)$；
- **`Leader-Safe` $\mathcal L_1(k, W_1)$（`Depth + Leader`）**：仅读取 $(k, W_1)$，在所有与 $(k, W_1)$ 历史相容且沿一切先前检查点 $t' \in D \cap [1, k]$ 均存活的前缀上取保守下界。因依赖领先差或锁票的接受深度关于 $W_2$ 单调不降，该保守下界由**历史相容存活次席下界 $W_2^{\min}(k, W_1)$** 与最易停机平局序位（次席不早于领先者；$k=1$ 时另对相容的首条有效性/异构槽位标志取下确界）确定；
- **`SharpPar` $\mathcal L_2(k, W_1, W_2) = b^*(h_k)$（`Sharp Bound`）**：读取二维领先—次席统计量的精确 `Maximum Safe Batch Size`。

逐状态恒成立偏序：
$$\underbrace{\text{Static-Safe}}_{\text{Depth}} \;\leq\; \underbrace{\text{Leader-Safe}}_{\text{Depth + Leader}} \;\leq\; \underbrace{\mathbf{SharpPar}}_{\text{Sharp Bound}}, \qquad 1 \le \mathcal L_0(k) \le \mathcal L_1(k, W_1) \le \mathcal L_2(k, W_1, W_2) \le B.$$

### 定理 3　族内单步读出最小性、跨步递归伏击与逐状态解析相变
1. **单步读出的充分性与坐标最小必要性（累积支持度策略族）**：
   - 在严格无平局 `VoteLock` 下，一维领先裕度 $(k, W_1 - W_2)$ 即可零碰撞读出 $b^*(h_k)$（默认平局规则下仅需补入平局/次席存在布尔位）；
   - 在含选择性门槛 $\tau$ 的累积支持度策略（`Seq-Select`、`Dyadic-Select`、`Exact-Select`）下，因赢家与作答解耦，一维领先裕度 $(k, W_1 - W_2)$ 严格失效（例如 $H=4, D=\{2,3,4\}, \tau=0.35, k=2$ 时，$h_a=[(\text{null},0),(\text{null},0)]$ 与 $h_b=[(C_0,1),(C_1,1)]$ 票差均为 $0$，但 $b^*(h_a)=1 \neq b^*(h_b)=2$）；同时一维领先者 $(k, W_1)$ 亦严格失效（$h_a=[(\text{null},0),(C_0,1)]$ 与 $h_b=[(C_0,1),(C_1,1)]$ 均满足 $k=2, W_1=1$，但 $b^*(h_a)=1 \neq b^*(h_b)=2$）。二维统计量 $(k, W_1, W_2)$（平局敏感模式下附次席先现序位，含首层异构门控且 $k=1$ 时附首条有效/家族位）构成该族内单步读出 $b^*(h_k)$ 的**充要且坐标不可约表示**；
   - **外部策略状态表示**：顺序或位置敏感的外部停止器共享 **`SharpPar`** 的紧致界与极值覆盖原理，同时保留各自策略相关的最小前缀状态。例如 `ESC-Sliding`（窗口 $w=3, H=8$）依赖尾部连续一致长度 $\ell_{\text{tail}}$，相同票数的 `AABB`（$\ell_{\text{tail}}=2$）与 `ABAB`（$\ell_{\text{tail}}=1$）对应的 $b^*$ 分别为 `1` 与 `2`。
2. **多步递归更新的潜伏簇伏击（Myhill–Nerode 右同余分离）**：对任意固定截断阶 $L \in \{1, 2, 3, 4\}$，跨步仅保留 Top-$L$ 簇权重会在后续扩展中遭受第 $L+1$ 潜伏簇反超伏击而破坏右同余；精确排序簇权重直方图构成无损跨步状态更新的右同余表示。
3. **`Leader-Safe` 与 `SharpPar` 的逐状态解析相变判据**：记仅依赖 $(k, W_1)$ 的早拒最早触发深度为 $t_{\text{rej}}(k, W_1)$，记历史相容最坏存活状态（由 $W_2^{\min}(k, W_1)$ 与最易停机平局/首层条件确定）与当前真实前缀 $h_k$ 下的最早接受/锁票深度分别为 $t_{\text{acc}}^{\text{wc}}(k, W_1)$ 与 $t_{\text{acc}}(h_k)$。则逐状态严格分离 $\mathcal L_2(h_k) > \mathcal L_1(k, W_1)$ **当且仅当**
   $$\min\!\big(B,\; t_{\text{rej}}(k, W_1) - k,\; t_{\text{acc}}(h_k) - k\big) \;>\; \min\!\big(B,\; t_{\text{rej}}(k, W_1) - k,\; t_{\text{acc}}^{\text{wc}}(k, W_1) - k\big).$$
   因 $t_{\text{acc}}$ 关于 $W_2$ 单调不降，当真实次席更强（$W_2 > W_2^{\min}(k, W_1)$）推迟最早锁票/领先差达标深度且未被 $t_{\text{rej}}$ 或并发上限 $B$ 率先截断时，读取 $W_2$ 严格解锁额外安全并发槽位（最高 `+5` 槽；例如 $H=7, k=4, T=3, B=3$ 的 `Exact-Select` 下，$W_1=2$ 时前缀 $(A,A,\varnothing,\varnothing)$ 的 $b^*=1$ 而 $(A,A,B,B)$ 的 $b^*=2$）。当逐状态的最早停机由 $t_{\text{rej}}$、并发上限 $B$ 或无竞争门槛率先绑定时，$\mathcal L_1$ 与 $\mathcal L_2$ 在该状态重合。该判别式按前缀状态逐点生效：在 `Seq-Select`（$H=32, B=8, \tau=0.45$）下，深层贪心可达前缀 $(AB)^9ACAC$ 与 $(AB)^{11}$（$k=22, W_1=11$）仍产生 $\mathcal L_1=1 < \mathcal L_2=2$ 的状态分离；具体基准上两层是否出现轮次差取决于样本轨迹是否落入该竞争窗口。

---

## 5. 论文正式命名与代码/冻结数据字段映射表（Paper-to-Artifact Crosswalk）

底层冻结 `results/` JSON/TSV 与脚本保留原始工程键名以维持全部离线单测与 SHA-256 锁文件零篡改；源码已彻底迁移至 `src/sharppar/parallel/`，撰写论文图表与正文时严格按下表转换为正式命名：

| 论文正式命名（Paper Term） | 代码 / JSON / TSV 字段键名 | 权威实现或结果路径（相对 `SharpPar`） |
| :--- | :--- | :--- |
| **`SharpPar`** ($\mathcal L_2(k,W_1,W_2) = b^*(h_k)$) | `p2_safe_b8`, `rounds_bstar`, `rounds_l3`, `L3` | `src/sharppar/parallel/sharp_parallel.py` · `wp21_theory_unification.py` |
| **`Leader-Safe`** ($\mathcal L_1(k, W_1)$) | `level1b_leader_only`, `rounds_l1b`, `L1b` | `src/sharppar/parallel/information_lattice.py` · `wp21_p0_theory_hardening.py` |
| **`Static-Safe`** ($\mathcal L_0(k)$) | `protocol_safe_static_b8`, `rounds_l0`, `L0` | `src/sharppar/parallel/adaptive_parallel_laws.py` |
| **`Naive-Batch`** (Fixed-$B$ Early-Stop) | `full_batch_early_stop`, `fixed_B`, `fixed_b8` | `results/pact_wp21/stage4_reserve80/wp21_stage4_p2b_live.tsv` |
| **`Full-Horizon`** ($H=32$ Full Batch) | `full_32_complete_anchor_all32`, `full_batch_8x4` | `results/pact_wp21/stage4_reserve80/wp21_stage4_p2b_live.tsv` |
| **`Serial-Exact`** ($B=1$) | `serial`, `T_D`, `rounds_serial` | `src/sharppar/parallel/stopping_theory.py` |
| **外部停止规则编译** (`VoteLock`/`ESC`/`ReASC`/`ASC`/`CISC`) | `external_safe_parallel` → `external_parallel` | `src/sharppar/parallel/external_parallel.py` · `formal_theory_wp21.py` |
| **`Exact-Select`** / **`Seq-Select`** / **`Dyadic-Select`** | `Exact_Stop` / `S` (`S_sparse`) / `P` (`P_sparse`) | `src/sharppar/parallel/policy_engine.py` |
| **`Unweighted` / `Qwen2.5-PRM-7B` / `Qwen2.5-PRM-7B-Cal`** | `Binary` / `Stage0_PRM` / `Stage2b_PRM` | `scripts/colab_l4_prm_service.py` · `results/pact_wp21/stage4_reserve80/prm/` |
| **`AIME-Frontier-80`** ($N=80, H=32$ Live) | `reserve_80`, `Reserve_80` | `results/pact_wp21/stage4_reserve80/wp21_stage4_master_summary.json` |
| **`AIME-Frontier-60`** ($N=60, H=32$ Live) | `gate_b_60`, `GateB_60` | `results/pact_wp20/wp20_phase3_master_summary.json` |
| **`Omni-Horizon-60`** ($N=60, H=32$) | `K32_Combined_60`, `K32_Extension` | `results/pact_wp17/stage2_confirmatory/` · `results/pact_wp21/stage4_5_offline/` |
| **`CompMath-911`** / **`AIME-HMMT'25`** ($H=8$) | `Pooled-Math-911` / `fresh2025` | `results/pact_wp16/cohort_dedup_manifest.json` · `results/pact_wp17/dir_a/` |
| **`MathMix-300`** / **`Olympiad-100`** | `Pilot-300` (`Pilot300`) / `main100_hard` | `results/pact_wp18/pilot300/` · `results/pact_wp19/p2_live_confirm/` |
| **`MATH-500 (Level 5)`** & **`AIME 2024–2025`** (White-Box) | `MATH500_L5_60` & `AIME24_25_60` | `results/pact_wp21/whitebox_aime/qwen3_8b_fp8*/wp21_whitebox_deepconf_summary.json` |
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
