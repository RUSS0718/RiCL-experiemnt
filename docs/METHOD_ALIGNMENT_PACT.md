# PACT · 停止规则、决策等价、选择性风险与部署预测规格

`PACT v4 (WP-16)` · 2026-12-12 · [论文主张](PAPER_STORY_PACT.md) · [审计闭环与复验总账](PR80_AUDIT_PACT.md)

本规格定义两类互不混淆的严格保证及部署前预测模型：**路径保证**确保在给定完整样本流与有界前缀稳定验证器下，剪枝与提前停止保持目标策略的逐题决定完全不变；**总体风险保证**通过完全数据独立的候选网格与全策略检验，在同分布独立测试题组上控制选择性错误率。

---

## 1. 记号、数据结构与评分器统一接口

给定一道独立题组（Group）及其规范排序后的候选采样流，检查点集合为 $\mathcal K=(K_1,\ldots,K_L)$，最大采样预算 $H=K_L$（异构主调度为 `2→4→8` 与 `2→4→6→8`；同构主调度为 `1→2→4`）。异构生成按家族索引严格交错 `A₀,B₀,A₁,B₁,…`，以屏蔽在线返回时序波动对策略规范输入顺序的影响。既有轨迹的截断标志、验证器单条分及代表答案在前缀扩展期间保持不可变。

- **有界单条权重与有效集合**：每条候选评分 $\tilde v_i\in[0,1]$。长度截断（`is_length_truncated`）、无法提取规范答案（`canonical_answer is None`）或跳过验证（`skip_prm`）的轨迹对答案支持度贡献为 `0`，但计费口径与分母均全额计入已消耗预算 $K$。对规范答案簇 $a$，记票数为 $c_a$、累积权重和为 $S_a$；$W_1(K)=\max_a S_a$ 为领先簇总权，$W_{\rm all}(K)=\sum_a S_a$ 为全体有效权重和。无有效答案时约定 $W_1=0$ 且禁止作答。
- **TPCS 与 RISC-Add 实现**：`TPCS` 选取 $S_a$ 最大的答案簇（平局按规范代表首次出现先后），记原始分 $s_K=W_1(K)/K$；`RISC-Add` 选取有效票数最多的簇（平局按规范串字典序），记 $s_K=(c_a/K+S_a/c_a)/2$。所有方法共用统一包装接口 [support.py](../src/ricl_experiment/pact/support.py) 与 [wp16_evaluators.py](../scripts/wp16_evaluators.py)。
- **样本量感知收缩（Sample-Count-Aware Shrinkage）**：对预设静态收缩系数 $m\ge0$，定义收缩支持分 $\tilde s_K=\frac{K}{K+m}s_K$（对应各检查点的原始门槛曲线 $\tau_K=\tau(1+m/K)$）。$m$ 在代数上等价于补入 $m$ 条零分伪轨迹，用于提高小样本早层（$K<H$）的共识要求，同时保持整体序列策略的校准门槛为一维标量 $\tau$。注意当采用 `m` 时，$\text{Beta}(0,m)$ 属非正规极限，本文不诉诸后验正确率模型，总体错率保证全部来自题组级二项检验。

---

## 2. 完整序列策略 (`Full-PACT` vs `Exact-Stop`)

校准通过并锁定门槛 $\tau$ 后，策略从首检查点 $K_1$ 起依次执行：

1. **自适应双门完整策略（`Full-PACT`）**：在检查点 $K_t$，若存在有效答案且 $\tilde s_{K_t}\ge \tau$（异构首层额外要求双家族同时给出有效且一致的规范答案），立即接受并输出领先答案；否则若尚未至终层（$t<L$）且可达上界 $U_t < \tau - \epsilon$（实际执行取精确浮点计算或保守容差 $\epsilon=10^{-12}$，与 `prefix_w1 / (k + m)` 对齐），立即提前拒答；否则继续扩采，至终层 $H$ 仍未达标则拒答。
2. **终层决策等价精确停止（`Exact-Stop`）**：不改变终层（$H$）原策略的接受与答案输出规则（仅当第 $H$ 层通过门控时才作答），仅在中间层检查提前作答条件与提前拒答条件是否已对全部未来后缀恒定锁定，从而获得严格相同的服务输出与大幅缩减的采样成本。
3. **校准失败与无测试接受规则**：若校准阶段无任何候选阈值通过检验，执行严格全拒答（`0` 次生成、`0` token 成本）；任何未产生已接受样本的策略（$n_{\rm acc}=0$）在选择性风险字段严格记为 `null / NA`，绝不以 `0.0` 替代空集比率。

---

## 3. 路径等价定理与分解公式

### 引理 1　前缀代表元稳定性
`ensure_canonical_answers` 按既定候选序列依次将新候选匹配至已有代表元或分配新代表元（[calibration.py](../src/ricl_experiment/wodag_v2/calibration.py)）。对任意前缀长度 $K_t \le H$，其前缀序列与代表元构造历史完全包含于终层序列之中，因此先前生成轨迹的规范归属在扩展时严格不变（不合并既有簇、不回溯修改既有分）。

### 定理 1　上界早拒保持决策恒等
记当前前缀为 $h_t$。若存在可计算前缀函数 $U_t(h_t)$ 满足对一切未来检查点 $K_j$ ($j>t$) 与所有允许后缀 $z$ 均有
$$U_t(h_t)\ \ge\ \sup_{j>t,\,z}\tilde s_{K_j}(h_t,z),$$
则在未触发早答时加入 $U_t(h_t)<\tau$ 提前拒答条件，对每一条完整实现路径保持**接受指示、输出答案与正确性指标完全不变**。

- **推论 1a（`Strict` 无假设上界）**：仅依赖既得权重固定与未来单条权重不超 `1`（允许任意重聚类），取 $U_t^{\rm strict}=\frac{W_{\rm all}(K_t)+H-K_t}{H+m}$。
- **推论 1b（`Cluster` 紧致上界与最早安全拒答）**：在引理 1 下，$W_1(K') \le W_1(K_t)+K'-K_t$，取
$$U_t^{\rm cluster}=\frac{W_1(K_t)+H-K_t}{H+m}\ \le\ U_t^{\rm strict}.$$
在允许未来满分全投单一簇的极值后缀类下，该界可精确达到；首次 $U_t^{\rm cluster}<\tau$ 即为此后缀类与检查点网格上最早的无损早拒时刻。
- **推论 1c（`RISC-Add` 安全早拒上界）**：对 $r=K'-K_t$，由于函数 $\frac{c_a+r}{2K'}+\frac{S_a+r}{2(c_a+r)}$ 关于新增满分支撑单调递增，安全上界为
$$\mathrm{UB}_t^{\mathrm{Add}}(m) = \max_{K' \in \mathcal{K}_{>t}} \frac{K'}{K'+m} \max\!\left\{\max_{a:\; c_a + r \ge c_{\max}^{\mathrm{other}}(a)} \left(\frac{c_a + r}{2K'} + \frac{S_a + r}{2(c_a + r)}\right),\;\; \mathbf{1}[r \ge c_{\max}]\left(\frac{r}{2K'} + \frac{1}{2}\right)\right\}.$$

### 推论 1d　`Exact-Stop`（终层决策精确停止）与带符号分解
针对**仅在终层 $H$ 按 TPCS 作答**的目标策略，令 $T=(H+m)\tau>0$ 为终层必需总权，当前累积轨迹数为 $j$，剩余条数 $r=H-j$，领先簇当前权重 $W$。判定领先簇是否严格锁定胜局（`WinnerLocked` $D_t$）：对全部对手簇 $b$ 须满足 $W>S_b+r$（若 $b$ 在平局规则中排在领先簇之前）或 $W\ge S_b+r$（反之），且须满足 $W\ge r$（排除全投新簇反超）。规则如下：

| 前缀状态 | 动作 | 充要保证 |
| :--- | :--- | :--- |
| $W+r<T$ | **立即精确拒答** | 所有未来后缀下任何簇皆无法越过终层门槛 $T$（此时赢家可以尚未确定） |
| $W\ge T$ 且赢家已锁定 | **立即精确作答** | 既得权重不可减且任何对手或新簇皆无法翻盘（当 $T>H/2$ 时 $W\ge T$ 自动锁定赢家） |
| 其他情形 | **继续采样** | 在允许后缀类下至少存在两条延续导致不同的终层服务输出 |

**带符号计算分解恒等式**：在同一路径上，记 $C_V$ 为只求解加权投票赢家的精确停止成本，$C_S$ 为同时执行选择性门槛的精确停止成本，$d_t$ 为自第 $t$ 层至第 $t+1$ 层的增量生成代价。因状态 $D_t$ 与 $J_t$ 沿路径均单调保持，有
$$C_V - C_S = \sum_{t<L} d_t\big[\mathbf 1\{J_t,\neg D_t\} - \mathbf 1\{D_t,\neg J_t\}\big].$$
首项正贡献来自“赢家未锁定但选择门已确定必拒”（省下无效采样），次项负贡献来自“赢家已锁定但需继续采样确认是否过门”（选择门引起的额外等待）。实证验证入口见 [pact_terminal_audit.py](../scripts/pact_terminal_audit.py) 与 [test_pact_wp16.py](../tests/test_pact_wp16.py)。

### 命题 2　早答与早拒成本可加性的充要边界
设同一阈值下无任何早拒/早答路径 $F$、仅早拒 $P$、仅自适应早答 $A$、双门并用 $B$ 的单题消耗分别为 $C_F,C_P,C_A,C_B$。一般地 $C_B=\min(C_A,C_P)$，直接相加两项节省会多计 $\min(C_F-C_A, C_F-C_P)$。当任意非终层对 $j<\ell$ 均满足
$$\frac{j}{j+m}\ \le\ \frac{H-\ell}{H-j}$$
时，任何发生早答的路径前缀必然排除同层或后续层早拒界触发的可能，从而使两类节省在全路径上逐一互斥，精确成立 $C_F-C_B=(C_F-C_A)+(C_F-C_P)$。典型调度中，`2→4→8` 要求 $m\ge 1$，`1→2→4` 要求 $m\ge 1/2$；当取 `2→4→8, m=0.5` 时，$j=2,\ell=4$ 不满足 $2/2.5 \le 4/6$，可构造双前条权 `0.9375` 接全零使重叠严格发生（WP-16 实测违背验证：`$m=1.0$` `0` 违背，`$m=0.5$` 构造重叠实证 `True`）。

### 命题 3　自适应新增回答的风险分解恒等式
同阈值下终端接受集 $S_F \subseteq S_A$。记新增作答集 $X = S_A \setminus S_F$（内含 $w_X$ 道错题），共同接受集内早答改错数 $b$、早答改对数 $g$，则相对目标风险 $\alpha$ 的超出错误数满足精确恒等式
$$(e_A - \alpha n_A) - (e_F - \alpha n_F) = w_X - \alpha|X| + b - g.$$

---

## 4. 选择性风险认证协议 (`WP-16-v1`)

### 命题 4　固定完整策略族的有限样本 Clopper–Pearson 保证
在题组级独立同分布采样下，对于校准集外**完全预先固定**的 $M$ 个完整序贯策略，在每条候选上统计校准已接受题数 $n$ 与错误数 $e$，构造单侧显著性水平为 $u=\delta/M$ 的 Clopper–Pearson 上界
$$U(e,n;u) = \begin{cases} 1, & n=0 \text{ 或 } e=n, \\ \mathrm{BetaQuantile}_{1-u}(e+1, n-e), & 0 \le e < n. \end{cases}$$
对所有满足 $U \le \alpha$ 的候选策略，联合界严格保证
$$\Pr_{\mathcal D_{\rm cal}}\{\text{返回全拒答}\ \text{或}\ R_{\hat\pi}\le\alpha\}\ \ge\ 1-\delta,$$
其中零错通过所需最少接受数下界为 $n_{\min}=\lceil\log(\delta/M)/\log(1-\alpha)\rceil$（$\alpha=\delta=0.10$ 时，$M=40/80/220/1000$ 分别至少需要 `57 / 64 / 74 / 88` 条接受题组）。

### 4.1 WP-16 对称确认协议 (`wp16_protocol_lock.json`)
- **不可变锁定**：[wp16_protocol_lock.json](../results/pact_wp16/wp16_protocol_lock.json) 在正式评测前锁定主次配对、风险档（主端点 $\alpha=0.10$，辅助 $\alpha\in\{0.08,0.12,0.15,0.20\}$，$\delta=0.10$）、预算比例 `{0.55, 0.65, 0.75, 0.85}` 与 8 源池隔离规程（`1,109` 题跨池/池内 `0` GID、规范串与 `>=0.97` 近重冲突）。
- **无泄漏候选网格 (`Bonf_Fixed40`)**：严格脱离校准分位数分布构造固定等距网格 $\operatorname{round}_6[(0.05+0.945j/39)U_{\max}], j=0,\ldots,39$，彻底切断数据依赖网格带来的隐性多重检验泄露。
- **对称联合校验与现代基线接入**：`Exact-Stop` 与 `Full-PACT` 各自配 `40` 候选以联合 $M=80$（单侧 $\delta/80$）同步认证，同构/跨任务现代基线对比（`ESC_LTT`, `ASC_LTT`, `ReASC_LTT`, `DualThr_LTT`）各自统一使用 $M=40$ 相同检验框架与 SHA-256 `question_group_id` 确定性 `50/50` 划分。
- **`Split_FST_Fixed40` 顺序定序恢复**：从独立划分的 ~25% pilot 中（优先选择满足 $n_{\min}(\delta)$ 且实测错率 $\le 0.85\alpha$ 的最高门槛）确定起点后，仅在剩余 ~75% 校准组上按预设方向依次执行显著性水平 $\delta$（而非 $\delta/M$）的固定序列检验，一遇空集或检验不通过立即中止。

---

## 5. 上凹包络规则与 WP-16 新增部署预测模型

### 5.1 等预算上凹包络规则
构造离散参考前沿时，强制纳入零成本原点 `ABSTAIN_0=(0,0)`，按实测成本升序保留帕累托单调不降点（`free disposal`），并严格遵循上凹准则：当 $x_1 < x_2 < x_3$ 时，凹包络要求斜率严格递减，即 `(y3-y1)/(x3-x1) < (y2-y1)/(x2-x1)`，等价于 `cross = (x2-x1)*(y3-y1) - (y2-y1)*(x3-x1) < 0`。因此当 `cross >= -1e-12`（中间点 `(x2,y2)` 位于或低于弦 `P1-P3`）时弹出中间点（[上凹包络实现](../scripts/run_pact_p0_frontier.py#L575-L615)）。当待评策略覆盖超过参考前沿最高顶点时，在报告中标出 `exceeds_max_hull_cov`；每次 bootstrap 重采样内均基于当前抽样样本的成本与覆盖独立重算包络与插值权重。

### 5.2 `P2-A`：跨拓扑符号成本差 `(C_V - C_S)/C_full` 因果预测器
目标是用完全不泄漏未来采样（仅观测至多 $K\le 4$ 阶段的前缀特征与 `25` 题小样本 pilot）预测未见加密调度 `2→4→6→8` 上的目标符号净差 $(C_V - C_S)/C_{\rm full}$：
1. 由观测前缀直接统计既达层（$K=2, K=4$）精确停止状态分解项 $\hat d_0, \hat d_1 \in \{-1, 0, +1\}$；
2. 利用观测前缀内的领先簇胜率、竞争簇比例与截断/有效得分统计量构造单步前向 3 态转移（领先/对手/无效），展开未见 $K=6$ 层全部 9 种扩展结果下的 `Corollary 1d` 状态，推算 $\widehat{\text{rec}}_6, \widehat{\text{del}}_6$ 并得到零拟合解析估计 `est_2468_analytic_pct` $= 25(\hat d_0+\hat d_1+\widehat{\text{rec}}_6-\widehat{\text{del}}_6)$；
3. 在留一域（`LODO`）源域上用 6 维低自由度特征 $[\text{est\_2468},\hat d_0,\hat d_1,\widehat{\text{rec}}_6,\widehat{\text{del}}_6,\tau]$ 拟合岭回归标定器（`Decomp_LODO_Calib`），同时通过源域内嵌留一残差分位数生成非泄漏 `90%` 预测区间。

### 5.3 `P2-B`：三选一结构化部署选择器与验证开销模型
对给定硬件验证成本比 $c_v/c_g$（例如 RTX 4080S 上 `187.5 ms/trace` 对生成慢耗占比约 `0.002`）、延迟权重 $\lambda_{\rm lat}$、风险上限 $\alpha$ 与每题预算上限分数 $B_{\rm frac}$，有效归一化代价为
$$\mathrm{eff\_cost}(\pi) = \frac{\mathrm{tok}(\pi) + c_v\cdot \mathrm{ver\_calls}(\pi)}{\mathrm{tok}(\text{Full\_K})} + \lambda_{\rm lat}\cdot \frac{K_{\rm end}(\pi)}{H}.$$
在 `Fixed_Full`、`Exact_Stop`、`Full_PACT` 三臂之间，`PACT_StructuredSelector` 在源域上分别拟合仅含 3 项物理对齐特征的**双头岭回归**：
- **成本预测头**（`[pilot_arm_cost, c_v/c_g, λ_lat]`）外加源域 80% 单侧保守残差安全裕度，首先过滤出预测满足 $\widehat{\mathrm{eff\_cost}} + \text{margin} \le B_{\rm frac}$ 的可行臂；
- **效用预测头**（`[pilot_arm_c100, est_cert_power, α, pilot_k1_agree]`）在可行臂中极大化预期百题答对数减去尾部超支惩罚；若全部超预算则回退至最小成本臂。

---

## 6. 零外部依赖离线复现与核验入口

以下全部验证命令均可在实验仓根目录 `D:\project\RiCL-woDAG-v2` 零 API / 零 GPU 直接执行（`Hard-201` 自动路由至仓库自带匿名缓存 [results/pact_wp16/hard201_oof_cache/](../results/pact_wp16/hard201_oof_cache/SHA256SUMS.json)）：

```powershell
# 1. 运行全套 74 项离线单元测试（含 8 项 WP-16 定理/反例/协议/拉丁方并发单测）
.\.venv\Scripts\python.exe -B -m pytest -q

# 2. WP-16 套件快速自检、P0-A..P2 全量生成及 6 臂预算/队列消融生成
.\.venv\Scripts\python.exe -B scripts\run_pact_wp16_suite.py --self-test
.\.venv\Scripts\python.exe -B scripts\run_pact_wp16_suite.py --stage all
.\.venv\Scripts\python.exe -B -W ignore::SyntaxWarning scripts\run_pact_wp16_modern_budget_and_queue.py

# 3. PR #80 精确停止回放与 Hard-201 机制审计
.\.venv\Scripts\python.exe -B scripts\audit_pact_pr80.py
.\.venv\Scripts\python.exe -B -W ignore::SyntaxWarning scripts\audit_pact_pr80.py --permutations
.\.venv\Scripts\python.exe -B -W ignore::SyntaxWarning scripts\audit_pact_pr80.py --hard201

# 4. 在线并发双拉丁方及现代基线臂回环校验与五臂总账汇总（0 API 离线重算）
.\.venv\Scripts\python.exe -B scripts\run_pact_b3_v3_randomized_live.py --dry-run-mock
.\.venv\Scripts\python.exe -B scripts\run_pact_b3_v3_modern_arms.py --dry-run-mock
.\.venv\Scripts\python.exe -B scripts\run_pact_b3_v3_modern_arms.py --summarize-only
```
