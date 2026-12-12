# PACT · 方法对齐、普适理论与严格评测规格书（v3 · Best Paper 审定版）

**版本**：`PACT v3`（Prefix-Adaptive Certified Test-Time Scaling · 通用风险受控自适应采样理论、P0 全量统计修复与 E1–E3 机理闭环，2026-12-12）  
**实现与测试真源**：[`src/ricl_experiment/pact/`](../src/ricl_experiment/pact/__init__.py) · [`tests/test_pact.py`](../tests/test_pact.py)（18/18 通过）· [`run_pact_p0_frontier.py`](../scripts/run_pact_p0_frontier.py) · [`eval_pact_p1_blind120.py`](../scripts/eval_pact_p1_blind120.py) · [`eval_pact_b1_blind260.py`](../scripts/eval_pact_b1_blind260.py) · [`run_pact_tierA_stress_suite.py`](../scripts/run_pact_tierA_stress_suite.py) · [`run_pact_ab_refinement_suite.py`](../scripts/run_pact_ab_refinement_suite.py) · [`run_pact_mechanism_suite.py`](../scripts/run_pact_mechanism_suite.py)  
**论文蓝图**：[PAPER_STORY_PACT.md](PAPER_STORY_PACT.md)  
**实证报告真源（均经修正真上凹包络 + 数据无关 `Fixed40` 网格 + 增量前缀顺序全量重算）**：  
- P0 8 集前沿与正交消融：[`PACT_P0_FRONTIER_REPORT.md`](../results/pact_p0_frontier/PACT_P0_FRONTIER_REPORT.md)  
- P1 独立盲测与在线 L4 闭环：[`PACT_P1_BLIND120_REPORT.md`](../results/pact_p1_blind120/PACT_P1_BLIND120_REPORT.md)  
- B1 扩池盲测（260 / 140-New）：[`PACT_B1_BLIND260_REPORT.md`](../results/pact_b1_blind260/PACT_B1_BLIND260_REPORT.md)  
- Tier A 多验证器 / Score-Agnostic / VecCISC / 敏感性与 `BlindMath-220`：[`PACT_TIERA_STRESS_REPORT.md`](../results/pact_tierA_stress/PACT_TIERA_STRESS_REPORT.md)  
- A/B 精炼（A1 严格四协议 / A2 固定网格联合选参 / B2 单模型同构 / B3 $\delta$ / B4 并发调度）：[`PACT_AB_REFINEMENT_REPORT.md`](../results/pact_ab_refinement/PACT_AB_REFINEMENT_REPORT.md)  
- E1–E3 解剖刀机理与在线账单审计：[`PACT_MECHANISM_SUITE_REPORT.md`](../results/pact_mechanism_suite/PACT_MECHANISM_SUITE_REPORT.md)

---

## 1. 通用问题形式化：风险受控自适应测试时缩放

给定推理问题 $x$（真值答案 $y(x)$）、黑盒推理采样源 $\mathcal{M}$（既可是**单模型同构采样** $\mathcal{M}_A$，也可是**跨家族异构交替采样** $\mathcal{M}_A, \mathcal{M}_B$）及有界过程/结果验证器 $v(\cdot) \in [0, 1]$，设分级扩展预算序列为 $\mathcal{K} = (K_1, K_2, \dots, K_L)$（同构单模型默认 $K=(1,2,4)$；异构跨家族默认三层 $K=(2,4,8)$，另有两层 $(2,8)$ 与四层 $(2,4,6,8)$ 拓扑）。

- **严格到达增量前缀嵌套（Arrival-Order Prefix Nesting）**：轨迹按生成到达顺序严格嵌套 $\mathcal{T}_{K_1} \subset \mathcal{T}_{K_2} \subset \dots \subset \mathcal{T}_{K_L}$。在异构场景中统一采用交错前缀序 $\mathcal{T}_{K_t} = (\tau_1^A, \tau_1^B, \dots, \tau_{K_t/2}^A, \tau_{K_t/2}^B)$，确保离线评测与在线路由逐元素完全一致。
- **增量代表元聚类（Sequential Representative Clustering）**：`ensure_canonical_answers` 对前缀 $\mathcal{T}_K = (\tau_1, \dots, \tau_K)$ 顺次扫描，仅当新轨迹规范答案与既有代表元集合 $\mathcal{R}$ 均不等价时才新增代表元。有效轨迹集合定义为：
  $$\mathcal{V}_K = \{i \in \{1,\dots,K\} : \neg\mathrm{trunc}(\tau_i) \land \hat{y}_K(\tau_i) \neq \bot \land \neg\mathrm{skip\_prm}(\tau_i)\}, \qquad \tilde{v}_i = \mathbf{1}[i \in \mathcal{V}_K]\cdot \mathrm{clip}(v(\tau_i), 0, 1) \in [0, 1].$$
- **Score-Agnostic 基础共识置信度泛函 $\Phi(\mathcal{T}_K, \tilde{v}) \in [0, 1]$**：框架对底层评分函数完全解耦，主要实例化两类代表性共识评分：
  1. **`RISC_Add`（EMNLP 2026，未加权多数 + 均值验证分，抗弱/域外 PRM 噪声更强）**：取有效票数最高簇 $a_K^{\mathrm{maj}} = \arg\max_a |\mathcal{V}_K(a)|$（按票数降序与规范串字典序打破平局），令 $c_a = |\mathcal{V}_K(a)|, S_a = \sum_{i \in \mathcal{V}_K(a)} \tilde{v}_i$：
     $$s_K^{\mathrm{Add}} = \frac{1}{2}\cdot \frac{c_{a_K^{\mathrm{maj}}}}{K} + \frac{1}{2}\cdot \frac{S_{a_K^{\mathrm{maj}}}}{c_{a_K^{\mathrm{maj}}}} \in [0, 1].$$
  2. **`TPCS`（Truncation-Penalized Consensus Support，乘性加权选答，强数学 PRM 下剪枝更紧）**：取累积权重最高簇 $a_K^* = \arg\max_a \sum_{i \in \mathcal{V}_K(a)} \tilde{v}_i$：
     $$s_K^{\mathrm{TPCS}} = \frac{1}{K} \sum_{i \in \mathcal{V}_K(a_K^*)} \tilde{v}_i \in [0, 1], \qquad W_1(K) = K\cdot s_K^{\mathrm{TPCS}},\quad W_{\mathrm{all}}(K) = \sum_{i \in \mathcal{V}_K} \tilde{v}_i.$$

---

## 2. `PACT` 框架：1-DoF 悲观伪计数收缩 × 耦合 LTT 认证 × 精确代数无用剪枝

给定目标选择性风险 $\alpha \in (0, 1)$ 与显著性水平 $\delta \in (0, 1)$，`PACT[Φ]` 通过三项简洁机制将固定预算风险控制升级为序贯自适应计算分配：

### 2.1 1-DoF 悲观伪计数收缩（Pessimistic Pseudo-Count Shrinkage）
在任意层级 $K \in \mathcal{K}$，对原始共识支持度 $s_K = \Phi(\mathcal{T}_K, \tilde{v}) \in [0, 1]$ 施加样本量感知收缩：
$$\tilde{s}_K(m) = \frac{K}{K + m}\, s_K, \qquad m \ge 0 \quad (\text{默认锁定 } m = 1.0).$$
- **概率解释（Beta 悲观先验后验均值）**：将每条轨迹的验证支持度视为对胜出答案正确性的软证据，引入含 $m$ 条虚拟“反证/拒答”伪计数的悲观先验 $p \sim \mathrm{Beta}(0, m)$（即在未观测到轨迹前默认计入 $m$ 条零分反证），则在观测到 $K$ 条轨迹、累积支持度 $W_K = K s_K$ 后的后验均值精确等于：
  $$\mathbb{E}[p \mid \mathcal{T}_K] = \frac{0 + W_K}{0 + m + K} = \frac{K}{K + m}\, s_K = \tilde{s}_K(m).$$
- **跨层阶梯隔离性质**：策略的确定性值域上界为 $U_{\max}(\mathcal{K}, m) = \frac{K_L}{K_L + m}$（纯由策略定义确定，100% 独立于数据），且各层级上界严格阶梯分离（例如异构 $m=1.0$ 时 $\tilde{s}_2 \le 2/3 < \tilde{s}_4 \le 4/5 < \tilde{s}_8 \le 8/9$；同构 $m=1.0$ 时 $\tilde{s}_1 \le 1/2 < \tilde{s}_2 \le 2/3 < \tilde{s}_4 \le 4/5$）。

### 2.2 耦合早停与精确代数无用剪枝控制流
设由数据无关固定网格 LTT 校准锁定单一全局阈值 $\hat{\tau}_\alpha$。对单道测试题，从 $t = 1$ 逐层执行：
1. **接受判定（Accept Gate）**：若当前层合法（同构 $t=1$ 要求 $\mathcal{V}_{K_1} \neq \emptyset$；异构 $t=1$ 要求双家族首轨均有效且规范答案一致 `agree_t1`；$t \ge 2$ 要求 $\mathcal{V}_{K_t} \neq \emptyset$）且 $\tilde{s}_{K_t}(m) \ge \hat{\tau}_\alpha$，立即早停并输出当前胜出答案；
2. **精确代数无用剪枝（Exact Algebraic Futility Pruning，$t < L$）**：实时计算当前前缀对所有未来可达层级 $\mathcal{K}_{>t} = \{K' \in \mathcal{K} : K' > K_t\}$ 的最乐观可实现分数上界 $\mathrm{UB}_t(m)$。若 $\mathrm{UB}_t(m) < \hat{\tau}_\alpha - \epsilon$（$\epsilon = 10^{-12}$ 消除 IEEE-754 浮点误差），立即**早停并拒答（Prune-and-Abstain）**，彻底免除后续 $K_{t+1} \dots K_L$ 的全部生成与验证开销；
3. **否则扩采**：增量采样至 $K_{t+1}$；若到终层 $K_L$ 仍未满足 $\tilde{s}_{K_L}(m) \ge \hat{\tau}_\alpha$，则常规拒答。

---

## 3. 核心理论体系与严格证明

### Lemma 1（Constructive Prefix Cluster Invariance under Sequential Representative Clustering）
按到达顺序严格嵌套的前缀 $\mathcal{T}_{K_1} \subset \dots \subset \mathcal{T}_{K_L}$ 在 `ensure_canonical_answers` 的增量代表元聚类规则下，对任意 $K_t < K'$ 与任意 $i \in \{1, \dots, K_t\}$ 恒有 $\hat{y}_{K'}(\tau_i) = \hat{y}_{K_t}(\tau_i)$，即**前 $K_t$ 条轨迹的簇划分永不因后续扩展而发生簇间合并或重分配**。

**证明**：算法对序列下标 $i = 1, \dots, K'$ 顺次执行，第 $i$ 步的匹配结果仅依赖前 $i-1$ 步已确定的代表元列表 $\mathcal{R}_{i-1}$。由于 $\mathcal{T}_{K_t}$ 是 $\mathcal{T}_{K'}$ 的严格前缀，前 $K_t$ 步的输入序列与代表元列表演化路径逐位恒等；后继 $r = K' - K_t$ 条轨迹只能并入单一既有代表元或新增代表元，永不修改前 $K_t$ 条轨迹的归属。$\blacksquare$

---

### Theorem 1（Universal Exact Futility Pruning Equivalence for Bounded Monotone Aggregators）
设 $\Phi(\mathcal{T}_K, \tilde{v}) \in [0, 1]$ 为任意有界前缀共识评分泛函，其在缩放置换 $\tilde{\Phi}_K = \frac{K}{K+m}\Phi$ 下具有前缀可计算的最乐观未来延拓上界：
$$\mathrm{UB}_t(\Phi; \mathcal{T}_{K_t}) \ge \sup_{\substack{K' \in \mathcal{K}_{>t} \\ \mathcal{T}_{K' \setminus K_t},\; \tilde{v}_{K_t+1:K'} \in [0, 1]^{K'-K_t}}} \tilde{\Phi}_{K'}(\mathcal{T}_{K'}, \tilde{v}_{1:K'}).$$
则对任意数据分布、任意有界验证器 $v(\cdot) \in [0, 1]$、任意阈值 $\tau > 0$ 与任意有效风险校准器 $\mathcal{A}$（如 Fixed-Grid Bonferroni 或 Split-FST）：
1. **逐样本路径恒等**：剪枝策略 $\pi_\tau^{\mathrm{pru}}$ 与未剪枝策略 $\pi_\tau^{\mathrm{unp}}$ 在每一条完整轨迹实现 $\mathcal{T}_{K_L}$ 上产生严格恒等的接受示性 $A_\tau^{\mathrm{pru}} \equiv A_\tau^{\mathrm{unp}}$、输出答案 $\hat{y}_\tau^{\mathrm{pru}} \equiv \hat{y}_\tau^{\mathrm{unp}}$ 与正确示性 $\mathbf{1}[\hat{y}_\tau^{\mathrm{pru}}=y] \equiv \mathbf{1}[\hat{y}_\tau^{\mathrm{unp}}=y]$（违例率严格为 `0`）；
2. **零统计效度损失**：两者产生完全相同的校准阈值 $\hat{\tau}_\alpha^{\mathrm{pru}} = \hat{\tau}_\alpha^{\mathrm{unp}}$，严格保持原风险认证保证 $\mathbb{P}(R_{\mathrm{eval}}(\hat{\tau}_\alpha^{\mathrm{pru}}) \le \alpha) = \mathbb{P}(R_{\mathrm{eval}}(\hat{\tau}_\alpha^{\mathrm{unp}}) \le \alpha) \ge 1 - \delta$；
3. **非负算力节省**：对每条样本的生成与验证成本满足 $C(\pi_\tau^{\mathrm{pru}}, \mathcal{T}_{K_L}) \le C(\pi_\tau^{\mathrm{unp}}, \mathcal{T}_{K_L})$，且凡 $\exists t < L$ 满足未接受且 $\mathrm{UB}_t < \tau$ 时严格小于。

**证明**：仅当直到层 $t$ 均未触发接受且 $\mathrm{UB}_t < \tau$ 时，$\pi_\tau^{\mathrm{pru}}$ 在层 $t$ 提前终止拒答；由上界定义知对一切 $K' \in \mathcal{K}_{>t}$ 必有 $\tilde{\Phi}_{K'} \le \mathrm{UB}_t < \tau$，故 $\pi_\tau^{\mathrm{unp}}$ 在层 $t+1 \dots L$ 同样绝不可能接受而必于 $K_L$ 拒答。因此两者对所有 $\tau$ 逐样本决策完全一致，从而在任意仅依赖接受与错误示性的风险校准器 $\mathcal{A}$ 上产生恒等校准输出与恒等测试风险。$\blacksquare$

**三个闭式推论（Corollaries 1a–1c）**：
- **Corollary 1a（Assumption-Free `Strict` TPCS 上界，零聚类假设）**：不依赖任何等价类稳定性假设，仅由 $\tilde{v}_i \in [0, 1]$ 与 $W_{\mathrm{all}}(K_t) \le K_t$ 及 $f(K') = \frac{W_{\mathrm{all}}(K_t) + K' - K_t}{K' + m}$ 导数 $\frac{m + K_t - W_{\mathrm{all}}}{(K'+m)^2} \ge 0$ 得：
  $$\mathrm{UB}_t^{\mathrm{TPCS\text{-}Strict}}(m) = \frac{W_{\mathrm{all}}(K_t) + (K_L - K_t)}{K_L + m}.$$
- **Corollary 1b（Sequential-Clustering `Cluster` TPCS 紧致上界）**：结合 Lemma 1（既有簇不合并），任意既有簇权重至多增至 $W_1(K_t) + (K' - K_t)$，任意新簇权重至多 $K' - K_t \le W_1(K_t) + (K' - K_t)$，由同样单调性得：
  $$\mathrm{UB}_t^{\mathrm{TPCS\text{-}Cluster}}(m) = \frac{W_1(K_t) + (K_L - K_t)}{K_L + m} \le \mathrm{UB}_t^{\mathrm{TPCS\text{-}Strict}}(m).$$
- **Corollary 1c（Score-Agnostic `RISC-Add` 精确闭式上界）**：结合 Lemma 1，记既有各簇 $(c_a, S_a)$、最大票数 $c_{\max}$ 及除 $a$ 外他簇最高票数 $c_{\max}^{\mathrm{other}}(a)$，对 $r = K' - K_t$ 由 $\frac{\mathrm{d}}{\mathrm{d}r_a}\!\left(\frac{c_a+r_a}{2K'}+\frac{S_a+r_a}{2(c_a+r_a)}\right) = \frac{1}{2K'} + \frac{c_a-S_a}{2(c_a+r_a)^2} > 0$ 得精确闭式上界：
  $$\mathrm{UB}_t^{\mathrm{Add}}(m) = \max_{K' \in \mathcal{K}_{>t}} \frac{K'}{K'+m} \max\!\left\{\max_{a:\; c_a + r \ge c_{\max}^{\mathrm{other}}(a)} \left(\frac{c_a + r}{2K'} + \frac{S_a + r}{2(c_a + r)}\right),\;\; \mathbf{1}[r \ge c_{\max}]\left(\frac{r}{2K'} + \frac{1}{2}\right)\right\}.$$

---

### Theorem 2（Finite-Sample Risk Control & Degrees-of-Freedom vs. Certification Power Trade-off）
设校准集 $\mathcal{D}_{\mathrm{cal}}$（题组数 $n_{\mathrm{cal}}$）与测试集 $\mathcal{D}_{\mathrm{eval}}$ 按题组可交换，使用与校准/测试数据**完全独立预先固定**的网格 $\Lambda_{\mathrm{fixed}} = \{0.05\,U_{\max} + \frac{j}{M-1}(0.945\,U_{\max})\}_{j=0}^{M-1}$（$M = 40$），在单边 Clopper-Pearson 上界水平 $u = \delta / |\Lambda|$ 下执行 LTT 校准。则：
1. **严格有限样本风险保证**：对任意固定或序贯策略（含 `PACT`），均严格满足 $\mathbb{P}(R_{\mathrm{eval}}(\hat{\tau}_\alpha) \le \alpha) \ge 1 - \delta$；
2. **多阈值自由度–功效权衡（DoF–Power Trade-off）**：
   - **独立 $L$-层自由阈值 $(\tau_1, \dots, \tau_L) \in \Lambda^L$**：假设空间规模指数扩张为 $M_{\mathrm{tot}} = M^L$（即使加单调约束 $\tau_1 \ge \dots \ge \tau_L$ 亦达 $\binom{M+L-1}{L} = \Theta(M^L/L!)$），导致零错最小可认证风险下界急剧恶化为：
     $$\alpha_{\min}(n_{\mathrm{cal}}, \delta, M_{\mathrm{tot}}) = 1 - \left(\frac{\delta}{M_{\mathrm{tot}}}\right)^{1/n_{\mathrm{cal}}} \approx \frac{\ln(M_{\mathrm{tot}}/\delta)}{n_{\mathrm{cal}}} = \Omega\!\left(\frac{L\ln M}{n_{\mathrm{cal}}}\right),$$
     等价于有效校准样本量萎缩 $O(L)$ 倍；两阶段数据拆分学习分层偏移（留 $\rho n_{\mathrm{cal}}$ 定偏移、$(1-\rho)n_{\mathrm{cal}}$ 做 1D LTT）则直接损失 $\rho$ 比例样本量，令下界放大为 $\frac{1}{1-\rho}\alpha_{\min}$；
   - **无收缩共享阈值（$m=0$，1-DoF）**：虽保持 $M_{\mathrm{tot}} = M$，但允许高方差小 $K$ 错误共识（$\tilde{s}_{K_1} \to 1$）直接混入最高分尾，抬高顶部条件错率 $\epsilon_{\mathrm{top}}$，使 Clopper-Pearson 上界越过 $\alpha$；
   - **1-DoF 悲观伪计数收缩（$m > 0$）**：在**零额外多重检验自由度（$M_{\mathrm{tot}} = M$）**下将小 $K$ 层上界严格压低至 $\frac{K_1}{K_1+m} < \frac{K_L}{K_L+m}$，以最优有限样本统计功效同步破解“尾部污染”与“维数灾难”。$\blacksquare$

---

### Remark 3（Cold-Start Trap of Selective-Risk FST & Strictly Valid Split-Order FST）
在**选择性风险** $\mathbb{P}(Y \neq \hat{Y} \mid A=1)$ 的固定序贯检验（FST）中，从最高阈值 $\tau_1$ 向低阈值逐点检验的朴素无跳空 FST 面临结构性冷启动陷阱：当最高阈值处接受样本数 $n_{\mathrm{acc}}(\tau_1)$ 极小时，即便零错误，Clopper-Pearson 上界 $1 - \delta^{1/n_{\mathrm{acc}}(\tau_1)}$ 亦必然大于 $\alpha$，触发检验立刻终止（全量实证 40/40 配置覆盖率均塌缩至 `0.0%`）；而若依据校准集碰巧跳过 `n_acc == 0` 格点则破坏预设顺序的数据无关假设。  
**严格有效修复（`Split_FST_Fixed40`）**：按 `question_group_id` 确定性将 $\mathcal{D}_{\mathrm{cal}}$ 拆分为互不相交的 `pilot`（25%）与 `test`（75%）；仅基于 `pilot` 选择具备足够样本量与安全经验风险的确定起测点 $j_0$，再在独立 `test` 切片上从 $j_0$ 起以水平 $\delta$ 执行**严格无跳空** FST（遇到首个 `n_acc == 0` 或 `UCB > alpha` 立即终止）。条件于 `pilot` 后检验顺序完全固定，故无条件 FWER 严格 $\le \delta$。

---

## 4. 审定统一评测协议与一键复现命令

### 4.1 四项铁律评测口径（已全部固化并由 18 项单元测试守卫）
1. **严格数据无关固定网格**：全量主评测统一采用 `Bonf_Fixed40`（$M=40$, 独立于任何校准/测试数据，按策略确定性值域上界 $U_{\max} = \frac{K_L}{K_L+m}$ 等距构造）；历史 `Bonf_OS40` 仅留作 A1 协议对比中的 legacy 对照。
2. **修正后真单调上凹包络 + 免费拒答锚点**：`_monotone_upper_concave_hull` 严格保留顺时针上凹顶点（`cross >= -1e-12` 时弹出下凸被支配点），并纳入合法的零成本拒答锚点 `("ABSTAIN_0", 0.0, 0.0)`，代表包含免费拒答在内的全部固定预算随机混合可行域；同步报告 **Iso-Cost ΔCov (95% CI, p)** 与 **Matched-Cov Token Saving (%)** 双主指标。
3. **Apples-to-Apples 同评分器解耦对照**：核心主结论严格区分 `PACT[TPCS]` vs `Fixed-Hull[TPCS]` 与 `PACT[RISC-Add]` vs `Fixed-Hull[RISC-Add]`，消除评分函数差异与序贯控制框架差异的变量混杂。
4. **严格增量前缀顺序与 `Strict/Cluster` 双审计**：全部离线脚本采用 `[a0, b0, a1, b1, ...]` 交错前缀顺序，与在线路由器 100% 一致；全仓 **172 项正式审计**（含 `Cluster`、`Strict`、`CertRISCAdd`、同构、联合选参）全部通过 `0/0` 失配断言。

### 4.2 全套一键复现指令（均在 `D:\project\RiCL-woDAG-v2` 根目录执行）
1. 单元测试（18 项，含凸包/固定网格/前缀聚类/Split-FST）：`.venv\Scripts\python.exe -m pytest -q tests/test_pact.py`
2. P0 前沿与正交消融：`.venv\Scripts\python.exe -W ignore scripts/run_pact_p0_frontier.py --n-perms 100 --n-boot 2000 --seed 42`
3. P1 独立盲测与在线总结：`.venv\Scripts\python.exe -W ignore scripts/eval_pact_p1_blind120.py --n-perms 100 --n-boot 2000 --seed 42`
4. B1 扩池盲测（260 / 140-New）：`.venv\Scripts\python.exe -W ignore scripts/eval_pact_b1_blind260.py --n-perms 100 --n-boot 2000 --seed 42`
5. Tier A 多验证器 / Score-Agnostic / VecCISC / BlindMath-220：`.venv\Scripts\python.exe -W ignore scripts/run_pact_tierA_stress_suite.py --n-perms 100 --n-boot 2000 --seed 42`
6. A/B 精炼套件（A1 四协议 / A2 联合选参 / B2 同构单模型 / B3 $\delta$ / B4 队列仿真）：`.venv\Scripts\python.exe -W ignore scripts/run_pact_ab_refinement_suite.py --n-perms 100 --n-boot 2000 --seed 42`
7. E1–E3 解剖刀机理与 B3 v2 在线账单审计：`.venv\Scripts\python.exe -W ignore scripts/run_pact_mechanism_suite.py --n-perms 100 --n-boot 2000 --seed 42`
