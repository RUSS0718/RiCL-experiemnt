# Certified PACT · 方法对齐、理论证明与算法规格书（v2 定稿）

**版本**：`Certified PACT`（Coupled Risk-Certified Sequential Test-Time Scaling · Stage 0–1 / P0 / P1 / Tier A 全套实证与理论定稿，2026-12-11）  
**实现与评测真源**：[`src/ricl_experiment/pact/`](../src/ricl_experiment/pact/__init__.py) · [`run_pact_p0_frontier.py`](../scripts/run_pact_p0_frontier.py) · [`eval_pact_p1_blind120.py`](../scripts/eval_pact_p1_blind120.py) · [`run_pact_tierA_stress_suite.py`](../scripts/run_pact_tierA_stress_suite.py)  
**论文蓝图**：[PAPER_STORY_PACT.md](PAPER_STORY_PACT.md)  
**预注册协议锁**：[`preregistration_lock_certified_pact.json`](../results/pact_p0_frontier/preregistration_lock_certified_pact.json)  
**核心实证报告真源**：  
- Stage 0 红队淘汰审计：[`PACT_STAGE0_REDTEAM_REPORT.md`](../results/pact_stage0_redteam/PACT_STAGE0_REDTEAM_REPORT.md) · [`DEDUP_AUDIT.json`](../results/pact_stage0_redteam/DEDUP_AUDIT.json)  
- Stage 1 机制探针与门禁：[`PACT_STAGE1_PROBES_REPORT.md`](../results/pact_stage1_probes/PACT_STAGE1_PROBES_REPORT.md)  
- P0 8 集前沿与 Hard-201 锁型：[`PACT_P0_FRONTIER_REPORT.md`](../results/pact_p0_frontier/PACT_P0_FRONTIER_REPORT.md)  
- P1 独立盲测与在线 L4 闭环：[`PACT_P1_BLIND120_REPORT.md`](../results/pact_p1_blind120/PACT_P1_BLIND120_REPORT.md)  
- Tier A 多验证器 / Score-Agnostic / VecCISC / 敏感性与 BlindMath-220：[`PACT_TIERA_STRESS_REPORT.md`](../results/pact_tierA_stress/PACT_TIERA_STRESS_REPORT.md)

---

## 1. 问题形式化与前缀因果黑盒条件

给定推理问题 $x$（真值答案 $y(x)$）与两支互补黑盒推理模型家族 $\mathcal{M}_A, \mathcal{M}_B$，设分级扩展预算层级为 $\mathcal{K} = (K_1, K_2, \dots, K_L)$（默认三层 $K=(2,4,8)$，另有两层 $(2,8)$ 与四层 $(2,4,6,8)$ 拓扑对照），各层级均衡交叉抽取各 $K_t/2$ 条候选轨迹构成前缀 $\mathcal{T}_{K_t}(x) = (\tau_1, \dots, \tau_{K_t})$。每条轨迹 $\tau_i$ 仅可观测生成文本、Token 消耗 $c_i$、`latency_s`、长度截断标记 `is_length_truncated` 及可选黑盒过程验证器（PRM）打分。

- **有效集合与防御性分数裁剪**：对当前前缀 $\mathcal{T}_K$ 按顺序执行前缀等价答案聚类 $\hat{y}_K(\tau_i) = \mathcal{C}(\mathcal{T}_K)_i \in \Sigma \cup \{\bot\}$（由 `_cluster_equivalent_answers` 保证前缀单调聚类不变性，不读取任何后续未生成轨迹）。记非截断且有有效答案、无需跳过验证的索引集合为：
  $$\mathcal{V}_K = \{i \in \{1,\dots,K\} : \neg\mathrm{trunc}(\tau_i) \land \hat{y}_K(\tau_i) \neq \bot \land \neg\mathrm{skip\_prm}(\tau_i)\}.$$
  对任意外部或适配验证器 $v(\tau_i)$，统一做边界裁剪与失效置零：$\tilde{v}_i = \mathbf{1}[i \in \mathcal{V}_K]\cdot \mathrm{clip}(v(\tau_i), 0, 1) \in [0, 1]$。
- **两类通用底层选答与基础置信度（Score-Agnostic Base Scores）**：
  1. **Truncation-Penalized Consensus Support (`TPCS`)**：先按累积权重聚簇确定候选胜出答案 $a_K^* = \arg\max_{a \in \Sigma} \sum_{i \in \mathcal{V}_K(a)} \tilde{v}_i$，其原始全池支持度为：
     $$s_K^{\mathrm{TPCS}} = \frac{1}{K} \sum_{i \in \mathcal{V}_K(a_K^*)} \tilde{v}_i \in [0, 1], \qquad W_1(K) = K \cdot s_K^{\mathrm{TPCS}}.$$
  2. **Additive Risk-Aware Agreement (`RISC_Add`, EMNLP 2026)**：先按未加权有效票数确定多数答案 $a_K^{\mathrm{maj}} = \arg\max_{a} |\mathcal{V}_K(a)|$（按票数降序与规范串字典序打破平局），令 $c_a = |\mathcal{V}_K(a)|$、$S_a = \sum_{i \in \mathcal{V}_K(a)} \tilde{v}_i$，其原始置信度为：
     $$s_K^{\mathrm{Add}} = \frac{1}{2}\cdot \frac{c_{a_K^{\mathrm{maj}}}}{K} + \frac{1}{2}\cdot \frac{S_{a_K^{\mathrm{maj}}}}{c_{a_K^{\mathrm{maj}}}} \in [0, 1].$$

---

## 2. `Certified PACT` 框架：耦合认证、样本量收缩与精确代数无用剪枝

`Certified PACT` 将 Learn-then-Test（LTT）风险认证直接耦合进多层级推理采样控制流，对任意基础评分 $s_K \in \{s_K^{\mathrm{TPCS}}, s_K^{\mathrm{Add}}\}$ 由以下三项协同机制组成：

### 2.1 跨层级样本量收缩（Sample-Size Shrinkage）
在任意停采或候选输出层 $K \in \mathcal{K}$，对原始分数施加面向有效总算力 $K$ 的贝叶斯/经验收缩：
$$\tilde{s}_K(m) = \frac{K}{K + m}\, s_K, \qquad m \ge 0.$$
默认主锁配置仅基于 `Hard-201` 选型锁定 **$m = 1.0$、三层拓扑 `2→4→8`**（`CertPACT_Tri248_m1.0`；对应 `RISC_Add` 实例为 `CertRISCAdd_Tri248_m1.0`）。在固定 $K$ 策略中乘以常数 $\frac{K}{K+m}$ 不改变样本顺序；但在跨 $K \in \{2,4,8\}$ 共享单一风险阈值 $\tau_\alpha$ 的序贯策略中，该收缩压制小样本前缀的高方差上界，严格限制 $\tilde{s}_K(m) \le \frac{K}{K+m}$（如 $m=1.0$ 时 $\tilde{s}_2 \le 0.6667 < \tilde{s}_4 \le 0.8000 < \tilde{s}_8 \le 0.8889$）。

### 2.2 耦合早停与风险认证策略（Coupled Stopping-and-Certification）
给定目标选择性风险上限 $\alpha \in (0, 1)$ 与 LTT 校准得到的单一全局阈值 $\tau_\alpha$，在每条题目上的序贯决策从 $t = 1$（$K_1=2$）逐级执行：
1. **接受判定（Accept Gate）**：在 $t=1$（$K_1=2$），要求两条来自 $\mathcal{M}_A,\mathcal{M}_B$ 的前缀均有效且规范答案一致（`agree_t1`）且 $\tilde{s}_{K_1}(m) \ge \tau_\alpha$；在 $t \ge 2$，要求 $\mathcal{V}_{K_t} \neq \emptyset$ 且 $\tilde{s}_{K_t}(m) \ge \tau_\alpha$。一旦满足，立即停采并输出当前胜出答案；
2. **精确代数无用剪枝（Exact Algebraic Futility Pruning，仅在未接受且 $t < L$ 时触发）**：计算当前前缀对全部未来可达层级 $\mathcal{K}_{>t} = \{K' \in \mathcal{K} : K' > K_t\}$ 的可实现分数精确上界 $\mathrm{UB}_t(m)$。若 $\mathrm{UB}_t(m) < \tau_\alpha - \epsilon$（实际工程容差 $\epsilon = 10^{-12}$ 消除 IEEE-754 浮点舍入误剪），立即**早停并拒答（Prune-and-Abstain）**，彻底省去 $K_{t+1} \dots K_L$ 的剩余生成与验证开销；
3. **否则扩采**：继续生成至下一层级 $K_{t+1}$；若到终层 $K_L$ 仍未达到 $\tau_\alpha$，则常规拒答（Abstain）。

> **历史变体清晰定位**：
> - 旧版 `PACT-1Pass`（固定早停门控 $\tau_{\text{gate}}=0.50$ 后置 LTT）在当前框架中定格为 **`Decoupled_PACT` 消融基线**；
> - 启发式 `Stop-Loss` 经 Stage 0 完整 5-Seed 全方差对照检验（`0/7` 数据集显著胜过随机同预算早停），已正式从主方法与贡献列表退役。

### 2.3 两类得分的精确代数上界闭式解
- **TPCS 精确上界**（设 $W_{\mathrm{base}} \in \{W_1(K_t),\; W_{\mathrm{all}}(K_t)\}$，其中 $W_{\mathrm{all}}(K_t) = \sum_{i \in \mathcal{V}_{K_t}} \tilde{v}_i$）：
  $$\mathrm{UB}_t^{\mathrm{TPCS}}(m) = \max_{K' \in \mathcal{K}_{>t}} \frac{W_{\mathrm{base}} + (K' - K_t)}{K' + m} = \frac{W_{\mathrm{base}} + (K_L - K_t)}{K_L + m}.$$
  $W_{\mathrm{base}}=W_1(K_t)$ 对应紧致的簇上界（`cluster`），$W_{\mathrm{base}}=W_{\mathrm{all}}(K_t)$ 对应忽略聚簇结构的严格保守回退上界（`strict`）。
- **RISC-Add 精确上界**：记 $\mathcal{V}_{K_t}$ 中各已有答案簇票数与分数和为 $\{(c_a, S_a)\}_{a \in \Sigma_t}$（空集记 $c_{\max}=0$），全局最大前缀票数为 $c_{\max}$，除答案 $a$ 外的其他簇最高前缀票数为 $c_{\max}^{\mathrm{other}}(a)$。对每个 $K' \in \mathcal{K}_{>t}$，令 $r = K' - K_t$：
  $$\mathrm{UB}_t^{\mathrm{Add}}(m) = \max_{K' \in \mathcal{K}_{>t}} \frac{K'}{K'+m} \max\!\left\{\max_{a \in \Sigma_t:\; c_a + r \ge c_{\max}^{\mathrm{other}}(a)} \left(\frac{c_a + r}{2K'} + \frac{S_a + r}{2(c_a + r)}\right),\;\; \mathbf{1}[r \ge c_{\max}]\left(\frac{r}{2K'} + \frac{1}{2}\right)\right\}.$$

---

## 3. 理论保障与完整证明

### Proposition 1（Exact Algebraic Futility Pruning Equivalence）
设在所有轨迹上验证器得分满足 $v(\tau_i) \in [0, 1]$ 且答案聚簇遵循前缀单调不变性（$\mathcal{C}(\mathcal{T}_{K_t})$ 作为 $\mathcal{T}_{K'}$ 前缀划分不随 $K' > K_t$ 发生簇间合并）。对于任意阈值 $\tau > 0$、收缩参数 $m \ge 0$ 与层次序列 $\mathcal{K} = (K_1, \dots, K_L)$：
- **(a) [TPCS]** 对任意未来层级 $K' \in \mathcal{K}_{>t}$，有 $\tilde{s}_{K'}^{\mathrm{TPCS}}(m) \le \mathrm{UB}_t^{\mathrm{TPCS}}(m)$（对 `cluster` 与 `strict` 均成立）；
- **(b) [RISC-Add]** 对任意未来层级 $K' \in \mathcal{K}_{>t}$，有 $\tilde{s}_{K'}^{\mathrm{Add}}(m) \le \mathrm{UB}_t^{\mathrm{Add}}(m)$；
- **(c) [逐样本策略等价]** 剪枝版策略 $\pi^{\mathrm{pru}}_\tau$ 与未剪枝策略 $\pi^{\mathrm{unp}}_\tau$ 在每一条轨迹实现 $\mathcal{T}_{K_L}$ 上产生**逐点恒等**的接受示性变量 $A_\tau^{\mathrm{pru}} \equiv A_\tau^{\mathrm{unp}}$、输出答案 $\hat{y}_\tau^{\mathrm{pru}} \equiv \hat{y}_\tau^{\mathrm{unp}}$ 与正确示性变量 $\mathbf{1}[\hat{y}_\tau^{\mathrm{pru}} = y] \equiv \mathbf{1}[\hat{y}_\tau^{\mathrm{unp}} = y]$（违例率严格为 `0`）。

**证明**  
先证前缀聚类不合并性：`_cluster_equivalent_answers` 按前缀序号 $i = 1, \dots, K_t, \dots, K'$ 顺次处理答案串，仅当新样本与既有代表元均不等价时才新增代表元。因此 $\mathcal{T}_{K_t}$ 阶段形成的规范簇互不相交且不随后续扩展而合并；后继 $r = K' - K_t$ 条轨迹中每条有效轨迹仅能并入单一既有簇或开启新簇（失效/截断轨迹在 $\mathcal{V}_{K'}$ 与 $\mathcal{V}_{K_t}$ 中均不计票）。

- **(a) 证明**：令后继 $r = K' - K_t$ 条轨迹各带 $\tilde{v}_j \in [0, 1]$。若 $K'$ 阶段胜出者为既有簇 $a$，则其累积权重 $\sum_{i \in \mathcal{V}_{K'}(a)} \tilde{v}_i \le \sum_{i \in \mathcal{V}_{K_t}(a)} \tilde{v}_i + r \le W_1(K_t) + r \le W_{\mathrm{all}}(K_t) + r$；若胜出者为全新簇，其权重至多为 $r \le W_{\mathrm{base}} + r$（因 $W_{\mathrm{base}} \ge 0$）。于是对任意 $W_{\mathrm{base}} \in \{W_1(K_t), W_{\mathrm{all}}(K_t)\}$ 均有 $\tilde{s}_{K'}^{\mathrm{TPCS}}(m) \le f(K') := \frac{W_{\mathrm{base}} + K' - K_t}{K' + m}$。因每个有效样本权至多为 $1$ 故 $W_{\mathrm{base}} \le K_t$，且 $m \ge 0$，求导得
  $$\frac{\mathrm{d}}{\mathrm{d}K'}f(K') = \frac{(K'+m) - (W_{\mathrm{base}} + K' - K_t)}{(K'+m)^2} = \frac{m + K_t - W_{\mathrm{base}}}{(K'+m)^2} \ge 0.$$
  因此 $f(K')$ 关于 $K'$ 单调不减，上界必在最大终层 $K_L$ 处取得，证毕。

- **(b) 证明**：设在 $K' \in \mathcal{K}_{>t}$ 阶段胜出多数簇为 $a$，且在 $r = K' - K_t$ 条后续轨迹中共有 $r_a \in [0, r]$ 条有效轨迹落入 $a$。  
  情形 1（$a$ 为既有簇 $(c_a, S_a)$）：由于既有其他簇在新池中至少保留 $c_{\max}^{\mathrm{other}}(a)$ 票，$a$ 要在票数最大（含平局字典序反超）规则下胜出，必须满足 $c_a + r \ge c_a + r_a \ge c_{\max}^{\mathrm{other}}(a)$。给定 $r_a$，因新增每轨得分至多为 $1$，有 $s_{K'}^{\mathrm{Add}} \le g_a(r_a) := \frac{c_a + r_a}{2K'} + \frac{S_a + r_a}{2(c_a + r_a)}$。注意到
  $$\frac{\mathrm{d}}{\mathrm{d}r_a}g_a(r_a) = \frac{1}{2K'} + \frac{c_a - S_a}{2(c_a + r_a)^2}.$$
  因为每条既有轨权至多为 $1$，必有 $S_a \le c_a$ 且 $c_a + r_a \ge 1$，故导数严格大于 $0$，$g_a(r_a) \le g_a(r)$ 在 $r_a = r$ 处取到严格上界。  
  情形 2（$a$ 为全新簇，$c_a = S_a = 0$）：须有 $r \ge r_a \ge c_{\max}$ 且 $r_a \ge 1$，此时 $s_{K'}^{\mathrm{Add}} \le \frac{r_a}{2K'} + \frac{1}{2} \le \frac{r}{2K'} + \frac{1}{2}$。对两类可能候选与所有 $K' \in \mathcal{K}_{>t}$ 取最大值即证 $\tilde{s}_{K'}^{\mathrm{Add}}(m) \le \mathrm{UB}_t^{\mathrm{Add}}(m)$。

- **(c) 证明**：当且仅当直到层 $t$ 均未触发接受且满足 $\mathrm{UB}_t(m) < \tau$ 时，$\pi^{\mathrm{pru}}_\tau$ 在层 $t$ 早停并拒答；由 (a)/(b) 知对一切 $K' > K_t$ 均有 $\tilde{s}_{K'}(m) \le \mathrm{UB}_t(m) < \tau$，故 $\pi^{\mathrm{unp}}_\tau$ 在层 $t+1 \dots L$ 上同样绝不可能接受而必于 $K_L$ 拒答。因此两者对任意前缀序列在相同最早期层（若接受）返回同一答案，或在未接受时共同拒答。$\blacksquare$

> **结构性推论（TPCS vs RISC-Add 剪枝紧致度与抗噪互补）**：当早期前缀存在竞争簇（如 $K_t=2$ 出现 1:1 分裂）时，`TPCS` 直接按 $\max$ 簇乘性权重界定剩余上界而无需保留次优簇；而 `RISC_Add` 必须允许非当前最高分簇靠后续全部倒向实现反超（$c_a + r \ge c_{\max}^{\mathrm{other}}$）且带固定加法项 $\frac{1}{2}$，故分歧池上 `TPCS` 剪枝更紧；反之在域外科学问答上，未加权选答赋予 `RISC_Add` 更强的 PRM 噪声鲁棒性。

---

### Proposition 2（Finite-Sample LTT Risk Control Preservation & Feasibility Floor）
记校准集 $\mathcal{D}_{\mathrm{cal}}$ 与测试集 $\mathcal{D}_{\mathrm{eval}}$ 按题组独立同分布/可交换采样（$n_{\mathrm{cal}} = |\mathcal{D}_{\mathrm{cal}}|$），候选阈值网格 $\Lambda = \mathrm{Unique}_M(\{\tilde{s}_{K}(m)\})$（规模 $|\Lambda| \le M$，默认 $M=40$）仅由合法轨迹分数的顺序统计量构成，LTT 在显著性预算 $\delta$ 下以 Bonferroni 校正水平 $u = \delta / |\Lambda|$ 求解精确 Clopper-Pearson 上置信界 $\mathrm{UCB}_{\mathrm{CP}}(\hat{e}; n_{\mathrm{acc}}, u)$，锁定 $\hat{\tau}_\alpha = \arg\max_{\tau \in \Lambda:\; \mathrm{UCB}_{\mathrm{CP}} \le \alpha} \hat{n}_{\mathrm{acc}}(\tau)$（不可行则取 $1.01$ 全部拒答）。则：
- **(a) [LTT 风险保证严格不变]** 引入 Proposition 1 的精确代数剪枝后，校准集候选网格 $\Lambda$、所选阈值 $\hat{\tau}_\alpha$ 与测试风险满足严格一致的有限样本保证：
  $$\mathbb{P}\!\left(R_{\mathrm{eval}}(\hat{\tau}_\alpha^{\mathrm{pru}}) \le \alpha\right) = \mathbb{P}\!\left(R_{\mathrm{eval}}(\hat{\tau}_\alpha^{\mathrm{unp}}) \le \alpha\right) \ge 1 - \delta;$$
- **(b) [最小可认证风险统计学下界]** 对任意分类器准确率与校准样本量 $n_{\mathrm{cal}}$，当固定网格上限 $M$ 时，任何风险目标低于零错极限下界
  $$\alpha_{\min}(n_{\mathrm{cal}}, \delta, M) = 1 - \left(\frac{\delta}{M}\right)^{1/n_{\mathrm{cal}}}$$
  的区域在有限样本下**必然不可行**（覆盖率强制为 `0%`）；且当校准分布与目标分布不满足可交换性（$p_0^{\mathrm{eval}} \gg p_0^{\mathrm{cal}}$）时，零调参迁移不再享有上述风险认证保证。

**证明**  
- **(a) 证明**：候选阈值池 $\Lambda$ 仅抽取各层可行分数 $\tilde{s}_K(m)$（与剪枝门控无关），故 $\Lambda^{\mathrm{pru}} = \Lambda^{\mathrm{unp}}$；由 Proposition 1(c)，对一切 $\tau \in \Lambda$ 与一切校准/测试题组样本，接受示性与错误示性严格相等，因此每格点的 $(n_{\mathrm{acc}}(\tau), \hat{e}(\tau))$、Clopper-Pearson 上界与最优化选出阈值 $\hat{\tau}_\alpha$ 逐抽样一致。在 $\mathcal{D}_{\mathrm{cal}}$ 与 $\mathcal{D}_{\mathrm{eval}}$ 题组可交换下，根据 LTT 多重假设检验（Angelopoulos et al., 2021）及精确单边二项上界有效覆盖性，控制 FWER $\le \delta$ 直接给出 $\mathbb{P}(R_{\mathrm{eval}}(\hat{\tau}_\alpha) \le \alpha) \ge 1 - \delta$。
- **(b) 证明**：即使全校准集零错误（$\hat{e}=0$）且全部接受（$n_{\mathrm{acc}} \le n_{\mathrm{cal}}$），Clopper-Pearson 上界为 $B^{-1}(1 - u;\; 1, n_{\mathrm{acc}}) = 1 - u^{1/n_{\mathrm{acc}}} \ge 1 - u^{1/n_{\mathrm{cal}}} = 1 - (\delta/M)^{1/n_{\mathrm{cal}}}$。若 $\alpha < 1 - (\delta/M)^{1/n_{\mathrm{cal}}}$，集合 $\{\tau \in \Lambda : \mathrm{UCB}_{\mathrm{CP}} \le \alpha\}$ 恒为空集。代入 $\delta=0.10, M=40$ 即得 $n_{\mathrm{cal}}=20 \Rightarrow 25.89\%$、$n_{\mathrm{cal}}=60 \Rightarrow 9.50\%$、$n_{\mathrm{cal}}=110 \Rightarrow 5.30\%$。$\blacksquare$

---

### Proposition 3（Mechanism of Super-Additive Coupled × Shrinkage Interaction）
在正交消融（固定/解耦 vs 耦合策略 × 是否引入样本量收缩 $m>0$）下：
1. **固定预算 $K$ 下收缩呈严格零收益**：$s \mapsto \frac{K}{K+m}s$ 在固定 $K$ 下为正比例单调变换，顺序统计量与排序结构完全不变，故对 LTT 等风险覆盖率的增量恒为 `0`；
2. **解耦早停存在双重失配**：预固定门控（如 `t=0.50`）独立于风险参数 $\alpha$，严格 $\alpha$ 下提前冻结不可恢复低分输出或宽松 $\alpha$ 下过度扩采；
3. **无收缩序贯停止（$m=0$）遭遇跨层异方差尾部污染**：当 $m=0$ 时，小样本层（$K=2$）允许以两条共识高分轨触及极高分（$\tilde{s}_2 \to 1$），但 $K=2$ 样本方差大（错误共识率高）；该类少量高分错题混入 $\tilde{s} \approx 1$ 最高分端，在 Clopper-Pearson 高置信度惩罚下迫使阈值 $\hat{\tau}_\alpha$ 被推至不可行，从而塌缩高置信层覆盖率；
4. **协同机制**：仅当耦合序贯阈值与正收缩 $m>0$ 并用时，$\tilde{s}_{K_t}(m) \le \frac{K_t}{K_t+m}$ 将 $K=2$ 极值严格限制在高层上界之下（如 $m=1.0$ 时 $\tilde{s}_2 \le 2/3 < \tilde{s}_4 \le 4/5 < \tilde{s}_8 \le 8/9$），强制高严约束区间自动过滤低证据早停错例、保留高置信 $K=4/8$ 样本，形成超加性 2×2 交互增益（DiD $> 0$）。$\blacksquare$

---

## 4. 统一评测协议、竞品口径与全套复现命令

### 4.1 统一评测与统计检验口径
- **多排列与簇 Bootstrap**：全部离线多集基准统一执行 `n_perms=100` 次随机轨迹排列 × `n_boot=2000` 次按 `question_group_id` 聚簇配对 Bootstrap（`seed=42`）。
- **分组隔离 50/50 LTT 校准与严格零泄漏锁定**：所有数据集内部 LTT 校准均基于 `question_group_id` 的 SHA-256 确定性 50/50 划分、`LTT_DELTA=0.10`、`MAX_GRID_POINTS=40` 与精确 `float64` 顺序统计量候选点；模型/超参锁定严格只看 `Hard-201`，锁定参数为 `CertPACT_Tri248_m1.0`。
- **单调上凹包络等成本基准（Iso-Cost Frontier）**：在同一风险目标 $\alpha$ 下，对固定预算竞品 $K \in \{2,4,6,8\}$ 的实测 `(avg_tok, mean_coverage)` 构造单调不减上凹包络（代表所有固定 K 策略随机混合的理论帕累托最优包络），在序贯策略实测 Token 处线性插值求解精确同预算参考覆盖率及配对簇 Bootstrap `95% CI` 与 `p-value`。
- **去重隔离**：新采集盲测集 `BlindOmniCert-120` 针对既有 7 个数据池（`Hard-310`, `frozen200`, `fresh2025`, `GPQA`, `Blind2026-90`, `BlindDeepMath-100`, `wp14_probe`）执行 SHA-256、80 字符规范前缀、题组 ID 及 5-gram Jaccard $\ge 0.85$ 四重过滤（`overlap=0`, 最大保留 5-gram 仅 `0.4375`）；合并 `BlindMath-220`（`n=220`）同样经过零题干重叠断言（`0` 重叠）。

### 4.2 竞品复现与多验证器覆盖范围
- **`RISC`（EMNLP 2026, *Agreement Is Not Truth*）**：在 $K \in \{2,4,6,8\}$ 忠实实现 `RISC_Add_K{k}`（未加权多数+`0.5*(maj_ratio + mean_v)`）与 `RISC_TPCS_K{k}`，构建上凹包络。
- **`VecCISC`（ACL 2026 Findings）**：忠实实现规范答案聚簇代表抽样（`First` 簇首轨 vs `Short` 最短 Token 轨 × `Add` / `TPCS`），同口径统计生成 Token 与有效 PRM 调用次数（`n_unique_valid_answers` vs `CertPACT` 前缀累积缓存实际调用次数）。
- **`ModelSwitch` / `ESC` / `ASC` / `CISC` / `LLM-Jury` / `Target-Local`**：已在 Stage 0 与 Phase 3 同口径覆盖。
- **验证器无关性压测集合**：主适配 `p_adapt`（9 集+`BlindMath-220`）、零样本 `Qwen2.5-Math-PRM-7B` (`p_zs`, 8 集)、`ReasonFlux-PRM-7B` (`RF_7B_mean`, 5 集)、`ReasonFlux-PRM-1.5B` (`RF_1.5B_last`, 5 集)、跨骨干 `Llama-3.1-8B-PRM` 零样本与适配版（`Llama_frozen200`）。

### 4.3 在线闭环与全套复现命令
- **真实在线系统闭环（P1-2）**：Colab NVIDIA L4（23 GiB）独立托管 BF16 `Qwen2.5-Math-PRM-7B` + `lora_full310_ep1` HTTPS 推理服务（[`colab_l4_prm_service.py`](../scripts/colab_l4_prm_service.py)），本地路由器 [`run_pact_p1_online_router.py`](../scripts/run_pact_p1_online_router.py) 真实串联并发推理 API（`DeepSeek` + `Qwen3.8`）执行 `2→4→8` 耦合判断与 `ub < τ` 实时代数剪枝。
- **全套一键复现指令（均于 `D:\project\RiCL-woDAG-v2` 根目录，使用 `.venv\Scripts\python.exe -W ignore` 执行）**：
  1. Stage 0 红队：`python scripts/run_pact_stage0_redteam.py --n-perms 100 --n-boot 2000 --seed 42`
  2. Stage 1 探针：`python scripts/run_pact_stage1_probes.py --n-perms 100 --n-boot 2000 --seed 42`
  3. P0 前沿与锁：`python scripts/run_pact_p0_frontier.py --n-perms 100 --n-boot 2000 --seed 42`
  4. P1 盲测评测：`python scripts/eval_pact_p1_blind120.py --n-perms 100 --n-boot 2000 --seed 42`
  5. Tier A 单元测试：`python scripts/run_pact_tierA_stress_suite.py --self-test`
  6. Tier A 全量压测：`python scripts/run_pact_tierA_stress_suite.py --n-perms 100 --n-boot 2000 --seed 42`
