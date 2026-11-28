# RiCL · ACL 2027 论文核心 Story 与创新点蓝图

**文档定位：** 论文写作与投稿定位真源（供 Abstract / Introduction / Method / Experiments 对齐）  
**版本：** v0.3（2026-11-28 · 收敛至“因果启发的推理状态干预”与 Hybrid Colab+API 路线）  
**配套规格真源：** [METHOD_ALIGNMENT_v0.3.md](METHOD_ALIGNMENT_v0.3.md)

> **声明边界：** 本文档中的创新点与论证表述为**待 Phase I–IV 实测验证的投稿蓝图**。所有最终论文主张须严格服从 Claim–Evidence 对照表与 Go/No-Go 门槛，不预先宣称机制收益已经成立。

---

## 1. 论文标题与一句话核心 Pitch

### 核心标题
- **主选**：**Causality-Inspired Reasoning Strategies for Trustworthy Mathematical Agents**
- **副选（更聚焦状态干预）**：**Causality-Inspired Reasoning State Intervention for Trustworthy Mathematical Agents**

### 一句话 Elevator Pitch
> 面对复杂数学推理中“错误沿依赖链扩散、多路采样仍会因共享未验证假设产生伪共识（Consistent-But-Wrong, CBW）、现有被动风险控制（如 RISC）只能拒答不能纠错”三大核心难题，我们提出 **RiCL**：以依赖感知推理状态（**M1**）界定干预范围与首错后独立有效信息，用依赖引导的反事实证伪（**M2**）通过“硬反例触发撤回重解、软存疑触发校准拒答”打破伪共识，并在有限预算下以干预驱动控制器（**M3**）调度局部撤回与跨路引理迁移；通过同检查点离线受控干预实验（**CCL-Consensus / CCL-Failure**），我们严格量化各机制的净因果效应，在准确率、算力效率与 Risk–Coverage 可靠性前沿上全面超越测试时强基线。

---

## 2. 论文核心 Story 弧线（Introduction 四段式叙事）

### 第一幕：现象与统一科学问题
- **问题收束**：如何识别真正影响求解结果的推理错误，并通过选择性撤回与信息保留，在有限计算预算下实现更可靠的数学推理？
- **三个前导实证发现（Motivation · A6，均视为待正式数据最终定稿的实证支撑）**：
  1. **Finding 1 · Failure Is Structurally Heterogeneous（MS1 升级版）**：在 `40–50` 个高难含错轨迹的依赖标注中（含 `20–30` 个真实人类数学专家双盲校验与 Cohen's κ），失败轨迹同时包含沿依赖边传播的污染闭包（前期 20 题观察 `61/103 = 59.2%`）与不依赖失效节点的独立有效命题（`33/131 = 25.2%`）。
  2. **Finding 2 · Agreement Does Not Imply Independent Evidence（On-Policy 伪共识诊断）**：在 `150` 题 On-Policy 诊断中（前期 200 题 `Qwen3-14B` 已观察到 `13/131 = 9.9%` 的双路同答假阳性），不同推理路线可能共享同一未验证错误假设，导致多数投票产生高置信静默错答（CBW），而单靠普通 LLM 过程打分亦会给含明确错误的前缀打高分（MS2-A：`5/32 = 15.6%`）。
  3. **Finding 3 · Intervention Utility Is State-dependent（A5 先导发现）**：不同错误位置、污染比例与可复用引理比例下，原地局部剪枝修复与跨路引理打捞切换具有差异化干预收益。

### 第二幕：精准定位最近邻文献（含顶会正式收录 SOTA）

| 最近邻工作 | 发表状态与真实机制边界 | 与 RiCL v0.3 的精准差异 |
| :--- | :--- | :--- |
| **RISC** (ACL Anthology) | **Risk-Controlled Self-Consistency**：结合投票率 + 外部 Verifier + Learn-then-Test 校准识别 CBW 并被动拒答 | **M2 可信共识头号近邻**。RISC 仅被动拒答（牺牲 Coverage 降 Risk）；RiCL 通过共享假设识别 + 反事实证伪将 CBW **主动纠正为正确答案**，整体上抬 Risk–Coverage 帕累托前沿 |
| **RSE** (arXiv:2601.21684 · `WangXinglin/RSE`) | 轮次化搜索自提炼正负经验存入平面 Experience Bank 供下轮复用（未中 ICML 2026 [5/4/4/3]） | **经验复用最近邻**。同时评测**官方原版 RSE** 与**统一 Harness `RSE + Same Verifier`**，检验依赖撤回 + 作用域门控 + 隔离准入相对平面经验库的净增量 |
| **StepCo** (ACL 2025) | 逐步过程监督核查定位首错、保留前缀重生成后缀 | 顶会收录前缀修复 SOTA；未回收首错后非连续独立有效节点，也不做跨路线共享池打捞 |
| **Thought Rollback** (ICML 2024) | 发现错误后双向自适应回退至有效状态并基于错误分析重构路径 | 顶会收录回退自纠错 SOTA；缺乏依赖传播闭包撤回与反事实共识证伪 |
| **REBASE** (ICLR 2025) | 过程奖励模型（PRM）平衡动态树搜索算力分配 | 顶会收录测试时树搜索 SOTA；依托 Colab 挂载 `Qwen2.5-Math-PRM-7B` 公平对比同总预算下的准确率与可靠性 |
| **Tether** (2026) / **PARC** (ICML 2025) / **ATMS** | 依赖记录撤回 / 前提映射错误定位 / 经典真值维护 | 明确致敬先例，不宣称首创“依赖撤回”；贡献聚焦于**不完美核查下的首错后隔离准入、反事实共识证伪及受控干预因果归因** |

### 第三幕：RiCL v0.3 的三项核心机制（M1 + M2 + M3）
1. **M1 · Dependency-aware Reasoning State（在哪里干预）**：粗粒度引理 DAG + 4 档严格 L1/L2 证据分层（受限 Python/SymPy 符号恒等与反例沙箱，弱数值测试绝不冒充严格验证）+ **首错后无污染独立节点的隔离上下文 L2 准入**，精准计算撤回闭包与可复用集合。
2. **M2 · Dependency-guided Counterfactual Falsification（为什么/何时干预共识）**：检测多路线共识背后的共享脆弱假设，按依赖影响度优先执行反例证伪/隔离核查，采用**双轨响应铁律**——Hard Refutation（L1 确定性反例）触发撤回重解，Soft Doubt（L2 存疑）仅降低置信度进入选择性拒答门控，严格保护正确共识不被误改。
3. **M3 · Intervention-guided Reasoning Control（如何干预）**：在线单臂在统一预算下调度 `{Continue, Pruned-Repair (全局上限 <= 1), Salvage-Switch}`，输出带校准风险分的 `accepted/abstained` 决策；若 A5 证实跨题组稳定异质性，可条件启用轻量效用 APRS（A7）。

### 第四幕：受控因果归因（A5）+ 高难非饱和主实验（A1 + A4）
- **受控因果归因（CCL-Consensus + CCL-Failure）**：离线从同一冻结检查点多臂回放（`C0–C3`、`T0–T5` + `Oracle`），以 `K=3` 重复配对 Bootstrap 严格估计 `ATE_prune`、`ATE_salvage`、`ATE_structure` 与共识干预净收益。
- **主实验战场**：`310` 题高难非饱和集（`BeyondAIME 100` + `Omni-MATH diff>=6.0 150` + `AIME 24/25 60`）× `3` 跨家族模型（Colab 开源双家族 `Qwen3` + `DeepSeek-R1-Distill-Llama-8B` 深剖，叠加外部强模型 API 泛化）× 全套顶会 SOTA 与 6 项核心消融（含 P0 头号消融 `w/o Dependency Graph`）。

---

## 3. 论文的 3 项核心贡献（Contributions · 提案态）

1. **依赖感知推理状态与非连续恢复（M1）**：提出带失效传播闭包、作用域与 4 档严格 L1/L2 证据分层的推理状态表示，通过受限符号/反例沙箱与首错后独立节点隔离核查，解决自由长链数学推理中“依赖污染与非连续有效信息共存”的结构化恢复难题。
2. **依赖引导的反事实共识证伪与主动风险控制（M2 + M3）**：揭示并形式化多路共识下的共享假设风险，提出“硬反例触发撤回重解、软存疑进入风险控拒”的双轨干预控制框架，突破传统被动拒答（RISC）仅靠牺牲覆盖率换取安全的局限。
3. **同检查点受控因果归因协议与跨家族可信评测（CCL-Consensus / CCL-Failure）**：构建零在线双臂开销的离线冻结检查点多臂干预评测范式，在 `310` 题高难非饱和基准与 3 个跨家族模型上，在全成本准确率、Risk–Coverage 可靠性与 API 效率三维度正面验证对顶会 SOTA 与原版 RSE 的净优势。

---

## 4. 核心图表规划（Paper Blueprint）

| 图/表 | 内容 | 核心论点 |
| :--- | :--- | :--- |
| **Figure 1（首页概念图）** | 对比 `RISC`（被动拒答 CBW） / `RSE`（平面经验复用） / `StepCo`（仅首错前前缀） vs. `RiCL`（M1 依赖闭包+首错后保留 + M2 双轨反事实证伪 + M3 干预控制） | 一图说清 M1/M2/M3 与所有最近邻的本质区别 |
| **Figure 2（Motivation 实证图 · A6）** | (a) MS1 含错轨迹依赖传播与独立可复用结构（含人类双盲校验 κ）；(b) On-Policy 伪共识（CBW）与共享错误假设诊断 | 实证确立“结构异质性 + 共识不等于独立证据”问题空间 |
| **Figure 3（主实验双主图 · Phase IV）** | 左：**`Accuracy vs. Total Tokens`** 全成本帕累托曲线；右：**`Risk–Coverage Curve`**（同预算对比 `Budget-SC / StepCo / Official-RSE / RSE+Verifier / RISC / Thought Rollback / REBASE / RiCL`） | 证明在准确率、算力效率与可靠性前沿同步领先 |
| **Table 1（跨家族主结果总表）** | `310` 题硬题集 × 3 跨家族模型：End-to-End Acc、Matched-Coverage Selective Acc / Silent Error Rate、Total Tokens、API Calls（`track2-frozen200` 作广覆盖补充表） | 证明跨开源小模型与前沿强模型均稳健泛化 |
| **Table 2（同检查点受控因果归因 · A5）** | `CCL-Consensus (C0–C3)` 与 `CCL-Failure (T0–T5 + Oracle)` 的配对 ATE（95% Bootstrap CI），分列固定续推预算与全成本双口径 | 严格因果拆解：依赖撤回 vs 随机剪枝、引理打捞 vs 裸切路、依赖筛选 vs 平面复用 |
| **Table 3（核心消融表 · A4）** | `RiCL-Full` vs `w/o Dependency Graph` / `w/o Counterfactual Falsification` / `w/o Salvage` / `w/o Pruned-Repair` / `w/o APRS` / `w/o Consensus Gate` | 正面回应“收益是否只来自双路共识”的头号审稿质疑 |

---

## 5. Claim–Evidence 严格对照表与诚实边界

| 论文核心主张（Claim） | 必须具备的实证证据（Evidence） | 明确边界（绝不超纲宣称） |
| :--- | :--- | :--- |
| **C1：失败轨迹兼具依赖污染与独立可复用结构** | **A6-MS1**：`40–50` 题依赖标注（含 `20–30` 题真实人类双盲校验 + Cohen's κ） | 仅证结构存在，不直接等价于在线必然省算力 |
| **C2：答案共识不等于独立证据，反事实证伪可安全纠错 CBW** | **A6-Finding 2**（150 题 On-Policy 诊断）+ **A5 `CCL-Consensus (C3 vs C0/C1/C2)`** | 必须同时报告正确共识误拒率，不能只展示错共识案例 |
| **C3：依赖剪枝与选择性引理打捞具有净因果效应** | **A5 `CCL-Failure`**：`ATE_prune`、`ATE_salvage`、`ATE_structure` 配对 Bootstrap CI（双口径） | 逻辑依赖图 ≠ SCM；不宣称识别 LLM 内部神经因果结构 |
| **C4：整体收益来自依赖图与定向证伪，而非仅仅双路采样共识** | **Table 3 消融**：同预算/同验证器/同共识门控下 `RiCL-Full` 胜 `w/o Dependency Graph` 与 `w/o CF` | 若某消融无净增益，诚实收敛对应主张 |
| **C5：高难非饱和题上兼顾更高准确率、更低静默错答率与更少调用** | **Table 1 & Figure 3**（310 题 × 3 模型对比顶会 SOTA 与官方 RSE） | 须在匹配 Coverage 下比较可靠性；无专门实验前不宣称 `Reasoning Faithfulness` |
