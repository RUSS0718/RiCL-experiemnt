# RiCL · ACL 2027 论文核心 Story 与创新点蓝图

**文档定位：** 论文写作与投稿定位真源（供 Abstract / Introduction / Method / Experiments 对齐）  
**版本：** v0.4-Causal-Ladder（2026-12-03 · 升级至 **Problem-SCM 双通道可执行 $do$-干预与因果不变性校准**）  
**配套规格真源：** [METHOD_ALIGNMENT_v0.3.md](METHOD_ALIGNMENT_v0.3.md)

> **声明边界：** 本文档记录论文核心 Story 架构升级与投稿蓝图。文中已引用数值明确区分**先导/Smoke 实测观察（`#43–#47`、`Combined-22 Clean`、`Hard-8`）**与**待正式阶段验证/全量基准（`Dev-50` / `track3-hard310`）**；所有最终论文主张严格服从 Claim–Evidence 对照表与 Go/No-Go 门槛。

---

## 1. 论文标题与一句话核心 Pitch

### 核心标题
- **主选**：**Causality-Inspired Reasoning Strategies for Trustworthy Mathematical Agents**
- **副选（更聚焦可执行因果干预）**：**Dual-Channel Executable Causal Interventions for Trustworthy Mathematical Reasoning**

### 一句话 Elevator Pitch
> 面对复杂数学推理中“强思维模型在自由长链内黑盒截断死锁、多路投票因共享混杂假设 $U$ 产生高置信伪共识（Consistent-But-Wrong, CBW）、被动风险控制（如 RISC）只能拒答不能纠错，以及把草稿外挂成串行步骤 DAG 易导致剪枝放大误差与思考打断”四重挑战，我们基于 **Pearl 因果阶梯（Causal Ladder）** 提出 **RiCL**：放弃对脆弱自然语言轨迹强行串行拆解，转而直接对数学问题本身的**结构因果模型（Problem-SCM）**施加可执行代码干预——以 **前向尺度干预 $do(N \leftarrow n)$** 生成不可篡改的干预证据表一次性赋能 `32k` 连贯推导（攻克死锁难题），以 **逆向反事实干预 $do(\neg A)$** 通过确定性反例证伪主动打破 CBW 伪共识，并由 **M3 因果不变性校准** 依据“前向尺度一致性 + 逆向反事实抗证伪性”输出连续风险分，在准确率、Token 效率与 Risk–Coverage 可靠性前沿上全面超越测试时强基线。

---

## 2. 论文核心 Story 弧线（Introduction 四段式叙事）

### 第一幕：现象与统一科学问题
- **问题收束**：如何在不打断强推理模型内部长思维链的前提下，通过**可执行的因果干预与反事实证伪**打破“推理死锁”与“虚假共识（CBW）”，在有限算力预算下实现更高准确率与更低静默错答率？
- **四项前导与开发实证发现（Motivation · A6 + `#43–#47`）**：
  1. **Finding 1 · Failure Is Structurally Heterogeneous（MS1）**：高难含错轨迹同时包含沿依赖边传播的污染闭包（前期 20 题观察 `61/103 = 59.2%`）与不依赖失效节点的独立有效命题（`33/131 = 25.2%`），完整扩展至 `40–50` 题含人类双盲校验（Cohen's $\kappa$）。
  2. **Finding 2 · Agreement Does Not Imply Independent Evidence（On-Policy 伪共识诊断）**：不同推理路线常受同一隐含混杂假设 $U$ 支配而收敛到相同错答（CBW，`Qwen3-14B` `200` 题观察到 `13/131 = 9.9%`），单靠统计投票或普通 LLM 过程打分无法甄别。
  3. **Finding 3 · Strong Thinking Models Deadlock Under Scale Without Grounded Perturbation（`#47` 实测）**：在竞赛难题上，`Budget-SC` / `TIR-SC` 及单次无干预 `32k` 推导的全部（`13/13`）典型失败均源于大参数推理空间内的输出截断或盲点收敛。
  4. **Finding 4 · Serial Text-to-DAG Decomposition Is Brittle（文献与 `Hard-8` 对决实证）**：与近期 *DAG-Math*、*CAMA*、*PARC* 的发现一致，把自然语言草稿强行转成串行 JSON 步骤 DAG 存在建图不完整、剪枝放大错误与打断长思维链（*Prompt-Graph Misalignment*）三大缺陷；在我们的 `Hard-8` 直球对决中，侵入式串行 DAG 切分（`16k` 节点上限）导致 `aime2025__13` / `beyondaime__035` 截断交白卷（`8/16 vs 10/16`），而真正让 `v0.4` 在 `mimo` `omnimath__test_00111` 和 `beyondaime__010` 上反杀 `wo_DAG` 的根因，正是 **$L_1$ 小尺度沙盒干预 + 证据注入**。

---

### 第二幕：精准定位最近邻文献（含顶会正式收录 SOTA）

| 最近邻工作 | 发表状态与真实机制边界 | 与 RiCL 的精准差异 |
| :--- | :--- | :--- |
| **RISC** (ACL Anthology) | **Risk-Controlled Self-Consistency**：投票率 + Verifier + Learn-then-Test 校准识别 CBW 并被动拒答 | **可信共识头号近邻**。RISC 仅被动拒答；RiCL 通过逆向反事实干预 $do(\neg A)$ **主动纠错 CBW**，整体上抬 Risk–Coverage 帕累托前沿 |
| **RSE** (arXiv:2601.21684) | 轮次化搜索提炼正负经验存入平面 Experience Bank 供下轮复用 | **经验复用最近邻**。同时评测官方 RSE 与统一 `RSE + Same Verifier`，检验可执行因果干预相比平面经验积累的净增量 |
| **StepCo** (ACL 2025) / **Thought Rollback** (ICML 2024) | 过程监督首错缀补 / 自适应回退重生成 | 仍停留在**自然语言轨迹表面回溯**，缺乏 Problem-SCM 前向尺度干预 $do(N)$ 与反事实假设证伪 $do(\neg A)$ |
| **REBASE** (ICLR 2025) | 过程奖励模型（PRM）平衡动态树搜索算力 | 依托 `Qwen2.5-Math-PRM-7B` 公平对比同预算性能，证明**因果干预 + 沙盒**比纯粹树搜索 PRM 打分更具可信增益与效率 |
| **DAG-Math / CAMA / PARC (ICML 2025)** | 将推理文本显式解析为 DAG / 因果子图以定位或剪枝 | 我们明确分析其**串行图切分脆性（Prompt-Graph Misalignment）**：不把强 Thinking 模型切成串行文本 DAG 节点，而是将干预直接施于**可执行 Problem-SCM**，实现“只供弹、不打断” |

---

### 第三幕：RiCL 核心机制——Pearl 因果阶梯三层映射（Problem-SCM）

我们将整个系统严格映射到 Judea Pearl 因果阶梯（Causal Ladder）的三层，辅以因果不变性校准：

1. **Rung 1（关联层 · 反面对照基线）**：
   - `Budget-SC` / `TIR-SC` 仅在观测分布上统计答案一致性 $P(Y \mid X)$；
   - 面对共享错误假设（混杂因子 $U$）会集体落入高置信“虚假共识（CBW）”，面对大参数离散/组合难题则会集体撞 `32k` 截断墙。

2. **Rung 2（前向尺度干预 · Scale Intervention $do(N \leftarrow n)$ — 专治“解不出 / 截断死锁”）**：
   - 放弃“把推理步骤切碎成 $L_2$ 串行节点去卡死 Solver”；
   - 识别原题的结构控制变量 $N$（如 $K_{9097}$、$7263$ 项求和、$10^{10}$ 位数界、$4000\times 4036$ 网格），由强 Critic 生成确定性 Python/SymPy 脚本施加 **小尺度干预 $do(N=1,2,\dots,k)$**（及局部方程/渐近族探针），在隔离沙盒内观测真实因果响应 $Y_{do(N=n)}$；
   - 形成不可篡改的 **干预证据表（Interventional Evidence Table）**，一次性注入 Solver 的完整 `32k` 连贯推导（**不打断思维、$L_1$ 失败则零退化无缝回退** `salvage_sandbox`）——这正是先前在 `mimo` `omnimath__test_00111` 与 `beyondaime__010` 上直接反杀无干预基线的核心机制。
   - **保留轻量分歧仲裁**：当双路直接输出分歧 $R_1 \neq R_2$ 时，轻量 M1 对比依赖定位结合对称 $L_1$ 仲裁直接跳过冗余重算（实测单题可省 `30%–56%` Token）。

3. **Rung 3（逆向反事实干预 · Counterfactual Refutation $do(\neg A)$ — 专治“虚假共识 / 逻辑幻觉”）**：
   - 经 `0-LLM` Risk-Gate（跳过已通过确定性 $R_2$ 沙盒验证的低风险共识，将 `AuxTax` 压降至 `~10%`）筛选后，对候选共识抽出 1–2 条隐式脆弱假设 $A$；
   - 由异源强 Critic 生成 AST 护栏受检的确定性反事实探针，强行施加破坏假设的干预 $do(\neg A)$；
   - 采用**双轨响应铁律**：一旦在沙盒观测到 $Y_{do(\neg A)} \neq Y_{\text{cand}}$ 的严格反例（Hard Refutation），触发确定性证伪与非锁死重解（只保留 $L_1$ 已验事实、允许推翻旧范式）；弱存疑（Soft Doubt）仅降低置信度而不盲翻正确共识（在 `Combined-22 Clean` 实测中，M2 相对 `wo_CF` 带来 **`+15.9%` Acc 与 `3.7×` AURC** 改善）。

4. **因果不变性校准（M3 · Interventional–Counterfactual Risk Calibration）**：
   - 抛弃单纯依赖采样投票比例，改用“**前向尺度干预一致性 $Y_{do(N)}$ + 逆向反事实抗证伪性 $do(\neg A)$ + 沙盒证明等级**”给出连续解析置信度与风险分数 $R(x) \in (0,1)$，驱动 Risk–Coverage 选择性预测（AURC / E-AURC）。

---

### 第四幕：受控因果归因（A5）+ 单变量消融（A4）+ 高难非饱和主实验
- **受控因果归因（CCL-Consensus / CCL-Failure）**：离线冻结检查点配对 Bootstrap 精确估计 `ATE_CF`、`ATE_scale_do` 与 `ATE_salvage`。
- **与因果阶梯完全对齐的消融矩阵**：
  - `RiCL-Full` vs `w/o Scale Intervention do(N)`（撤掉 Rung 2 前向干预）
  - `RiCL-Full` vs `w/o CF Refutation do(¬A)`（撤掉 Rung 3 逆向反事实干预）
  - `RiCL-Full` vs `w/o Causal Calibration`（撤掉 M3 因果不变性校准，退回投票置信度）
- **主实验战场**：`track3-hard310`（及 `Dev-50` 阶段门禁先验）× 跨家族模型（开源 `Qwen3` / `DeepSeek-R1-Distill` + 外部强模型 `glm-5.3-flash` / `mimo-v2.6-flash`）× 顶会 SOTA（`Budget-SC / TIR-SC / StepCo / Official-RSE / RISC / Thought Rollback / REBASE`）。

---

## 3. 论文的 3 项核心贡献（Contributions）

1. **Problem-SCM 前向尺度干预与非侵入式证据注入（Rung 2）**：揭示传统“文本转串行步骤 DAG”会引发结构漏边、剪枝断路与长思维链打断（*Prompt-Graph Misalignment*），提出直接面向问题控制变量的确定性小尺度 $do(N \leftarrow n)$ 沙盒干预，以“只供弹、不打断、零退化”方式破解大参数竞赛难题的思考截断死锁。
2. **假设聚焦的逆向反事实证伪与主动纠错（Rung 3）**：揭示多路采样在混杂假设 $U$ 下的 CBW 失效本质，构建受 AST 安全护栏约束的可执行 $do(\neg A)$ 反事实探针与硬反例/软存疑双轨干预机制，将传统仅靠弃权的被动风险控制（RISC）升级为主动可纠错框架。
3. **因果不变性风险校准与同检查点受控因果评测（M3 + CCL）**：基于前向尺度干预与逆向反事实鲁棒性构造零调参连续置信度校准器，并在双模型端到端全成本基准与同检查点离线受控回放（CCL）上验证准确率、算力效率（Token 节省）与 Risk–Coverage 可靠性前沿的全面领先。

---

## 4. 核心图表规划（Paper Blueprint）

| 图/表 | 内容 | 核心论点 |
| :--- | :--- | :--- |
| **Figure 1（首页概念图）** | Rung 1（`Budget-SC / TIR-SC` 统计关联与 CBW/截断失效）+ 对比 `StepCo / 串行文本 DAG`（易断链） vs. **RiCL Problem-SCM 双通道 $do$-干预（前向 $do(N)$ + 逆向 $do(\neg A)$ + M3 不变性校准）** | 一图说清从“文本表面回溯/串行图”到“可执行因果阶梯干预”的范式跃迁 |
| **Figure 2（Motivation & 架构诊断图）** | (a) MS1 依赖污染与独立有效命题实证；(b) CBW 伪共识与截断统计；(c) 串行文本 DAG 切分失效诊断（`Hard-8` 对比证据） | 实证确立为何需要**非侵入式前向 $do(N)$ + 逆向 $do(\neg A)$** |
| **Figure 3（主实验双主图）** | 左：**`Accuracy vs. Total Tokens`** 全成本帕累托曲线；右：**`Risk–Coverage Curve`**（同预算对比 `Budget-SC / TIR-SC / StepCo / Official-RSE / RISC / Thought Rollback / REBASE / RiCL`） | 证明在准确率、算力效率与可靠性前沿同步领先 |
| **Table 1（跨家族主结果总表）** | Hard-310 / Dev-50 × 跨家族模型：End-to-End Acc、Matched-Coverage Selective Acc / AURC / E-AURC、Mean Tokens、AuxTax | 证明跨模型家族均实现更高准度、更省 Token 与更好风险校准 |
| **Table 2（同检查点受控因果归因 · A5）** | `CCL-Consensus` 与 `CCL-Failure` 的配对 ATE（95% Bootstrap CI） | 严格因果拆解前向干预、逆向证伪与选择性保留的净因果效应 |
| **Table 3（因果阶梯单变量消融表 · A4）** | `RiCL-Full` vs `w/o Scale Intervention do(N)` / `w/o CF Refutation do(¬A)` / `w/o Causal Calibration` / `w/o Consensus Risk-Gate` | 逐层剥离验证因果阶梯 Rung 2、Rung 3 与不变性校准各自不可或缺的净增益 |

---

## 5. Claim–Evidence 严格对照表与诚实边界

| 论文核心主张（Claim） | 必须具备的实证证据（Evidence） | 明确边界（绝不超纲宣称） |
| :--- | :--- | :--- |
| **C1：失败轨迹存在非均匀结构，且单纯答案共识不等于独立证据** | **A6-MS1**（人工双盲校验 $\kappa$）+ **Finding 2**（On-Policy CBW 诊断） | 同步汇报正确共识误拒率，不隐瞒假阳性成本 |
| **C2：串行文本 DAG 拆解在强 Thinking 模型上存在切分脆性，直接对 Problem-SCM 施加非侵入式 $do(N)$ 干预更有效** | **`Hard-8` 对比消融 + 路线 3 验证实验**（`Scale do(N)` vs `Serial Text DAG` vs `wo_Scale_Intervention`） | 诚实承认“文本步骤 DAG 串行化在强模型上无净增益”的实证发现 |
| **C3：可执行反事实干预 $do(\neg A)$ 能安全纠错 CBW 并大幅改善选择性预测** | **Smoke-M2 (`#46`) + `wo_CF` 消融**（`Combined-22 Clean` 已观察 `86.4% vs 70.5%`，AURC `0.0162 vs 0.0603`）+ **A5 `CCL-Consensus`** | 反事实沙盒受确定性 AST 护栏约束；禁止未证实的启发式硬翻 |
| **C4：整体系统在因果阶梯 Rung 2 + Rung 3 + M3 校准各自拥有独立因果贡献** | **Table 3 因果阶梯消融全胜**（待 Route 3 六题快验及 `Dev-50` / `310` 题正式跑通锁定） | 若任一单变量消融未达显著门槛，诚实收缩对应局部主张 |
| **C5：高难非饱和题上兼顾更高准确率、更低 AURC 与显著 Token 节省** | **Table 1 & Figure 3**（对比 `Budget-SC`、`TIR-SC` 及顶会 SOTA；当前 `Clean-22` 已观察较 `TIR-SC` 省 `~38%–41%` Token） | 严守双轨只读隔离，`Dev-50` 达标前不刷 `track3-hard310`；无专门实验前不宣称 `Reasoning Faithfulness` |
