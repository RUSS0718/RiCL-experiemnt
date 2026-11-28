# RiCL Method Alignment v0.3（因果启发推理状态干预 · 单一真源规格）

**状态：** 已收敛并锁定（`v0.3` · 2026-11-28 · 单仓整合版）  
**适用范围：** `RUSS0718/RiCL-experiemnt`（单一研发与实验真源仓：`src/ricl_experiment/runtime/` + `src/ricl_experiment/` + `scripts/` + `docs/`）；`Challenge-Cup-2026` 仅作历史 v0.1/v0.2 归档  
**配套论文蓝图：** [PAPER_STORY_ACL2027.md](PAPER_STORY_ACL2027.md)  
**历史演进关系：** 本规格取代旧版 `v0.2` 作为 Stage 3 及论文正式实验的现行执行标准；`results/track2-frozen200/`（`fe5f219` / `43bbc28` / `eec3589`）保留为已完成的 Track 2 广覆盖基线与归因锚点，只读不改。

---

## 1. 核心科学问题与因果边界

### 1.1 收敛后的唯一核心科学问题

> **因果启发的推理状态干预（Causality-Inspired Reasoning State Intervention）**：  
> 当错误混入长链数学推理、甚至多条推理路线因共享未验证假设而形成“伪共识（Consistent-But-Wrong, CBW）”时，智能体如何识别**真正影响求解结果的推理错误**，并通过**依赖感知的选择性撤回、独立信息保留与定向反事实证伪**，在有限计算预算下兼顾更高的准确率与更低的静默错答风险？

### 1.2 严格的因果与方法边界（防审稿过度宣称铁律）

1. **逻辑依赖图 ≠ 结构因果模型（SCM）**：依赖图是确定干预对象与撤回传播范围的结构先验；论文研究对象是对**可见推理状态实施干预的因果效应（Interventional Effects on Visible Reasoning States）**，不宣称识别 LLM 内部神经计算的因果结构。
2. **数学证伪 ≠ 因果效应识别**：
   - *Mathematical Falsification*：寻找满足原题约束但违反待检命题的具体反例，验证命题真伪；
   - *Reasoning Intervention*：撤回或替换目标命题及其依赖闭包后观察后续求解变化，必须通过**受控配对干预实验（A5）**建立因果证据。
3. **无专门实验不宣称 `Reasoning Faithfulness`**：本版仅主张 End-to-End Accuracy、过程有效性与匹配覆盖率下的干预可靠性（`Risk–Coverage / Silent Error Rate`）。

---

## 2. 三项核心机制规格（M1 · M2 · M3）

三项机制分别回答 **在哪里干预（M1）**、**为什么/何时干预共识（M2）**、**如何干预与分配预算（M3）**。

### 2.1 M1：Dependency-aware Reasoning State（依赖感知推理状态 · A2 升级）

1. **状态表示**：按需构建粗粒度引理依赖图（节点命题、前提支持边、失效传播闭包、全局/局部作用域、来源映射与 4 档分层证据状态）。
2. **严格 L1 / L2 证据分层（严禁为提覆盖率而降低证据标准）**：

| 核查结果码 | 精确语义 | 处理与准入规则 |
| :--- | :--- | :--- |
| **`PROVED_SYMBOLIC`**（L1 硬通过） | 受限 Python/SymPy AST 沙箱中符号恒等/方程回代严格成立且前提满足 | 按作用域直接准入（`L1-Verified`） |
| **`FALSIFIED_COUNTEREXAMPLE`**（L1 硬证伪） | 找到满足原题约束但违背待检命题的具体反例 | 立刻撤回目标节点并沿依赖闭包传播失效 |
| **`WEAK_EMPIRICAL_PASS`**（L1 弱支持） | 有限数值/边界采样未发现反例 | **弱支持，绝不自动晋升为严格验证**（仅作排序参考） |
| **`UNCHECKABLE` → 隔离 L2** | L1 不可核查，转入独立上下文 L2 Critic | 仅在独立支撑、数学有效性及作用域满足时准入（`L2-Reviewed`） |
| **`UNKNOWN`** | L2 无法确定或超时/截断 | 不自动准入 |

   - **L1 沙箱升级约束**：白名单模块仅限 `sympy / math / fractions / itertools`，脚本 ≤ 15 行、单次超时 ≤ 2s、无 IO/网络；优先支持不等式反例搜索、方程根回代、模算术/整除检验、小规模组合枚举与符号化简恒等检验。
3. **首错后非连续独立节点的隔离准入（根治 `prune_graph()` 97% 拦截瓶颈）**：
   - 针对 `node.step > first_error` 且未落入失效依赖闭包的候选节点，新增**隔离上下文单节点 L2 审查路径**；
   - Critic 输入严格限定为：`{原始题目, 待核查引理, 已验证有效的前提集合, 必要来源证据与作用域}`，**严禁喂入完整失败轨迹**以防错误上下文污染核查。

### 2.2 M2：Dependency-guided Counterfactual Falsification（依赖引导的反事实共识证伪 · A3）

面向“多条路线答案一致但共享同一未验证错误假设（CBW）”场景，超越仅能被动拒答的 **RISC (ACL)**：

1. **执行流程**：
   1. 生成多条独立候选路线（如 `initial` + `scout_route`），检测答案共识；
   2. 在共识路线上做轻量化依赖与关键假设重叠检测，识别**共享未验证假设 / 高影响低证据节点**；
   3. 按依赖影响度优先选择关键节点，执行 **L1 反例搜索 / 符号检验** 或 **隔离上下文 Critic 核查**；
   4. **双轨响应铁律（防止贝叶斯基率下的正确共识误拒）**：
      - **轨道 A · Hard Refutation（触发纠错）**：仅当出现 **`FALSIFIED_COUNTEREXAMPLE`** 或严格符号矛盾（误报率 ≈ 0%）时，撤回目标节点及其依赖闭包，保留未污染独立引理并触发重新求解；
      - **轨道 B · Soft Doubt（风险控拒，不盲目覆写）**：若仅由 L2 提出质疑或共享高风险未验证假设但无确定性反例，**绝不直接覆写共识答案**，而是降低置信度分值进入 **Risk–Coverage 选择性拒答门控**（低于校准阈值时输出 `Abstain`）。
2. **禁止项**：严禁将 M2 退化为 `Consensus Gate + 普通全轨迹 Critic`；必须在**正确共识与错误共识混合集**上同时报告纠错率与正确共识误拒率。

### 2.3 M3：Intervention-guided Reasoning Control（干预驱动自适应控制 · 调度修复）

1. **在线单臂执行（延续 ADR 0016）**：在线仅执行单臂 `{Continue, Pruned-Repair, Salvage-Switch}`，不恢复昂贵的在线双臂 CCL；全成本统一记账（含求解、抽图、L1/L2 核查、反例检验与上下文重注入，严格避免重复计入 reasoning tokens）。
2. **全局修复配额修复（根治 `request_limit=8` 饿死 `salvage_switch`）**：
   - 将现有 `track1_scheduler.py` 中按单路计数的 `repair_attempts == 0` 修正为**全局 `pruned_repair` 上限（默认 ≤ 1 次）**，优先修复已验证进展最高的一条路线；若无实质进展则尽早触发 **`Salvage-Switch`**，空正文/无效草稿不触发昂贵核查，减少重复 `extract/review` 调用。
3. **输出可信状态契约**：每次运行除 `final_answer` 外，同时输出校准置信度/风险分值及决策状态（`accepted / abstained`），供 Risk–Coverage 统一评测。
4. **A7（干预效应驱动 APRS · 条件启动 P1）**：基于 A5 离线配对数据与在线可得的干预前特征（`Error Position / Contamination Ratio / Dependency Depth / Salvageable Ratio / Consensus Risk / Remaining Budget`），若存在可重复、跨题组可预测的效应异质性，再拟合轻量分层效用 / 简单决策树模型：

$$a^*(s,b) = \arg\max_a \left[\hat{P}(Y(a)=1 \mid s,b) - \lambda \hat{C}(a \mid s,b)\right]$$

   （按 `question_group_id` 严格隔离训练/校准/评估，离线成本单列；若无稳定异质性则保留规则式 APRS，不强行启用。）

---

## 3. 模块决策总表（T0 + A1–A7）

| 模块 | 决策 | 优先级 | 核心职责 |
| :--- | :---: | :---: | :--- |
| **T0 · Colab vLLM 标准化桥接** | **新增基础设施** | **P0** | 打通 Colab `L4/A100/H100` 本地 vLLM Server + 断点 `drivePush` + 自动 `colab_delete` 零残留 |
| **A2 · 核心依赖与验证升级** | **必选** | **P0** | 受限 L1 沙箱（4 档语义）+ 首错后隔离 L2 准入 + 全局 `pruned_repair<=1` 调度修复 |
| **A3 · 反事实伪共识证伪** | **必选（双轨设计）** | **P0** | 共享假设识别 + Hard Refutation 撤回重解 / Soft Doubt 风险控拒 |
| **A5 · 同检查点受控因果归因** | **升级为核心必选** | **P0** | 离线冻结检查点多臂回放：`CCL-Consensus (C0–C3)` + `CCL-Failure (T0–T5 + Oracle)` |
| **A1 · 高难非饱和数据集** | **保留（310 题）** | **P1** | `BeyondAIME (100)` + `Omni-MATH diff>=6.0 (150)` + `AIME 2024/2025 (60)`（严格去重隔离） |
| **A4 · 顶会强基线与 6 项消融** | **必选（含 PRM 升级）** | **P1** | `Budget-SC`、`Official-RSE`、`RSE+SameVerifier`、`StepCo`、`RISC`、`Thought Rollback`、PRM-backed `REBASE` + 6 项消融 |
| **A6 · Motivation Study 重组** | **保留并合规升级** | **P1** | Finding 1（MS1 扩至 40–50 题 + **20–30 题真实人工双盲校验**）、Finding 2（150 题 On-Policy 伪共识诊断）、Finding 3（A5 异质性检验）；旧 MS2-B/MS3-A/MS3-B 归档 |
| **A7 · 干预效应驱动 APRS** | **条件启动** | **P1（条件）** | 仅当 A5 证实跨题组稳定异质性时启用轻量效用/决策树调度 |

---

## 4. 混合算力分工与模型底座（Colab GPU + 强模型 API）

充分利用已验证可用的 **Google Colab GPU（`L4 / A100 / H100`）** 跑本地 OpenAI-compatible vLLM Server（`--base-url http://127.0.0.1:8000/v1`，零改动直连内核，连续批处理 `max_workers=16–32`、`\$0` 边际 Token 费、0 限流超时），同时保留外部强模型 API 守住前沿模型泛化防线：

| 角色 | 模型底座（跨 3 个实质差异家族） | 部署方式 | 承担任务 |
| :--- | :--- | :--- | :--- |
| **开源主力 1（Qwen 家族）** | `Qwen/Qwen3-8B` / `Qwen/Qwen3-14B` | **Colab GPU + vLLM**（或备用 **SiliconFlow API** · 用户环境变量 `API_KEY`） | Phase I/II Pilot、**满规格 A5（`K=3` 全组 + Oracle）**、310 题全基线 + **全套 6 项消融**、A6 Finding 2 |
| **开源主力 2（Llama / R1 家族）** | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` / `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B` | **Colab GPU + vLLM**（或备用 **SiliconFlow API** · 用户环境变量 `API_KEY`） | 310 题全基线 + 核心 3 项消融（`w/o DAG` / `w/o CF` / `w/o Salvage`）+ A5 跨模型复验 |
| **强模型泛化（MoE / 前沿 API）** | `deepseek-v4.1flash` / `minimax-m3.1-flash` / `mimo-v2.6-pro`（择一为主并视预算补做对照） | **外部 API（`https://eo.aigcpro.org`，用户环境变量 `API_KEY_GUO`）** | 310 题主表核心 6 线（`Budget-SC` / `StepCo` / `Official-RSE` / `RSE+Verifier` / `RISC` / `RiCL-Full`）+ 关键 2 消融（`w/o DAG`、`w/o CF`） |
| **独立开源 PRM（基线与对照）** | `Qwen/Qwen2.5-Math-PRM-7B` | **Colab A100/H100** | 驱动真 **`REBASE (ICLR 2025)`**、PRM-backed **`RISC`** 及可选 `L2-Critic vs L2-PRM` 对照 |

**Colab 工程纪律**：
- 单次 `execute_code` 受 ~600s 约束，全部脚本必须支持 per-problem `resume=True` 并按批次执行 `drivePush` 持久化，任务结束务必调用 `colab_delete` + `colab_list` 确认零残留；
- 严格遵守**全成本同预算口径**：Colab 免费推理不得放宽 Token 上限，所有模型按同一 `total_tokens` 统计。

**外部 API 工程纪律**：
- **双外部网关分工**：当 Colab 付费高阶 GPU（`L4/A100/H100`）因平台配额耗尽/冷却受限时，开源小模型主干统一使用 **SiliconFlow API（`https://api.siliconflow.cn/v1`）**，凭据读取 Windows 用户环境变量 `API_KEY`；前沿强模型（`deepseek-v4.1flash`、`minimax-m3.1-flash`、`mimo-v2.6-pro`）统一使用 **`https://eo.aigcpro.org`**，凭据仅从 Windows 用户环境变量 `API_KEY_GUO` 读取（严禁入库/打印）；
- 候选前沿模型正式放量前先做 1–3 题 smoke 确认确切模型 ID 与 `thinking`/`reasoning_effort` 参数兼容；
- 外部批跑默认开启批次后自动重跑 `provider_error`（`--provider-retry-passes 2`，低并发重跑并将原始失败记录备份至 `pre_provider_retry_pass{k}/` 保持审计透明）。

---

## 5. A5 核心受控因果干预实验协议（离线同检查点多臂回放）

### 5.1 `CCL-Consensus`（伪共识干预实验）
从同一冻结共识 Checkpoint（同时包含正确共识与错误共识，不得只在错样本上评估）独立派生 4 组（匹配额外调用机会、Token 预算与核查能力）：
- **`C0`**：直接接受共识
- **`C1`**：普通独立 Critic 审核与修复
- **`C2`**：随机选择节点检验与修复
- **`C3`**：依赖引导的关键节点反事实证伪与双轨干预（M2）
- 核心对比：`C1 − C0`（额外审核收益与成本）、`C3 − C1`（结构化干预相对普通审核增益）、`C3 − C2`（依赖结构对干预对象选择的净贡献）。

### 5.2 `CCL-Failure`（失败路线干预实验）
从同一真实失败 Checkpoint 独立派生 6 组 + 离线 `Oracle` 上界诊断组：
- **`T0`**：普通前缀修复
- **`T1`**：匹配删除 Token 数的随机剪枝修复
- **`T2`**：依赖感知剪枝修复（含首错后隔离准入）
- **`T3`**：无打捞切换路线
- **`T4`**：平面经验复用后换路（固定候选池、验证器、注入预算与换路提示）
- **`T5`**：依赖感知打捞后换路
- **`Oracle`（仅离线分析）**：Oracle DAG / Oracle Lemmas 上界诊断（区分“信息存在 / 系统识别 / Solver 利用”三层瓶颈）
- 核心因果效应（$Y$ 为固定续推预算下独立终答正确性）：

$$\text{ATE}_{\text{prune}} = \mathbb{E}[Y(T2) - Y(T1)], \quad \text{ATE}_{\text{salvage}} = \mathbb{E}[Y(T5) - Y(T3)], \quad \text{ATE}_{\text{structure}} = \mathbb{E}[Y(T5) - Y(T4)]$$

- **统计协议**：先导 Pilot 过门槛后，Colab 满规格跑 **`80–100` 独立检查点 × `K=3` 次独立重复**，按 `question_group_id` 做配对 Bootstrap 95% CI 与显著性检验；同时报告**固定续推预算机制效应**与**含干预准备成本的全成本效应**。

---

## 6. 正式基线、消融与 Trustworthy 指标体系

### 6.1 基线与消融矩阵（A4）
- **核心基线**：
  - `Budget-matched Self-Consistency`（同总预算动态采样，不固定 `N=3`）
  - `Official WangXinglin/RSE`（官方原版实现）与 `RSE + Same Verifier`（统一 Harness 机制控制版）
  - `StepCo`（ACL 2025）
  - `RISC`（ACL · Risk-Controlled Self-Consistency，选择性共识最近邻）
  - `Switch without Salvage`
  - `Thought Rollback`（ICML 2024）与 PRM-backed `REBASE`（ICLR 2025）
  - *(注：自实现近似版本必须显式标注 `-style / adapted`，绝不冒充官方实现。)*
- **6 项核心消融**（重点先跑前 3 项，Colab 开源主力全量跑齐）：
  - `RiCL-Full` vs `w/o Dependency Graph`（**P0 头号消融**：保留完全相同的双路共识门控、Verifier、求解机会、候选引理与预算，仅移除依赖图及依赖筛选）
  - `w/o Counterfactual Falsification`、`w/o Salvage`、`w/o Pruned-Repair`、`w/o APRS`、`w/o Consensus Gate`

### 6.2 Trustworthy 统一指标定义
- **Primary**：`End-to-End Accuracy`、`Accuracy vs. Total Tokens`、`Risk–Coverage Curve (AURC)`、`Silent Error Rate`
- **Secondary**：`Selective Accuracy`、`False Rejection Rate`、`Error Correction Rate`、`API Calls / Latency / Cost`、`Technical Failure Rate`
- **Mechanism**：`Valid Lemma Retention`、`Post-error Independent Lemma Admission`、`Lemma Utilization`、`Contamination Removal`、`Intervention ATE`、`Action-wise Utility`
- **公式锁定**：
  - $\text{Coverage} = \frac{\text{Accepted}}{\text{Total}}$
  - $\text{Selective Risk} = \frac{\text{Wrong Accepted}}{\text{Accepted}}$
  - $\text{Selective Accuracy} = \frac{\text{Correct Accepted}}{\text{Accepted}}$
  - $\text{Silent Error Rate} = \frac{\text{Wrong Accepted}}{\text{Total}}$
- **防刷分铁律**：必须在**匹配 Coverage 与同总预算**下比较可靠性指标，拒答阈值由独立校准集标定，严禁靠大量拒答刷低风险。

---

## 7. 按依赖顺序组织的最小可执行 Tickets（T0–T9）与阶段门槛

| Phase | Ticket | 位置（`RiCL_experiment` 单仓） | 算力 | 核心交付 | Go / No-Go 门槛 |
| :---: | :---: | :--- | :---: | :--- | :--- |
| **Phase 0** | **T0** | `runtime/providers/` + `scripts/colab_vllm_*.py` | Colab `L4` | Colab vLLM 桥接脚本 + 断点 `drivePush` + 自动 `colab_delete` | 5 题 smoke 跑通 `Qwen3-8B`，产物字段与本地 100% 一致，0 残留实例 |
| **Phase I** | **T1** | `runtime/track1_verification.py` + `track1_scheduler.py` | 本地单测 | 受限 Python/SymPy L1 沙箱（4 档语义）+ 全局 `pruned_repair<=1` 修复 | 单测全绿；开发集 L1 命中率（`PROVED`/`FALSIFIED`） ≥ 20%，0 假阳性符号证伪 |
| **Phase I** | **T2** | `runtime/track1.py` + `track1_verification.py` | 本地单测 | 首错后非连续独立节点隔离上下文 L2 审查 | 首错后无污染节点准入率 ≥ 25%，抽检误准入率 < 10% |
| **Phase I** | **T3** | `runtime/track1.py` + `track1_cli.py` | 本地单测 | M2 双轨反事实证伪 + 6 项消融开关 + 置信/拒答输出契约 | 离线与小样本验证：正确共识误改错率 ≤ 5%，可识别并纠错部分 CBW |
| **Phase I** | **T4** | `evaluation/trustworthy.py` + `track1_phase_c.py` | 本地 | Trustworthy 评测器（Risk–Coverage / AURC / Silent Error）+ `RISC` & Budget-SC | 在 `track2-frozen200` 归档数据上离线复算通过 |
| **Phase II** | **T5** | `ccl_replay.py` + `data/track3-pilot80/` | Colab `A100` | **极速 Pilot（~30min）**：40 共识点 `C0–C3` + 30 失败点 `T1/T2/T3/T5` + 30 硬题 `RiCL` vs `w/o DAG` vs `SC` | **核心门禁**：`C3` 降错且误拒 < 5%；`ATE_prune>0` 或 `ATE_salvage>0`；`RiCL-Full` 胜 `w/o DAG`；未过门禁禁止放量 |
| **Phase II** | **T6** | `ccl_replay.py` + `scripts/run_a5_ccl.py` | Colab `A100/H100` | **满规格 A5**（`80–100` 点 × `K=3`：`C0–C3` + `T0–T5` + `Oracle`）+ **A6 Finding 2**（150 题 On-Policy 伪共识诊断） | 产出正式 Table 2（双口径 Bootstrap CI）；依异质性决定是否触发可选 A7 |
| **Phase III** | **T7** | `src/ricl_experiment/datasets/` | 本地 | 冻结 `310` 题硬题集 `track3-hard310`（`BeyondAIME 100 + Omni-MATH>=6 150 + AIME 24/25 60`） | SHA-256 冻结、0.97 跨库去重、与所有历史集 `0` 重叠 |
| **Phase III** | **T8** | `src/ricl_experiment/` | Colab `A100` | 接入官方 `WangXinglin/RSE`、`StepCo`、`RISC`、`Thought Rollback`、PRM-backed `REBASE` | 5 题 smoke 全基线统一 Token 账本 0 告警通过 |
| **Phase IV** | **T9** | `scripts/` + 团队 | Colab `H100` + API | **正式冻结实验**（2 开源跨家族全量 + 1 强模型 API 泛化）+ **A6 MS1 真实人工双盲复核（20–30 题）** | 产出全部主表、主图、消融表与人类 Cohen's κ（冻结后严禁调参） |
