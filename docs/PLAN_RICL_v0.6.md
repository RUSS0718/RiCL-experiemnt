# RiCL-v0.6 Architecture & Experiment Plan (ARR Target)

> **Status**: Locked Decision Record & Execution Blueprint (supersedes the passive-abstention landing of Issue #53)  
> **Paradigm**: **Censoring-Gated Asymmetric Executable Falsification**（删失门控的非对称可执行证伪与候选裁决）  
> **Target Track**: ACL ARR / Main (Accuracy–Compute & Risk–Coverage dual Pareto frontier on non-saturated Olympiad math benchmarks)

---

## 1. 架构拍板（Locked Architecture）

RiCL-v0.6 将系统收束为 **一个零参数统计雷达（CARE 降维归位） + 单一可执行规范原语 $\mathcal{G}_{\mathrm{exec}}$**，完全保留推理模型原生自由长思考，不打断 CoT，不引入多动作分类路由，统一覆盖三大非饱和失败态（**2A / 2B / 2C**）。

```mermaid
flowchart TD
    S["Initial Native CoT Rollouts (k0 = 2..4)<br/>Extract canonical candidate set Y & truncation count m_trunc"]
    S --> G{"Pure Statistical Gate<br/>strictly on (|Y|, m_trunc)<br/>(NO problem-text regex)"}

    G -- "|Y| == 1 and m_trunc == 0<br/>(Clean Consensus)" --> OUT0["Zero-Cost Pass-Through<br/>Output y* (0 extra tokens)"]

    G -- "|Y| >= 2<br/>(Regime 2A: Disagreement)" --> P2A["M1: Decoupled Fast Spec-to-Probe<br/>(thinking=disabled / low, <=3k tok)<br/>Test all candidates Y simultaneously"]
    P2A --> D2A{"Execution & Discrimination<br/>Check on Y_pass"}
    D2A -- "1 <= |Y_pass| < |Y|<br/>(Strict Discrimination)" --> OUT2A["2A Direct Arbitration<br/>Eliminate falsified majority,<br/>select surviving candidate (0 re-solve)"]
    D2A -- "|Y_pass| == |Y| or exec_fail" --> FB2A["Safe Fallback<br/>Keep original vote (0 damage)"]
    D2A -- "|Y_pass| == 0 and exec_ok<br/>(All Candidates Falsified)" --> CHK["Blind Primitive Witness Checker<br/>(Pure JSON witness -> blind sandbox assert)"]

    G -- "|Y| == 1 and m_trunc > 0<br/>(Regime 2B: Censored Consensus)" --> P2B["M1: Decoupled Fast Counterexample Probe<br/>Search concrete witness JSON w refuting y*"]
    P2B --> CHK

    CHK -- "Sandbox asserts ALL PASS<br/>(exit_code == 0)" --> RES["Grounded 32k Single Re-Solve<br/>Inject verified witness w"]
    CHK -- "Any assert fails / no witness / exec_fail" --> KEEP["Safe Retention<br/>Keep y* untouched (R->W ~ 0)"]

    G -- "|Y| == 0 and m_trunc == k0<br/>(Regime 2C: Total Truncation / Q5)" --> P2C["Deadlock-Gated Algorithmic Escalation<br/>Abort redundant 32k text rollouts;<br/>1x Algorithmic/Symbolic Sandbox Solve + Blind Checker"]
```

### 默认门控与核心链条（零参数、零正则）
- **默认门控严格基于 $(|\mathcal{Y}|, m_{\mathrm{trunc}})$**：**永久砍掉默认题干正则嗅探（`problem_cue` regex）**，确保触发逻辑纯统计、零泄漏、无启发式过拟合。
- **机制 1（Decoupled Fast Spec-to-Probe Translation）**：将“长思考解题”与“规范到代码翻译”彻底解耦。仅输入原题形式化约束与候选答案集 $\{y_i\}$，DeepSeek/Qwen 显式关闭思考（`thinking: {"type": "disabled"}`），GLM 锁定 `reasoning_effort="low"`，产出 ≤30 行确定性检验脚本（单次成本压缩至 `1.5k–3k` Token，允许至多 1 次语法/导入报错秒修）。
- **机制 2A（Differential Candidate Arbitration + 全否升级链路）**：
  - 同一脚本同时检验全部竞争候选 $\{y_1, \dots, y_m\}$；
  - 仅当脚本无报错且严格区分候选集（$1 \le |\mathcal{Y}_{\mathrm{pass}}| < |\mathcal{Y}|$）时，以 **0 重解成本**直接淘汰被证伪的多数错解、扶正幸存真解；
  - **2A 全否升级至 2B**：当脚本无报错运行且 $|\mathcal{Y}_{\mathrm{pass}}| == 0$（池内全部候选均被证伪）时，提取具体反例 JSON 对象 $w$，强制送入 **2B 双盲原语核验器**；仅当盲写校验脚本沙盒执行全部 `assert` 通过后，升级触发单次完整 32k 重解，否则安全回退原多数票。
- **机制 2B（Dual-Checked Witness Breakout）**：针对有删失的单一幸存共识（$|\mathcal{Y}|=1, m_{\mathrm{trunc}}>0$），先搜索具体反例对象 $w$（纯 JSON），再经**盲写校验代码沙盒核验**确认合法后才触发完整 32k 重解；核验不通过则静默保留 $y^*$，锁死 $R \to W \approx 0$。
- **机制 2C（Deadlock-Gated Algorithmic Escalation）**：针对 $k_0$ 路全截断死锁（Q5，$|\mathcal{Y}|=0, m_{\mathrm{trunc}}=k_0$），彻底取代 CARE-Scale 的“0% 弃权掉点”，早检中止高耗能同质文本续采，改派 1 次算法/符号沙盒计算求解 + 盲原语核验。

---

## 2. 永久斩断的历史退路（Hard Cutoffs）

基于 `v4 MS0`、`v5 MS1–MS4` 与 `Issue #53 Pillar 2` 的实证证伪，以下 6 项不再保留任何分支或代码路径：
1. **局部代码修补（Minimal Patch）**：Pillar 2 原生 32k 实验在 `S1` 上落后 Resample `-33.3 pp` 且丢失 `6/12 (50%)` 初始好路线。
2. **步骤级 DAG 剪枝与局部步骤证伪**：`v4 MS1-C` 证实“局部步骤逻辑 100% 忠实证伪 ≠ 终答错误”（误伤 `2/30` 正确共识题）。
3. **`S1–S5` 多动作分类路由与 `OOF NUCC` 效用背包表**：`v5 MS2` `State × Action LRT p = 0.9033`，`v5 MS3` Pooled 效用调度胜出 `0/3` 档。
4. **默认题干正则嗅探（`problem_cue` regex）**：由纯统计门控 $(|\mathcal{Y}|, m_{\mathrm{trunc}})$ 彻底取代。
5. **将“CARE-Scale-Fixed 遇难早停弃权”作为主卖点**：DeepSeek 上准确率全面低于 `Naive-EarlyStop`（`73.9% vs 75.7%`、`88.1% vs 89.6%`），仅作对比基线保留。
6. **已饱和简单基准（`AIME60`）作为主提分战场**：DeepSeek `K=8` 已达 `59/60 = 98.3%`；主战场永久锁定非饱和 `Hard-250`。

---

## 3. 代码硬约束（Phase 0 & Phase 1 Mandatory Engineering Invariants）

### 3.1 Phase 0：`care_metrics.py` 与评估口径修复（0 API 消耗）
1. **移除单簇归一化坍缩（`scale = k_valid / sum_raw_valid`）**：
   - 修复前：`src/ricl_experiment/care_study/care_metrics.py` 中 `scale = k_valid / sum_raw_valid` 与 `naive_score = cluster_w_raw[maj_ans] / sum_raw_valid` 会在单答案簇（DeepSeek 非 Dev60 108 题中占 **106/108**）上把 `CISC`、`Self-RISC`、`Cross-RISC` 全部强行压平为 `1.0`。
   - 修复硬约束：**移除 `scale = k_valid / sum_raw_valid`**，严格保留 $w_i \in [0, 1]$ 原生权重尺度（如 CISC 原始校准置信度、RISC 真实 `p_yes` 与 `vote_frac * p_yes`），并离线重算全部历史与现行基线。
2. **补齐单位/度数与 LaTeX 格式等价规范化**：
   - 补齐度数与常见单位/格式规范化（如 `336^\circ` ↔ `336`、`\dfrac` ↔ `\frac`、`17.5\%` ↔ `17.5`、外层 `\( \)` / `n = 3` 等），根治 `aime2025__19`（`336` vs `336^\circ`）类假分歧与 `v4`（10/11 假 WC）类判分假阴性。

### 3.2 Phase 1：2B 独立原语核验器强制沙盒执行协议（禁用文本 Judge）
- **严禁自然语言文本 Judge** 作为反例核验器。
- 强制执行 **“纯 JSON 反例对象 + 盲写校验代码”双盲沙盒协议**：
  1. **Search Stage（输出受限）**：探针仅允许输出结构化 JSON 反例对象（如 `{"witness": {...}, "claimed_value": ...}`），**严禁透传解题过程、推理文本或 `covers_all=True` 等自判布尔值**。
  2. **Blind Check Stage（上下文完全隔离）**：独立核验器**仅见原始题干 + 候选答案 $y^*$ + 纯 JSON `witness`**，在关闭/低思考模式下盲写独立 Python 校验脚本，逐条用 `assert` 核验题干所有原始约束条件，并验证 `witness` 对 $y^*$ 构成严格数学反证。
  3. **Deterministic Gate**：脚本必须在隔离沙盒中 `returncode == 0` 且所有 `assert` 通过，方才触发 2B 完整 32k 重解；任何异常、超时、断言失败或缺失 witness 一律静默保留原解。

---

## 4. 模型组合与基准拍板（Locked Models & Datasets）

### 4.1 双层异构主模型 + 第三家族补充
1. **先做 `Qwen3-14B` 在线接口可用性探活（Phase 0 必做）**：
   - **主选（若 `Qwen3-14B` 在线接口可用）**：锁死 **`DeepSeek-v4.1-flash` + `Qwen3-14B`**，直接零成本复用本地冻结 `Qwen3-14B Hard-310` 轨迹池（其中 `Hard-250` 已有 `+12.4 pp` = 31/250 现成 2A 盘子），保证**同底座生成—探针—核验—重解自闭环**。
   - **备选（若 `Qwen3-14B` 在线接口不可用）**：切换 **`Qwen3.8-flash`**；**明确禁用 `Qwen3.8-27B`**。
2. **第三模型家族鲁棒性补充**：保留 **`GLM-5.3-flash`**（最低仅支持 `reasoning_effort="low"`），用于验证当模型无法完全关闭 thinking 时的跨家族泛化与鲁棒性。

### 4.2 非饱和主基准
- 主战场锁死 **`Hard-250` = `BeyondAIME-100` (100) + `Omni-MATH-150` (150)**（已内置于 `data/track3-hard310/problems.jsonl`，已完成 $\ge 0.97$ 跨库去重）。

---

## 5. 分阶段执行计划与 Go/No-Go 门禁（Phase 0 → Phase 3）

### Phase 0：修尺子 + 探活 + 零成本基线重算（0 研究推理 API 消耗）
- 修复 `care_metrics.py`（移除 `scale = k_valid / sum_raw_valid`、保留 $w_i \in [0, 1]$ 原生尺度）与单位/度数 LaTeX 规范化 + 补齐单测。
- 离线重算全部现有轨迹池的真实 `SC / CISC / Self-RISC / Cross-RISC / +CARE` 指标，确认无归一化坍缩。
- 执行 1 次极轻量的 `Qwen3-14B` 在线接口可用性探活，落盘模型锁（`Qwen3-14B` vs `Qwen3.8-flash`）。
- 从本地冻结池导出 Phase 1 **60 题全触发高压切片清单（冻结 manifest，含金丝雀 ID 校验）**。

### Phase 1：60 题全触发高压切片验真（Hard Go/No-Go Gate）
- **切片构成（总计 `N = 60`，全部处于门控触发态，无“免检水题”注水）**：
  - **`15` × `2A-Wrong`**：池内存在竞争候选且含少数派正解、但被多数票投死的分歧错题；
  - **`15` × `2B-Wrong`**：高删失幸存单共识或全错/CBW 题；
  - **`10` × `2C-Deadlock`**：早期采样全截断无答案（Q5）死锁题；
  - **`20` × `Gate-Triggered R→W Controls`**：**触发门控（存在分歧或删失）但原始多数解已经正确**的高压防误杀对照题，**强制纳入历史金丝雀 `beyondaime__011` 与 `omnimath__test_03687`**。
- **4 条过线硬杠杠（全绿才解锁 Phase 2）**：
  1. **探针可执行率**：机制 1 解耦快探针有效执行率（首轮 / 最多 1 次语法秒修）从 Pillar 2 的 `33.3%` 跃升至 **`≥ 85%`**，且中位探针 Token **`≤ 3,000`**；
  2. **零误杀安全红线**：`20` 道触发门控正确对照题上 **`R→W = 0/20`**（`beyondaime__011` 与 `omnimath__test_03687` 严格 `0` 退化）；
  3. **2A 差分净胜率**：`15` 道 `2A-Wrong` 在等预算下准确率显著击败同质 `Resample` 与修复口径后的 `Cross-RISC`；
  4. **2B+2C 破局与算力经济学**：`15 2B-Wrong + 10 2C-Deadlock` 实现明确正转化（含 2A 全否升级验证），全切片整体净计算增益 **`NCG > 0`**。

### Phase 2：`Hard-250` 双层异构模型全量主实验（Phase 1 过线后启动）
- **主模型**：`DeepSeek-v4.1-flash` + `Qwen3-14B`（或 `Qwen3.8-flash`）全量 `Hard-250`；`GLM-5.3-flash` 跨家族鲁棒性验证。
- **对比基线矩阵**：`SC_K8`、`CISC`（原生尺度修复版）、`Self-RISC`（修复版）、`Cross-RISC`（修复版）、`TIR-SC`、`PROVE-style`（无门控全量程序验证）、`Naive-EarlyStop`、`CARE-Scale-Fixed`。
- **核心消融实验**：
  1. `w/o Censoring Gate`（全量无门控运行，检验 CARE 雷达的省算力与防误伤贡献）；
  2. `w/o Fast Decoupled Probe`（还原 `reasoning_effort="high"`，复现并量化验证税）；
  3. `w/o Blind Primitive Checker`（去掉盲写校验沙盒，直接信探针输出，量化 $R \to W$ 退化）；
  4. `w/o 2A-AllFail-to-2B Escalation`（2A 全否直接放弃不升级 2B）；
  5. `w/o 2C Deadlock Escalation`（退回 CARE-Scale 弃权或继续文本采样）。
- **核心报告指标**：Accuracy（主指标 + 95% 配对 Bootstrap CI & McNemar 检验）、Mean Tokens & NCG/1k、Risk–Coverage AURC & AUROC & Risk@80%、$R \to W$ 误杀率与 `good_route_lost`。

### Phase 3：单仓论文图表、复现脚本与文档收口
- 统一在 `RiCL_experiment`（`arr` 主线）合入全部代码、单测、离线复算脚本、主表/消融表/帕累托前沿图与修订后的论文方法文档。
