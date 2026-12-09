# PACT · 论文核心 Story 与 Claim–Evidence 蓝图

**文档定位**：现行论文核心叙事与投稿定位真源（供 Abstract / Introduction / Method / Experiments 对齐）  
**版本**：`PACT`（Prefix-Causal Adaptive Cross-Family Test-Time Scaling，基于 `RiCL-woDAG v2` 全量审稿级问题清零升级，2026-12-09）  
**配套规格真源**：[METHOD_ALIGNMENT_PACT.md](METHOD_ALIGNMENT_PACT.md)  
**升级评测真源**：[`PACT_UPGRADE_REPORT.md`](../results/pact_upgrade/PACT_UPGRADE_REPORT.md)（`100` 排列 × `2000` 簇 Bootstrap，零新增 API/GPU 费用）  
**历史基线审计真源**：[`PHASE0_AUDIT_REPORT.md`](../results/wodag_v2_phase0/PHASE0_AUDIT_REPORT.md) · [`TRACK2_FROZEN200_REPORT.md`](../results/wodag_v2_track2/TRACK2_FROZEN200_REPORT.md) · [`PHASE2_ABLATION_COST_REPORT.md`](../results/wodag_v2_phase2/PHASE2_ABLATION_COST_REPORT.md) · [`PHASE2_7B_JUDGE_AND_ALT_PRM_REPORT.md`](../results/wodag_v2_phase2/PHASE2_7B_JUDGE_AND_ALT_PRM_REPORT.md) · [`PHASE3_DIAGNOSTICS_REPORT.md`](../results/wodag_v2_phase3/PHASE3_DIAGNOSTICS_REPORT.md) · [`PHASE4_GENERALIZATION_REPORT.md`](../results/wodag_v2_phase4/PHASE4_GENERALIZATION_REPORT.md)

---

## 1. 论文标题、命名映射与核心研究问题

### 核心标题
- **主选**：**PACT: Closing the Diversity–Reliability Gap in Black-Box Test-Time Scaling via Prefix-Causal Routing and Selective Verification**
- **副选**：**PACT: Prefix-Causal Adaptive Cross-Family Test-Time Scaling for Trustworthy Reasoning**

> **口径纠偏声明**：全文不再使用 `Truncation-Aware Calibration` 作为主方法标题，也不再把原 `CARE` 公式作为独立方法创新主张；离散风险排序质量（`AURC` / `E-AURC` / `Risk@Coverage`）与概率置信度校准（`ECE` / `Brier`）严格解耦评估。

### 术语与符号映射表
| 论文正式英文命名 | 中文表述 | 数学符号 / 公式 | 原脚本代号 |
| :--- | :--- | :--- | :--- |
| **`PACT`** | 前缀因果自适应跨家族测试时扩展框架 | — | `RiCL-woDAG v2` |
| **`Tri-View Hybrid Verifier`** | 等权三视图混合验证器 | $v_{\mathrm{tri}}(\tau_i) = \frac{1}{3}(p_{\mathrm{zs}} + p_{\mathrm{stat}} + p_{\mathrm{adapt}})$ | `Hybrid_Tri_16d` |
| **`Zero-Shot Terminal Prior`** | 零样本尾步先验分 | $p_{\mathrm{zs}}(\tau_i)$ | `Stage0_last` |
| **`Trajectory Structural Calibrator`** | 16 维全链结构统计校准分 | $p_{\mathrm{stat}}(\tau_i)$ | `Stage2A_16d` |
| **`Outcome-Adapted PRM Head`** | 轻量结果适配微调分 | $p_{\mathrm{adapt}}(\tau_i)$ | `Stage2B_ep1` |
| **`Truncation-Penalized Consensus Support (TPCS)`** | 截断惩罚归一化获胜支持度 | $\mathrm{TPCS}_K = \frac{1}{K}\sum_{i \in \mathcal{W}_{\mathrm{valid}}} v(\tau_i)$ | `CARE + WinSum_over_K` |
| **`Prefix-Causal Tiered Router`** | 严格前缀因果三层路由器 | $K \in \{2 \to 4 \to 8\}$ | `Adap 2->4->8` |

---

## 2. 核心 Story：Diversity–Reliability Gap 与三大瓶颈

> **核心问题**：*Why doesn't heterogeneous reasoning diversity reliably translate into reliability?*

### 第一幕：Diversity–Reliability Gap 的三大瓶颈（实证动机）
1. **Generation Bottleneck（生成瓶颈：同家族共错盲区 vs 跨家族覆盖上限）**：
   - 在 `Hard-201` 上，同家族条件同错率高达 `0.7761`（联合错率是独立假设的 `3.728×`）；`frozen200` 上跨家族采样把条件同错率从 `0.7761` 降至 `0.5522`（`GLM→DS` 降至 `0.3788`），并将候选覆盖率 `Pass@8` 拉升至 `90.05%`（`Hard-201`）与 `96.50%`（`frozen200`）。
2. **Verification Bottleneck（验证瓶颈：投票稀释、截断删失与跨分布信号收益反转）**：
   - 朴素异构等权投票（`Hetero_K8_SC`）在 `Hard-201` 上稀释强单模型准确率（`83.70%` vs `Homo_Q38_K4_SC 83.84%`）且耗费 `+78%` Token；
   - 未适配 PRM（`p_zs`）在长链推理上严重域塌陷（`BeyondAIME` `AUROC=0.6108`，`Llama3.1-8B` 仅 `0.4930`）；
   - **验证信号适用域与收益反转（WP-3 实证）**：在 7 组配置中，`Tri-View` 仅在 3/7（`Hard-201`, `frozen200`, `GPQA`）AURC 优于单用 `p_adapt`，而在 `BeyondAIME-100`（`0.04069 vs 0.04447`）、`fresh2025`（`0.00039 vs 0.00120`）、`DS×GLM`（`0.00480 vs 0.00589`）、`Llama_frozen200`（`0.00429 vs 0.00548`）上 `p_adapt` 更优。归因实验表明，`p_stat` 在高正确率简单集（`frozen200`）上因关闭先验偏移还原与长度特征分布偏移而退化（`Trace AUROC=0.5543, ECE=0.29658`；移除长度特征并还原类别先验后，`AUROC` 回升至 `0.5966`、`ECE` 降至 `0.04428`，`Tri_View_refined` 在 `frozen200` 上将轨迹 `AUROC` 提升至 `0.7943`、`ECE` 降至 `0.02696`）。
3. **Allocation Bottleneck（分配瓶颈：固定池浪费与无门控早停共振）**：
   - 固定 `K=8` 在简单共识题上浪费 `2×` 预算；无验证器早停（`Adap_Ungated_SC`、`ESC_W2_Hetero`）把双错共振直接放行至 Tier 1，导致 `Hard-201` `AURC=0.08904`、`frozen200` `AURC=0.01613–0.01617`。只有将预算按前缀生成-验证联合状态路由至异构分歧难题（`Hard-201` `Tier 3` 仅占 `18.36%`，准确率比 `Homo_Q38_K4_SC` 净高 `+9.08pp`），才能实现准确率、风险与成本的联合改善。

### 第二幕：三项精炼核心贡献
1. **实证发现**：揭示黑盒异构测试时扩展中的 **Diversity–Reliability Gap**，量化同家族共错放大、异构投票稀释以及不同验证信号在不同难度/正确率分布下的收益反转规律。
2. **验证与风险聚合**：提出低成本结果适配（`Outcome-Adapted PRM Head` $p_{\mathrm{adapt}}$，LoRA `0.7458%` 参数 / 约 `\$0.17` 训练成本）与三视图组合（`Tri-View Hybrid Verifier`），配套 **截断惩罚共识支持度（`TPCS`）** 与 **单调保序后校准**——在不改变风险排序（`AURC / E-AURC / Risk@Cov` 严格不变）的前提下将题级校准误差 `ECE` 压缩 `4×–5.5×`。
3. **严格前缀因果计算分配与前沿对标**：提出 `Prefix-Causal Tiered Router`（$K \in \{2 \to 4 \to 8\}$），在不拆解推理链、无前视泄漏的前提下改善准确率、等覆盖率选择性风险与成本权衡，并在同口径下完成对 2025–2026 五项代表性工作的差异化实证对照。

---

## 3. 审稿级关键升级证据（WP-2 至 WP-5 全量实测汇总）

### 3.1 WP-2：真·截断机制四路正交消融（取消 `CARE` 独立创新主张）
由于缓存池中所有 `is_length_truncated=True` 轨迹均无提取答案（`extracted_answer=None`），`A0 (no_filter_no_penalty)` 与 `A1 (filter_only_kvalid)` 在缓存数据上表现一致；对比 **`A1 (denom=K_valid)`**、**`A2 (unweighted, denom=K)`** 与 **`A3 (Full TPCS, denom=K)`** 清晰剥离了“验证器加权”与“$1/K$ 截断惩罚”各自的作用：
- **验证器加权的显著增益（`A3` vs `A2`）**：
  - `Hard-201`：`AURC 0.07291 -> 0.05425 (-0.01866)`, `E-AURC 0.05834 -> 0.04354`, `Risk@80% 0.07861 -> 0.06789 (p=0.0395)`, `Acc 83.65% -> 85.96% (+2.31pp)`；
  - `frozen200`：`AURC 0.01615 -> 0.00522 (p < 0.001)`, `Risk@80% 0.01439 -> 0.00494 (p=0.0115)`；
  - `DS×GLM frozen200`（高截断 10.9%）：`AURC 0.01044 -> 0.00589 (p=0.0335)`。
- **$1/K$ 分母惩罚（`A3` vs `A1`）的权衡边界**：
  - 在偏易/高分歧 `DS×GLM` 与 `GPQA` 上，全池分母 $1/K$ 将 `Risk@80%` 从 `0.01094` 降至 `0.00600`（`DS×GLM`）及 `AURC` 从 `0.02949` 降至 `0.02792`（`GPQA`）；但在少量含截断高正确池（`frozen200 N_trunc=11`）中，分母惩罚会将少量最终仍答对的含截断题推低至排序尾部，使 `A1` 全局 `AURC` 略低（`0.00465 vs 0.00522, p=0.0105`），揭示了过度惩罚部分截断正确池的真实风险权衡。

### 3.2 WP-3：7 组配置验证器适用域与选型结论
明确区分 **4 个独立测试分布**（`Hard-201`, `frozen200`, `fresh2025`, `GPQA-Diamond`）与 **3 个受控扩展切片**（`BeyondAIME-100`, `DS×GLM`, `Llama_frozen200`）：
- **无单一验证器在所有分布上绝对支配**：
  - **高难竞争 / 高分歧 / 领域偏移场景**（`Hard-201`）：`Tri-View`（`Acc=0.8596, AURC=0.05425, AvgTok=71,430`）与 `Dual (p_zs + p_adapt)`（`Acc=0.8578, AURC=0.05253, AvgTok=69,123`）在准确率、风险与 Token 上形成比单用 `p_adapt`（`Acc=0.8549, AURC=0.06183, AvgTok=79,194`）更优的联合帕累托权衡；
  - **干净 / 时序外推 / 非对称弱模型 / 跨架构底座场景**（`fresh2025`, `DS×GLM`, `Llama_frozen200`）：`p_adapt` 及单前向 `OnePass_S2B_Tri` 凭借更高的单轨迹判别力与更低校准误差取得更优 `AURC`（`0.00036–0.00039`, `0.00480`, `0.00429`）与更低 GPU 推理开销（`0.37s/题` vs `0.63s/题`）。

### 3.3 WP-4：等覆盖率选择性风险与单调保序后校准
1. **等覆盖率风险对比（`Risk@80%` / `Risk@90%` / `E-AURC`，取代裸 `CW(conf>=0.70)` 主张）**：
   - `Hard-201`：`PACT_TriView_TPCS` 取得 `E-AURC=0.04354, Risk@80%=0.06789, Risk@90%=0.09481`，显著击败 `Adap_Ungated_SC`（`E-AURC 0.07416, p=0.0085`; `Risk@80% 0.08447, p=0.0045`）与 `ESC_W2_Hetero`（`E-AURC 0.07426, p=0.0085`; `Risk@80% 0.08427, p=0.0065`）；`PACT_p_adapt_TPCS` 将 `Risk@80%` 进一步压至 `0.05907`。
   - `frozen200`：`PACT_TriView_TPCS` 取得 `E-AURC=0.00337, Risk@80%=0.00494`（vs `Homo_Q38_K4_SC` `0.00586 / 0.00538`；显著优于 `Adap_Ungated_SC` 与 `ESC_W2_Hetero` 的 `0.01437–0.01441 / 0.01436`，`p < 0.001` / `p=0.0115`）。
2. **单调保序后校准（严守零目标集调参：在 `Hard-201` 拟合，零调参迁移至 `frozen200`）**：
   - `PACT_TriView_TPCS` 在 `frozen200` 上：**`AURC=0.00522`、`E-AURC=0.00337`、`Risk@80%=0.00494` 严格保持 100% 不变**，而题级 `ECE` 从 `0.15690` 降至 **`0.03859`（Platt） / `0.02867`（Isotonic）**，Brier 从 `0.06000` 降至 `0.03551 / 0.03367`；
   - `PACT_p_adapt_TPCS` 在 `frozen200` 上：**`AURC=0.00610`、`E-AURC=0.00455`、`Risk@80%=0.01081` 严格不变**，题级 `ECE` 从 `0.06511` 降至 **`0.03063`（Platt） / `0.03109`（Isotonic）**（全面持平或优于 `Homo_Q38_K4_SC` 的 `0.03255`）。

### 3.4 WP-5：五篇 2025–2026 强相关前沿工作零成本忠实对照
| 前沿工作 | 同口径忠实对照结论（实测数据） | PACT 的差异化定位与价值 |
| :--- | :--- | :--- |
| **CISC** (ACL 2025 Findings) | 补齐原生 `SOFTMAX(T)` 协议：`DS-1017` `AURC=0.04056`（vs `Tri_View 0.01115`）；`frozen200` 上 `CISC_Hetero_K4 (T=0.5)` `AURC=0.01542, Risk@80%=0.01342`、`CISC_Hetero_K8 (T=0.5)` `AURC=0.00756`（`83.5k tok`）vs **`PACT_TriView` `AURC=0.00522, Risk@80%=0.00494`（`41.6k tok`）** | 原生自我口头置信度在黑盒强推理长链下排序力不足；`PACT` 以一半 Token 实现更低 `AURC` 与 `Risk@80%` |
| **LLMs as a Jury** (2026) | 利用 `frozen200` 3 家族缓存（`DS×Q38×GLM`）：强三家族 `Jury_3Fam_K6/K12` 达 `Acc=0.9509/0.9537, AURC=0.00320/0.00269`（耗 `54.8k/109.7k tok`）；但在**非对称含弱池 `DS×GLM` 上 `Jury_K8` 跌至 `Acc=0.9250`（`50.0k tok`）**，而 **`PACT_DS_GLM` 达 `Acc=0.9340` 且省 `-35.7%` Token（`32.1k`）** | 清晰界定验证器不可替代边界：当模型池存在弱家族（`GLM`）或需要高难 `Tier 3` 仲裁及低预算早停时，无验证器 Jury 无法替代验证器门控 |
| **Target-Local Verifier Choice** (EMNLP 2026 Findings) | 在 `Hard-201` 固定池 `Fixed_Hetero_K4` 上，即使假设每题选到最理想验证器的 **`OraclePerProblem` 上界**也仅达 `Acc=0.8533, AURC=0.05813, E-AURC=0.04639`；而 **`PACT` 联合生成-验证路由**达到 **`Acc=0.8596, AURC=0.05425, E-AURC=0.04354`**（且比 `Fixed_K8` 省 `-48.0%` Token） | 证明**联合生成预算分配（Allocation）** 提供了纯验证器选择无法触及的准确率与风险上限 |
| **Agreement Is Not Truth** (EMNLP 2026) | `Hard-201 → frozen200` 跨集 Split-Conformal（`δ=0.10`）：在严苛目标风险 `α=0.05` 下，`Homo_Q38_K4_SC` 与 `Adap_Ungated_SC` 均因标定不过而**完全拒答（Coverage `0.0000`）**，而 **`PACT_p_adapt` 与 `PACT_TriView` 分别实现 `91.54%`（实测风险 `0.01354`）与 `87.78%`（`0.01065`）有效覆盖** | 有限样本风险控制（LTT/Conformal）依赖高分离度排序分；`PACT` 在低风险约束下大幅释放有效覆盖率 |
| **ReasonFlux-PRM** (NeurIPS 2025) | 仅训 `0.7458%` LoRA 参数（`53.2M / 7.14B`, `1750.51s` BF16 约 `\$0.17` 一次性成本）；7B PRM 推理 `103.5–140.6 ms/trace`（`OnePass` 变体 `0.37s/题`），并在 `Llama3.1-8B-PRM` 跨架构复现（`0.5196%` 参数、`1191.26s`、`frozen200 AURC=0.00429`） | 证明极低成本结果适配 + 轻量结构校准即可为黑盒长链推理提供可迁移的高性价比验证信号 |
