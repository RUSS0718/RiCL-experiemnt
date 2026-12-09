# PACT · 论文核心 Story 与 Claim–Evidence 蓝图（终稿）

**文档定位**：现行论文核心叙事与投稿定位真源（供 Abstract / Introduction / Method / Experiments 对齐）  
**版本**：`PACT`（Prefix-Causal Adaptive Cross-Family Test-Time Scaling · WP-1–10 全面加固版，2026-12-09）  
**配套规格真源**：[METHOD_ALIGNMENT_PACT.md](METHOD_ALIGNMENT_PACT.md)  
**实测报告真源**：[`PACT_UPGRADE_REPORT.md`](../results/pact_upgrade/PACT_UPGRADE_REPORT.md) · [`PACT_PHASE2_REPORT.md`](../results/pact_phase2/PACT_PHASE2_REPORT.md)  
**历史基线真源**：[`PHASE0_AUDIT_REPORT.md`](../results/wodag_v2_phase0/PHASE0_AUDIT_REPORT.md) · [`TRACK2_FROZEN200_REPORT.md`](../results/wodag_v2_track2/TRACK2_FROZEN200_REPORT.md) · [`PHASE2_ABLATION_COST_REPORT.md`](../results/wodag_v2_phase2/PHASE2_ABLATION_COST_REPORT.md) · [`PHASE3_DIAGNOSTICS_REPORT.md`](../results/wodag_v2_phase3/PHASE3_DIAGNOSTICS_REPORT.md) · [`PHASE4_GENERALIZATION_REPORT.md`](../results/wodag_v2_phase4/PHASE4_GENERALIZATION_REPORT.md)

---

## 1. 论文标题与核心研究问题收敛

### 核心标题
- **主选**：**Preventing False-Consensus Early Stopping in Adaptive Cross-Family Test-Time Scaling**
- **副选**：**PACT: Cost-Optimal Prefix-Causal Verification under Risk Constraints for Heterogeneous Reasoning**

### 核心研究问题（唯一锋利痛点）
随着多模型互补采样与基于一致性的动态切换框架（如 `ModelSwitch`, AAAI 2026）的提出，「异构采样 + 自适应扩展」本身已不再构成主要原创性来源。我们聚焦于一个更本质、此前未解决的失效机制：
> **当多个强推理模型在采样早期达成一致时，现有自适应扩展方法（`ESC`、`ASC`、`ModelSwitch`）往往因同/跨家族高相关错误共识而过早停止；轻量适配验证信号能否以足够低的额外代价识别并拦截「错误共识早停（False-Consensus Early Stopping, `FC-ESR`）」，从而在相同选择性风险约束下最小化总推理成本（$\min_\pi \mathbb{E}[\mathrm{Cost}_\pi]\;\text{s.t.}\;\mathrm{Risk}_\pi(c) \le \alpha$）？**

---

## 2. Story 三幕结构与三大精炼贡献

### 第一幕：核心瓶颈与动机链条
1. **相关性盲区（动机）**：在 `Hard-201` 上，同家族条件同错率高达 `0.7761`（联合错率是独立假设的 `3.728×`），即使跨家族采样（条件同错率 `0.7149`），在 `ModelSwitch (Q38→DS, K_first=2)`、`ESC_W2` 与 `Adap_Ungated_SC` 上仍有 **`8.08%–10.14%`** 的题目因早期一致错误触发早停（`FC-ESR`），导致在严苛风险约束（`Hard-201 Risk@80% ≤ 0.065`，或 `frozen200 Risk@80% ≤ 0.005`）下全部**不可行**。
2. **PRM 域偏移与竞争工作直接对比（障碍）**：无论是零样本 `Qwen2.5-Math-PRM-7B`（`Hard-201 AUROC=0.6107`）还是专为长链推理设计的开源 **`ReasonFlux-PRM-7B`**（NeurIPS 2025；同硬件 `RTX 4080 SUPER` 实测 `Hard-201 AUROC=0.6158 (last) / 0.5539 (mean)`、`frozen200 AUROC=0.6440 / 0.6723`）和资源受限版 **`ReasonFlux-PRM-1.5B`**（`26.79–43.43 ms/trace`，但单轨 `AUROC=0.6799 / 0.6873`、`ECE=0.23305 / 0.19438`），直接零样本接入均难以可靠拦截错误共识早停。
3. **验证器信号效用失配（机制洞见）**：`Trajectory Structural Calibrator (p_stat)` 的退化归因证明，通过去长度与先验还原把 `frozen200` 单轨迹 `ECE` 从 `0.29658` 降至 `0.04428`（`AUROC 0.5543 -> 0.5966`）后，下游路由 `AURC` 反而从 `0.00568` 恶化至 `0.00781`——**单轨迹判别/概率校准与下游早停决策效用并不等价**。

### 第二幕：最小有效解决方案（开发集锁定的 `PACT-Lite`）
所有组件不再各自强撑独立创新点，而是作为服务于“防错误共识早停”的最小工程闭环：
1. **轻量结果适配（`Outcome-Adapted PRM Head`, $p_{\mathrm{adapt}}$）**：仅微调 `0.7458%` LoRA 参数（`1-epoch BF16`，约 `\$0.17` 一次性成本；`Llama3.1-8B-PRM` 仅 `0.5196%` 参数、`1191s`），将 `Trace AUROC` 拉升至 `0.8125`（`Hard-201`）与 `0.8303`（`frozen200`）。
2. **`Hard-201` 开发集严格锁定 `PACT-Lite`**：
   - **极简单前向主选 `PACT-1Pass (p_adapt)`**：剔除 `16D p_stat` 线性回归与额外 `p_zs` 前向（单次推理仅 `140.6 ms/trace`，比双前向减半 GPU 耗时），在开发集 `Hard-201` 上实现最低 `FC-ESR=3.65%` 与最低 `Risk@80%=0.05907`，并在独立集 `BeyondAIME-100 (AURC 0.04069)`、`DS×GLM (0.00480)`、`fresh2025 (0.00039)`、`Llama (0.00429)` 上全面领先；
   - **双前向均衡版 `PACT-Dual (p_zs + p_adapt)`**：仅保留原始与适配 PRM 等权平均（删去 `p_stat`），在 `Hard-201` 取得最低 `AURC=0.05253`（`69.1k tok`），零调参迁移至 `frozen200` 取得 `Acc=0.9522, AvgTok=41,166.1, AURC=0.00528`（比强同质 `Q38_K4_SC` 仅 `-0.04pp` 且省 `-31.1%` Token）。
   - *注：`Tri-View`（含 `p_stat`）在 `frozen200` `Risk@80% (0.00494)` 仍有联合收益，但 7 组对 `p_adapt` `AURC` 均未达 $p<0.05$ 显著差，故退居完整对比线而非全局默认。*
3. **截断处理与保序后校准（辅助实现）**：`TPCS` 过滤无答案截断轨迹并用 `1/K`（或 `K_valid`）支持度输出风险评分；开发集拟合的全局/分层单调保序 Platt 校准在不改或微改排序的前提下将 `frozen200` 题级 `ECE` 降至 `0.03063–0.03485`。

### 第三幕：三项核心贡献（精炼终版）
1. **问题与机制发现**：揭示并量化多模型自适应扩展（`ESC`/`ASC`/`ModelSwitch`）中的 **False-Consensus Early Stopping (`FC-ESR`)** 失效机理，以及“单轨迹校准改善 ≠ 下游路由效用提升”的验证器失配现象。
2. **轻量适配与 `2×2` 解耦实证**：通过 `1-epoch` 低成本结果适配与严格的 `2×2` 因子消融，分离验证器在「选答」与「早停门控」上的独立与交互贡献，并给出由开发集锁定的极简 `PACT-Lite` 方案（`1-Pass p_adapt` 与 `Dual`）。
3. **等风险最小成本前沿与同硬件对标**：以 **Cost-at-Matched-Risk** 为主准则，证明 `PACT` 在严苛风险约束下相比 `ModelSwitch`、`ESC`、`ASC`、`CISC`、固定池验证器与同硬件实跑的 `ReasonFlux-PRM-1.5B/7B` 均实现了更优的风险-成本权衡（并将 `p_adapt` 反向赋能给 `ModelSwitch` 形成协同增益）。

---

## 3. 核心主张与精确降调边界表（Claim–Evidence & Scope）

| 主张维度 | 核心实测证据（`100` 排列 × `2000` 簇 Bootstrap） | 诚实边界与精确降调表述 |
| :--- | :--- | :--- |
| **对抗 `ModelSwitch` (AAAI 2026) & `ESC`/`ASC`** | `Hard-201`: `PACT_Dual` 相比 `ModelSwitch_Q38toDS_k2_g1.0` 提 Acc `+2.09pp (p=0.0135)`、降 `AURC -0.04975 (p<0.001)`、降 `Risk@80% -2.57pp (p<0.001)`；`PACT_p_adapt` 将 `FC-ESR` 压至 `3.65%`（vs `ModelSwitch 8.08–10.14%`）；在 `Risk@80% ≤ 0.065` 下**仅 `PACT_p_adapt` 可行**。<br>`frozen200`: 在 `Risk@80% ≤ 0.005`（Acc ≥ 0.94）下仅 `PACT_TriView`（`41.1k tok`）与高成本固定/3-fam 池可行；把 `p_adapt` 接入 `ModelSwitch` 可在 `33.8k tok` 实现 `Risk@80%=0.00950` | 在 `frozen200` 较宽松风险（`Risk@80% ≤ 0.015`）下，无验证器 `ASC_p0.85` (`36.2k tok`) 与 `ESC_W2` (`40.0k tok`) Token 更省，但 `Risk@80%` 停留在 `0.01436`（高于 `PACT` `0.00494–0.01081`） |
| **同硬件实跑 `ReasonFlux-PRM-1.5B & 7B`** | `RTX 4080 SUPER (BF16, max_len=4096)`：`RF-1.5B` 延迟 `26.79 / 43.43 ms`、`RF-7B` `101.88 / 177.60 ms`、`Qwen-7B` `69.46 ms`（64 轨同口径对标 `RF-7B 68.19 ms`）；`PACT_Dual` 在 `frozen200` 显著击败 `RF_7B_last`（`AURC 0.00528 vs 0.00981, p=0.0235`）且比 `RF_1.5B` 省 `-7,265 tok` 兼压低 `Risk@80%`（`0.00931 vs 0.01581, p=0.0465`）；在 `Hard-201` 上相比 `RF_7B_last` 显著压低 `Risk@80%`（`p=0.0125–0.0225`） | `RF_1.5B` 在 `Hard-201` 上凭借保守高扩采（`AvgK=3.77, 77.9k tok`）点估计准确率达 `0.8629`，但 `AURC (0.06893)` 与单轨 `ECE (0.19438)` 均劣于 `PACT_Dual (0.05253 / 0.05480)` |
| **`2×2` 解耦消融（选答 × 门控）** | `Hard-201`: 门控（`D` vs `B`）在三种验证信号下均显著降 `AURC`（`p<0.001–0.0015`）且 `p_adapt` 下将 `FC-ESR` 从 `8.31%` 腰斩至 `3.65%`；选答（`D` vs `C`）贡献准确率核心增益（`+1.80pp ~ +2.31pp`） | `frozen200`: 选答（`B`）贡献绝大部分 `AURC` 降幅，`D` vs `B` 仅在 `p_adapt` 下微降 `AURC (-0.00008, p=0.0235)`，说明早停门控在高难分歧分布上价值最大 |
| **修复后逐排列独立题组 LTT 风险控制** | `frozen200`（单排列 `N_cal=100` 独立题组，`α=0.10`）：`PACT_TriView_TPCS` 实现 `80.59%` 有效覆盖（实测均值风险 `0.00663`, P90 `0.01205`, 达标率 `100%`） | 受 `N_cal=100` 二项上界（$1-0.1^{1/100}\approx 2.28\%$）限制，$\alpha \le 0.05$ 理论上不可认证；`Hard-201 → frozen200` 明确界定为探索性跨分布迁移 |
| **与 `Jury`、`Target-Local` 及 `TPCS` 分母的关系** | 2-家族非对称 `DS×GLM` 上 `PACT`（`0.9340, 32.1k tok`）击败 `Jury_2Fam_K8`（`0.9250, 50.0k`）；`Hard-201` 上 `PACT`（`85.96%`）优于固定 `K4 + Oracle`（`85.33%`） | **精确降调**：`frozen200` 上 `3-家族 Jury K6`（`95.09%, 54.8k, AURC 0.00320`）与 `Fixed Hetero K4 + Tri`（`41.6k, E-AURC 0.00175`）构成边界反例；`TPCS 1/K` 分母在 3/4 数据集 `AURC` 略劣于 $K_{\mathrm{valid}}$，仅作为截断实现权衡选项 |
