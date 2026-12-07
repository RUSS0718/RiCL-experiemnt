# RiCL-woDAG v2 · 论文核心 Story 与 Claim–Evidence 蓝图

**文档定位**：现行论文核心叙事与投稿定位真源（供 Abstract / Introduction / Method / Experiments 对齐）  
**版本**：`RiCL-woDAG v2`（2026-12-07）  
**配套规格真源**：[METHOD_ALIGNMENT_WODAG_V2.md](METHOD_ALIGNMENT_WODAG_V2.md)

---

## 1. 论文标题与一句话 Elevator Pitch

### 核心标题
- **主选**：**Verifier-Gated Heterogeneous Test-Time Scaling with Truncation-Aware Calibration for Trustworthy Mathematical Reasoning**
- **副选**：**RiCL-woDAG v2: Breaking Homogeneous Blind Spots via Domain-Adapted Hybrid Verifiers and Adaptive Cross-Family Routing**

### 一句话 Elevator Pitch
> 面对强推理大模型（如 DeepSeek、Qwen3、GLM）在竞赛数学测试时扩展中暴露的三大难题——**长链截断删失（Truncation Censoring）、同家族高置信错答（Consistent-but-Wrong, `CW/CR`），以及通用过程奖励模型（PRM）在新一代长思维链上的严重分布偏移（零样本 `CW/CR AUROC` 仅 `~0.53`）**——我们提出 **RiCL-woDAG v2**：以 **截断感知置信度校准 `CARE`** 为底座，结合 **零额外参数的三元混合验证器（零样本尾步分 + 不微调步级轨迹校准 + `1-epoch` LoRA 微调 PRM）** 与 **验证器门控的三层异构自适应路由（`K=2 -> 4 -> 8`）**，在不拆解自然语言推理轨迹成串行 DAG、也不追加额外多轮文本生成的前提下，以低于或持平单家族 `K=4` 的 Token 预算突破强单模型准确率上限并显著压低选择性风险（`AURC`）。

---

## 2. 核心 Story 三幕结构

### 第一幕：三大实证动机（为什么原有方法与裸 PRM 都不足以解决问题）
1. **长链截断导致传统投票与校准失真**：在竞赛难题池中，超长推导触发长度截断后直接参与投票或置信度计算会导致风险排序失效；`CARE` 通过将截断与错误提取显式纳入支持度上下界与有效熵惩罚，构成不可替代的信任底座（去掉 `CARE` 的 `Stage2B_ep2_BoN` 在 `493` 题上 `AURC` 从 `0.0653/0.0742` 恶化到 `0.09431`）。
2. **通用 PRM 在强推理模型上存在严重的域偏移**：`Qwen2.5-Math-PRM-7B` 零样本直接打分时，`POOLED_K4`（`n=1,930`）`Trace AUROC` 仅 `0.5401`（`geo`）/ `0.6146`（`last`），全票错检出 `CW/CR`（`n=361, w=28`）仅 `0.5331`（`geo`）/ `0.6327`（`last`），无法有效区分强模型的“完整错解 vs 完整正解”，选优几乎无显著收益。
3. **朴素异构投票互相稀释，纯步级或纯微调各自存在短板**：异构混合（`DeepSeek + Qwen3.8`）虽把 `Hard-201` 候选覆盖上限 `Pass@8` 拉升至 `90.05%`，但简单等权投票（`Hetero_SC_K8` `83.70%`）反而略低于强单模型（`Homo_Q38_K4_SC` `83.84%`）且耗费 `+78%` Token；而只做不微调轨迹校准（`Stage 2A`）看懂了“长度与曲线形态”却看不懂“全票自信算错”（`CW/CR 0.6123`），只做 `2-epoch` LoRA 微调（`Stage 2B ep2`）又在高截断池（`DS-1017`）与干净子集（`unseen405`）上出现轻度过拟合尖峰。

### 第二幕：RiCL-woDAG v2 三项核心技术贡献
1. **CARE + 解耦风险评分（`WinSum_over_K` / `CARE_x_WinMeanP`）**：解决原版 `CARE` 在全票一致题目上忽略绝对验证器质量（使 `CW` 置信度底线停留在 `0.50` 以上）的问题，在保持零超参数的同时恢复“截断 + 分歧 + 全票错”三重风险敏感性。
2. **零额外参数的三元混合过程验证器（`Hybrid_Tri_0last_2A_2Bep1`）**：等权融合 `Stage 0` 零样本尾步分、`Stage 2A` 18 维步级轨迹特征校准与 `Stage 2B (1-epoch, 0.75% LoRA)` 语义验证器。该设计既将 `CW/CR` 检出从 `0.5331/0.6327` 拉升至 `0.7565`（单用 `ep1` 为 `0.7656`；`BeyondAIME-100` 盲测达 `0.8373`），又保留 `Stage 0` 在长截断池的鲁棒性，在 `unseen405`（`AURC 0.03251`）与 `DS-1017`（`AURC 0.01133`）同时击败单用子模块与外部基线。
3. **验证器门控三层异构自适应路由（`2 -> 4 -> 8`, $\tau_1=0.50, \tau_2=0.50$）**：先由两异构家族各采样 1 条构成探针，仅当双方有效且规范化答案一致**并且**最小验证分 $\ge \tau_1$ 时早停（防止“异构双错共振”）；否则依次扩采至 `K=4`（支持 $\ge 3$ 且胜者均分 $\ge \tau_2$ 时早停）与全量 `K=8`。

### 第三幕：边界诚实化声明（Anti-Overclaim）
- **单家族干净子集边界**：在剔除高难开发题的 `unseen405`（基线已达 `87.41%`）与 `unseen_2A`（`n=65`）单家族场景下，任何校验器在准确率上的净增益均较小且统计不显著；因此本工作将**单家族核心贡献**严格定位于 **显著降低 `AURC` 与提升 `CW/CR` 检出**，将**准确率帕累托突破**严格定位于 **异构候选池 + 门控防稀释**。
- **阶段边界**：本文档目前引用的实验结果全部来自 **Protocol 1 跨基准盲测**、**Protocol 2 5 折严格 `question_group_id` 分组无泄漏 OOF** 与 **离线异构回放（Track 1 / T5 Pilot）**；端到端真实盲测 **Track 2 / T9** 将在锁定阈值后由 [`run_wodag_v2_track2.py`](../scripts/run_wodag_v2_track2.py) 单次跑出。

---

## 3. Claim–Evidence 对照表（仅引用已验证实测数据）

| 核心主张（Claim） | 验证场景与协议 | 实测指标与统计显著性 |
| :--- | :--- | :--- |
| **C1 · 跨基准盲测大幅压低风险并检出 `CW/CR`** | Protocol 1 `BeyondAIME-100` 盲测（训练不含 BeyondAIME） | `Trace AUROC`: `0.6108 -> 0.8259` (`ep2`)；`CW/CR` (`n=149, w=11`): `0.5441/0.6759 -> 0.8373`；单家族 `N=200` `AURC`: `0.08771 -> 0.04210`（Bootstrap `p=0.001`） |
| **C2 · 三元混合验证器全局兼顾 `Acc` 与 `AURC`** | Protocol 2 5 折分组 OOF（`309` 有效题组, `2,761` 轨迹） | `CW/CR` (`n=361, w=28`): `0.5331/0.6327 -> 0.7565`；`all493`: `Acc 81.14% -> 82.56%`, `AURC 0.08761 -> 0.05568`；`unseen405`: `AURC 0.06477 -> 0.03251` (`AUROC 0.8667`) |
| **C3 · 击败 `CISC` 与 `Self/Cross-RISC`** | Protocol 2 `DS-1017 K=8`（`N=117`, `Acc=89.74%`） | `AURC`: `CISC 0.03416` / `SC 0.02541` / `Cross-RISC(GLM) 0.02144` / `Self-RISC 0.02130` vs **`Hybrid_Tri 0.01133`** (`AUROC 0.9532`) |
| **C4 · 异构三层路由实现 Acc/Token/AURC 帕累托支配** | `Hard-201` (`DS+Q38`, `N=201`, `B=100`) & `BeyondAIME-100` (`N=100`) | `Hard-201`: `avg_k=3.35`（较 `Q38_K4` 省 **`-7.61%`** Token，较 `Hetero_SC_K8` 省 **`-48.1%`** `p=0.0`），`Acc 85.96%`（vs `Q38_K4` `+2.12pp, p=0.007`；vs `DS_K4` `+5.08pp, p=0.002`），`AURC 0.05475`（vs `DS_K4 -0.04492, p=0.0`）。`BeyondAIME-100`: `avg_k=3.10 (-12.65%)`, `Acc 85.66% (+3.28pp, p=0.011)`, `AURC 0.04544` |
| **C5 · 第二异构家族对验证跨家族泛化** | `DS-1017 + GLM-5.3`（`N=42`, `B=100`, `Pass@8=97.62%`） | `Adap2to4to8_Hybrid_Tri`: `avg_k=3.01`（较 `GLM53_K4` 省 `-7.28%`，较 `Hetero_SC_K8` 省 `-47.6%` `p=0.0`），`Acc 97.62%`（vs `GLM53_K4 +9.41pp, p=0.005`），`AURC 0.00057`（`p=0.0`），零稀释 `DS1017` 高准确率 |
