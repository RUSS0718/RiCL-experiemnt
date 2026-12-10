# PACT · 论文核心 Story 与 Claim–Evidence 蓝图（终稿）

**文档定位**：现行论文核心叙事与投稿定位真源（供 Abstract / Introduction / Method / Experiments 对齐）  
**版本**：`PACT`（Prefix-Causal Adaptive Cross-Family Test-Time Scaling · WP-1–14 审稿与预注册盲测终版，2026-12-10）  
**配套规格真源**：[METHOD_ALIGNMENT_PACT.md](METHOD_ALIGNMENT_PACT.md)  
**实测报告真源**：[`PACT_UPGRADE_REPORT.md`](../results/pact_upgrade/PACT_UPGRADE_REPORT.md) · [`PACT_PHASE2_REPORT.md`](../results/pact_phase2/PACT_PHASE2_REPORT.md) · [`PACT_PHASE3_REPORT.md`](../results/pact_phase3/PACT_PHASE3_REPORT.md) · [`WP14_BLIND_REPORT.md`](../results/pact_wp14_deepmath100/WP14_BLIND_REPORT.md)  
**历史基线真源**：[`PHASE0_AUDIT_REPORT.md`](../results/wodag_v2_phase0/PHASE0_AUDIT_REPORT.md) · [`TRACK2_FROZEN200_REPORT.md`](../results/wodag_v2_track2/TRACK2_FROZEN200_REPORT.md) · [`PHASE2_ABLATION_COST_REPORT.md`](../results/wodag_v2_phase2/PHASE2_ABLATION_COST_REPORT.md) · [`PHASE3_DIAGNOSTICS_REPORT.md`](../results/wodag_v2_phase3/PHASE3_DIAGNOSTICS_REPORT.md) · [`PHASE4_GENERALIZATION_REPORT.md`](../results/wodag_v2_phase4/PHASE4_GENERALIZATION_REPORT.md)

---

## 1. 论文标题、单一默认主方法锁定与核心研究问题

### 核心标题
- **主选**：**Preventing False-Consensus Early Stopping in Adaptive Cross-Family Test-Time Scaling**
- **副选**：**PACT: Cost-Optimal Prefix-Causal Verification under Risk Constraints for Heterogeneous Reasoning**

### 单一默认主方法锁定（WP-13）
论文只突出唯一默认主方法 **`PACT-1Pass`**（单次 7B 结果适配前向 $p_{\mathrm{adapt}}$ + 截断过滤加权支持度 `TPCS` + 可选开发集拟合全局 `Global Platt` 后校准）：
- **`PACT-1Pass`**：在 PACT 三种变体对比的全部 7 组评估配置中，有 6 组达到最低 `Risk@80%`（`Hard-201 0.05907`, `BeyondAIME-100 0.05887`, `DS_GLM_frozen200 0.00031`, `fresh2025 0.00000`, `GPQA-Diamond 0.03241`, `Llama_frozen200 0.00344`），且单次前向 GPU 延迟仅为双前向的一半（RTX 4080 SUPER 上 `339.4–819.1 ms/query`，仅占端到端并行延迟 `0.14%–0.18%` 与端到端总美元成本 `0.16%–0.20%`）。
- **变体与对照分工**：`PACT-Dual`（$p_{\mathrm{zs}}+p_{\mathrm{adapt}}$）退居双前向精度变体；`Tri-View`（含 16 维 `p_stat`）仅保留作完整三视图消融对照；**正式移除 `Tier-Conditioned Platt` 作为独立贡献**（实测在 `PACT-1Pass` 上全局 `Global Platt` 优于分层校准：`frozen200 ECE 0.03063 vs 0.04739`，且 `AURC=0.00610` 严格不劣）。

### 核心研究问题
随着多模型互补采样与基于一致性的动态切换框架（如 `ModelSwitch`, AAAI 2026）的提出，「异构采样 + 自适应扩展」本身已不再构成主要原创性来源。我们聚焦于一个更本质的失效机制：
> **当多个强推理模型在采样早期达成一致时，现有自适应扩展方法（`ESC`、`ASC`、`ModelSwitch`）因同/跨家族错误共识而触发早停（`FC-ESR`）。轻量单前向适配验证信号（`PACT-1Pass`）能否识别并拦截其中「可恢复的错误共识」，同时控制「正确共识误拦截」与端到端延迟代价，在相同选择性风险约束下实现更优的成本–风险权衡（$\min_\pi \mathbb{E}[\mathrm{Cost}_\pi]\;\text{s.t.}\;\mathrm{Risk}_\pi(c) \le \alpha$）？**

---

## 2. Story 三幕结构与三大精炼贡献

### 第一幕：核心瓶颈、错误早停三分归因与域偏移障碍
1. **相关性盲区与错误早停 MECE 三分拆解（WP-11 因果打穿）**：
   - 跨 5 组分布（`Hard-201`、`BeyondAIME-100`、`frozen200`、`GPQA-Diamond`、`DS_GLM_frozen200`），无门控共识早停（`Ungated SC`）中约 **`59.9%–65.6%`** 的错误早停属于 **不可恢复错误**（完整 $K=8$ 候选池全错，`DS×GLM` 上达 `85.6%`），**`24.4%–30.3%`** 属于 **可恢复错误**（前缀全错但后续 $K=8$ 池包含正确答案，`DS×GLM` 上为 `12.1%`），**`7.8%–13.4%`**（`DS×GLM` 上 `2.3%`）属于 **选答错误**（前缀池已含正确答案）。
   - 该三分结构直接解释了 `2×2` 消融的分布规律：高准确率简单集（`frozen200` `Ungated FC-ESR=1.69%`）绝对错误少，主体收益来自验证器加权选答；困难集（`Hard-201 8.28%`, `BeyondAIME-100 9.21%`, `GPQA-Diamond 4.74%`）中约四分之一至三成的错误早停可通过后续扩采挽回，此时验证器早停门控才展现出不可替代的价值。
2. **现成 PRM 域偏移与共识判别力不足（障碍）**：
   - 在真正发生共识的前缀子集（Tier-1 `agree_t1` 与 Tier-2）上，同硬件实跑的开源 **`ReasonFlux-PRM-7B`**（NeurIPS 2025）与 **`ReasonFlux-PRM-1.5B`** 均难以有效区分正确与错误共识：`Hard-201` 上 `Tier-1 Consensus AUROC` 仅为 `0.5830`（`RF_7B_last`）、`0.5145`（`RF_7B_mean`）和 `0.6704`（`RF_1.5B_last`）；`RF_7B_last/mean` 对 `Hard-201` 可恢复错误共识的拦截率仅为 `7.7% / 4.5%`，真实翻盘率为 **`0.0%`**。
3. **验证器信号效用失配（机制洞见）**：`p_stat` 去长度并还原类别先验后将 `frozen200` 单轨迹 `ECE` 从 `0.29658` 降至 `0.04428`，但路由 `AURC` 反从 `0.00568` 恶化至 `0.00781`，说明单轨迹概率校准与下游早停门控效用并不等价。

### 第二幕：`PACT-1Pass` 因果恢复机制与端到端低成本
1. **轻量单前向结果适配（$p_{\mathrm{adapt}}$）**：基于 PRM 仅训 `0.7458%` LoRA 参数（`1-epoch BF16`，约 `\$0.17` 一次性开销；`Llama3.1-8B-PRM` 仅 `0.5196%`），将共识子集 `Tier-1 AUROC` 提升至 `0.7614`（`Hard-201`）、`0.8726`（`BeyondAIME-100`）、`0.8245`（`frozen200`）与 `0.9838`（`DS_GLM_frozen200`）。
2. **门控拦截率、真实翻盘率与正确共识代价（WP-11 实证）**：
   - **`Hard-201`**：`PACT-1Pass` 拦截 **`82.2%`** 的可恢复错误共识，其中 **`19.4%`** 真正翻盘变对，将 `FC-ESR` 从 `8.31%` 腰斩至 `3.65%`；正确共识误拦截率（`TrueConFIR`）为 `16.55%`，门控额外 Token 中 `4.9%` 直接用于翻盘成功、仅 `21.0%` 落在全 8 错不可恢复样本上。
   - **`BeyondAIME-100`**：拦截 **`69.9%`** 可恢复错误共识，真实翻盘率 **`27.2%`**，`TrueConFIR` 低至 **`3.46%`**，`17.7%`** 额外 Token 转化为有效翻盘。
   - **`frozen200` / `DS_GLM_frozen200`**：得益于高 `Tier-1 AUROC`，`TrueConFIR` 仅 **`0.34%` / `1.14%`**（额外开销仅 `510.1 / 35.5 tok/Q`），几乎不误伤简单题。
   - **诚实揭示跨域局限（`GPQA-Diamond`）**：数学训练的 `p_adapt` 在科学推理跨域分布上共识 `Tier-1 AUROC` 降至 `0.6018`，虽然拦截了 `91.5%` 可恢复错误（`17.2%` 翻盘，`FC-ESR` `4.75% -> 0.78%`），但代价是高达 **`79.73%`** 的正确共识误拦截率与 `+39.3k tok/Q` 的额外开销——这解释了为什么非数学跨域中仅靠静态 `Fixed K4 + p_adapt` 或重校准后才能进一步压缩成本。
3. **端到端总延迟与总美元成本分解（WP-12）**：依托 `frozen200` / `GPQA-Diamond` 轨迹真实 `latency_s` 与 RTX 4080 SUPER 同卡验证耗时，**`PACT-1Pass` 的验证器 GPU 延迟仅占端到端并行关键路径总耗时（`244.23–463.99s/query`）的 `0.14%–0.18%`**，折算 GPU 费用仅 **`\$0.0330–\$0.0796 / 1k queries`**（端到端总成本 `\$20.77–\$40.56 / 1k` 的 **`<0.20%`**）。

### 第三幕：三项核心贡献（最终定稿）
1. **错误早停三元因果机理**：首次将多模型自适应扩展的早停错误拆解为「选答 / 可恢复 / 不可恢复」三类，定量刻画截获翻盘率、正确共识误拦截率、额外 Token 守恒分摊及共识子集判别力与单轨校准的分离规律。
2. **极简单前向框架 `PACT-1Pass`**：仅以单次 `1-epoch` LoRA 前向 + 截断过滤加权 `TPCS` + 全局 `Global Platt` 实现因果门控与风险排序（相比双前向变体 GPU 耗时减半，端到端延迟占比 `< 0.2%`）。
3. **完整公平 `Cost-at-Matched-Risk` 前沿与双向赋能**：在同一前沿下系统对照忠实加权 `ModelSwitch（W_α·W_β）`、`ModelSwitch+p_adapt（VoteOnly / GateVote）`、`Fixed K4/K8 + p_adapt/Dual/Tri`、`B_NoGate_VerVote`、`ESC`/`ASC`/`CISC`/`Jury` 与全阈值扫描的 `ReasonFlux-PRM-1.5B/7B`，证明 `PACT-1Pass` 在高难分布及严风险约束下处于最小成本前沿，且验证门控可即插即用改善逆序 `ModelSwitch` 的 `FC-ESR`。

---

## 3. 核心主张与精确降调边界表（Claim–Evidence & Scope）

| 主张维度 | 核心实测证据（`100` 排列 × `2000` 簇 Bootstrap） | 诚实边界与精确降调表述 |
| :--- | :--- | :--- |
| **高难分布严风险前沿（`Hard-201`, Acc ≥ 0.85）** | 在 `Risk@80% ≤ 0.060` 与 `≤ 0.065` 下，**`PACT-1Pass`（`t0.3`: `71,972.5 tok`, `\$36.07/1k`, `Acc=0.8536`, `Risk@80%=0.05994`）是全场最小成本可行方案**（`MS_Vote_DS2Q38_k4+4` 需 `81,488.7 tok / \$40.86/1k`，`Fixed_K8_p_adapt` 需 `137,455.5 tok / \$68.92/1k`；`ESC`/`ASC`/`MS_Weighted`/`RF-1.5B`/`RF-7B`/`B_NoGate_VerVote` 全部**不可行**）。`PACT_1Pass_t0.5` 显著击败 `MS_Vote_Q38toDS_k2+4`（`Risk@80% -1.97pp, p=0.0045`）、`MS_Weighted`（`Risk@80% -3.87~-6.05pp, p<0.001`）与 `B_NoGate`（`AURC -0.00216, p<0.001`）。 | 当 `Risk@80%` 放宽至 `≤ 0.075` 时，`B_NoGate_VerVote_p_adapt`（`61.7k tok`, `Risk@80%=0.06621`）与 `PACT_Dual`（`63.9k tok`, `Risk@80%=0.07460`）Token 更低，但无法满足 `≤ 0.065` 约束。 |
| **对抗忠实 `ModelSwitch`（$W_\alpha \cdot W_\beta$）及其顺序敏感性** | 纯加权 `MS_Weighted` 在 `Hard-201` 全部预算不可行；在 `GPQA-Diamond` 顺序选 `DS→Q38` 时 `MS_Vote` `Risk@80%=0.04614`（`FC-ESR=4.08%`），接入 `p_adapt` 门控（`MS_Gate`）将 `FC-ESR` 压至 `0.56%` 并降至 `Risk@80%=0.03165`。 | **正面界定**：在 `frozen200`（`Risk@80% ≤ 0.010`）与 `GPQA-Diamond`（`≤ 0.035`）上，若**事先已知强→弱排序（`Q38→DS`）**，`MS_Vote(k2+2)+p_adapt` 仅需 `31,980 / 34,323 tok`（`\$16.02 / \$17.19 / 1k`），生成费用低于 `PACT-1Pass`；但在 `Hard-201` 仍不可行且排序反转即失守。 |
| **同硬件全阈值扫描 `ReasonFlux-PRM-1.5B & 7B`** | `RTX 4080 SUPER`: 仅将 `RF` 自身扫 $\tau \in \{0.3..0.7\}$，`RF_7B_last/mean` 在 `Hard-201` 对全部风险目标（至 `0.085`）均**不可行**，`PACT_1Pass_t0.5` 显著压低 `Risk@80%`（`vs RF_7B_last -2.49pp p=0.0125`; `vs RF_7B_mean -2.58pp p=0.0165`）。 | 在 `frozen200` 固定 4 轨池中，`Fixed_K4_RF7B_mean`（`41,746.3 tok, 160.62s, Acc=0.9476`）达到 `Risk@80%=0.00000`，`RF_7B_mean_t0.3` 达到 `Risk@80%=0.00631`，说明 `RF_7B_mean` 在常规数学简单池上排序表现强，但跨域迁移到高难长链时严重退化。 |
| **简单/高正确分布与预注册真盲测（`WP-14`）** | **`BlindDeepMath-100`**（`100` 题 × `8` 轨，`100%` 异源 `DeepMath-103K`，零调参，RTX 4080 SUPER BF16）：`p_adapt` `Trace AUROC=0.8313 / ECE=0.07069` 位列 6 路第一（显著领先 `p_zs 0.6574` 与 `RF_7B_mean 0.6406`）；`PACT_1Pass_t0.5`（`Acc=75.32%, AURC=0.05307, E-AURC=0.01849, Risk@80%=10.67%, FC-ESR=4.54%`）在 `AURC` 与 `E-AURC` 上均显著击败 `ESC_W2`（`-0.04613 / -0.03858, p<0.001`）、`A_Ungated_SC`（`p<0.001`）、`MS_Weighted_k2+4`（`-0.08608 / -0.08017, p<0.001`）与 `RF_7B_mean_t0.5`（`ΔAURC=-0.01940 p=0.0065, ΔE-AURC=-0.02255 p<0.001`）；锁定 Hard-201 Platt 将题级 ECE 从 `0.17944 -> 0.11369`。伴随高天花板防污染附表 **`Blind2026-90`**（`90` 题 `98.89%` 饱和）上 `p_adapt` `Trace AUROC=0.8625` 仍居第一且 `Risk@80%=0.00%`。 | **正面界定**：在 `BlindDeepMath-100`（`DS 67.0% / Q38 73.75%`, 混合可解 `27/100`）上，`Fixed_Hetero_K4_p_adapt`（`35.2k tok, $17.655/1k, 144.5s, Risk@80%=10.57%, AURC=0.04988`）因 `K=4` 已近饱和且避免了 `Tier-3` 扩采开销，在 `Risk@80%<=0.120` 成本线上优于自适应 `PACT_1Pass_t0.5`（`50.2k tok`, `ΔAURC=+0.00318 p=0.1614`）；对比 `B_NoGate_VerVote`，门控仍显著压低 `E-AURC`（`-0.00191 p=0.0255`）并把 `FC-ESR` 从 `7.50%` 压至 `4.54%`（`rec_intercept=21.9%, true_flip=2.3%`）。极端高难（`Hard-201`）依赖自适应扩采突破风险阈值，而中难分布上 `Fixed_K4+p_adapt` 即可主导 Pareto 成本线。 |
