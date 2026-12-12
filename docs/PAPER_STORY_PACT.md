# Certified PACT · 论文核心 Story 与 Claim–Evidence 蓝图（v2 定稿）

**文档定位**：现行论文核心叙事与顶会投稿定位唯一真源（供 Abstract / Introduction / Method / Experiments / Limitations 对齐）  
**版本**：`Certified PACT`（Coupled Risk-Certified Sequential Test-Time Scaling · Stage 0–1 / P0 / P1 / Tier A 全套闭环定稿，2026-12-11）  
**配套方法与证明真源**：[METHOD_ALIGNMENT_PACT.md](METHOD_ALIGNMENT_PACT.md)  
**实证报告真源**：[`PACT_STAGE0_REDTEAM_REPORT.md`](../results/pact_stage0_redteam/PACT_STAGE0_REDTEAM_REPORT.md) · [`PACT_STAGE1_PROBES_REPORT.md`](../results/pact_stage1_probes/PACT_STAGE1_PROBES_REPORT.md) · [`PACT_P0_FRONTIER_REPORT.md`](../results/pact_p0_frontier/PACT_P0_FRONTIER_REPORT.md) · [`PACT_P1_BLIND120_REPORT.md`](../results/pact_p1_blind120/PACT_P1_BLIND120_REPORT.md) · [`PACT_TIERA_STRESS_REPORT.md`](../results/pact_tierA_stress/PACT_TIERA_STRESS_REPORT.md)

---

## 1. 论文标题、研究范式跃迁与核心问题

### 核心标题
- **主选**：**Certified PACT: Risk-Certified Sequential Test-Time Scaling via Coupled Calibration, Sample-Size Shrinkage, and Exact Futility Pruning**
- **副选**：**Coupled Risk-Certified Sequential Test-Time Scaling Across Heterogeneous Reasoning Models**

### 核心研究问题与范式升级
早期异构推理路由工作主要聚焦「能否发现错误共识并继续扩采」。我们在按顶会最严口径（同分布 Learn-then-Test 风险认证 × 单调上凹包络等成本对比）对静态门控方案进行红队压测后，发现了一个更根本、此前被忽视的统计学瓶颈：
> **在有限样本风险认证（LTT）约束下，为何将现有早停门控直接接入风险认证往往不如固定预算策略（如 `RISC`），我们如何通过耦合校准、跨层级样本量收缩与精确代数无用剪枝，在严格维持有限样本风险受控与逐样本决策等价的前提下，在相同风险与相同生成成本下系统性超越所有固定预算策略的上凹包络？**

---

## 2. 三幕叙事结构与三大核心贡献

### 第一幕：诊断与瓶颈发现——为什么简单自适应早停在 LTT 下会失守？（Stage 0 + Stage 1 实证）
1. **红队证伪静态解耦门控（[PACT_STAGE0_REDTEAM_REPORT.md](../results/pact_stage0_redteam/PACT_STAGE0_REDTEAM_REPORT.md)）**：
   - 将旧版解耦静态门控 `PACT-1Pass`（`t=0.50`）与 `RISC`（EMNLP 2026）做 50/50 题组隔离 LTT 同台对比：不仅实证匹配风险胜场为 `0/7`（`BlindDeepMath-100@0.10 ΔCov=-0.5pp, p=0.8861`），在 LTT 认证下反而在 `Hard-201@0.10` 落后 `RISC_Add_K4` **`-9.6pp`**、`frozen200@0.10` 落后 **`-22.9pp`**、`GPQA-Diamond@0.10` 落后 **`-9.4pp`**（均 `p<0.001`）。
   - 同时对 `Stop-Loss` 扩展执行 5-Seed 同预算随机控制全方差检验：`sig_wins=0/7`，确认将其从主方法彻底退役。
   - 对错误早停的 MECE 三分拆解与 Scaling 相图表明：不同数据集处于截然不同的 `K4→K8` 净收益相区（`BeyondAIME-100 +3.08pp`、`Hard-201 +1.96pp` vs `BlindDeepMath-100 -0.22pp`，跨集 Spearman $\rho=-0.6071$），固定不看全局认证阈值的本地启发式早停无法适配不同风险目标 $\alpha$。
2. **两大根因与机理揭示（Stage 1 + Proposition 3）**：
   - **根因 A（解耦错位）**：固定前向停采门控对目标风险 $\alpha$ 盲目，紧约束下留不住可挽回样本，松约束下浪费后续算力。
   - **根因 B（跨层级异方差尾部污染）**：直接把同一阈值 $\tau_\alpha$ 耦合进各层级而不加收缩（`m=0.0`），会允许高方差的 $K=2$ 小样本前缀以高分挤占得分最高尾部（例如 `m=0.0` 时 `frozen200@0.10` 仅 `65.5%`、`GPQA@0.10` 仅 `22.4%`、`BlindOmniCert@0.30` 骤降至 `14.8%`），少量 $K=2$ 错误共识样本直接把 Clopper-Pearson 上界拉爆。

### 第二幕：`Certified PACT`——耦合认证 × 样本量收缩 × 精确代数无用剪枝
我们提出 **score-agnostic** 的耦合风险认证序贯扩展框架 `Certified PACT`，仅基于 `Hard-201` 无泄漏锁定单一默认实例 `CertPACT_Tri248_m1.0`（`2→4→8`, $m=1.0$），核心由三件套构成：
1. **耦合早停与风险认证**：以 LTT 单一全局风险阈值 $\tau_\alpha$ 同步控制各层接受与全局拒答决策，消除解耦门控错位；
2. **跨层级样本量收缩（Sample-Size Shrinkage, $\tilde{s}_K(m) = \frac{K}{K+m} s_K$）**：对小样本前缀施加系统性上界压缩（$m=1.0$ 时 $K=2/4/8$ 上界严格阶梯分离为 `0.667 / 0.800 / 0.889`），隔离低证据早停对高分尾部的污染，并在宽超参平台 $m \in [0.25, 1.0]$ 上稳健有效；
3. **精确代数无用剪枝（Exact Algebraic Futility Pruning）**：对任意分数上界函数（包括乘性 `TPCS` 与加法 `RISC_Add`），在前缀层实时计算所有未来可达层能达到的闭式精确上界 $\mathrm{UB}_t(m)$；当 $\mathrm{UB}_t(m) < \tau_\alpha - 10^{-12}$ 时立即早停拒答。
   - **严格理论证明**：Proposition 1–3 严格证明剪枝前后的逐样本决策恒等、有限样本 LTT 风险保证严格保持，并导出 Clopper-Pearson 零错可行下界 $\alpha_{\min}(n_{\mathrm{cal}},\delta,M) = 1 - (\delta/M)^{1/n_{\mathrm{cal}}}$。
   - **零偏差实证**：在 P0 / P1 / Tier A 跨数据集、跨拓扑（`2→8`/`2→4→8`/`2→4→6→8`）与跨 5 类验证器的全部 **`90` 项正式审计中，掩码失配数全部为 `0`（`ViolationRate = 0.0000%`）**，同时免去 **`17.5%–89.9%`**（`-6.3k ~ -87.2k tok/题`）的无效扩采开销。

### 第三幕：全维度顶会级实证矩阵（10 集对比 × 正交 DiD × 验证器无关性 × 在线 L4 闭环）
1. **全线击败固定预算风险认证上凹包络（P0 8 集 + P1 `BlindOmniCert-120` + 合并盲测 `BlindMath-220`）**：
   - 在与同验证器 `RISC_Add` / `RISC_TPCS`（$K \in \{2,4,6,8\}$）单调上凹包络的**严格等风险、等 Token 成本**比较中，`CertPACT_Tri248_m1.0` 在全部活跃区间实现显著领先（均 $p<0.001$ 除非另注）：`Hard-201@0.10` **`+9.58pp`**（`@0.15 +4.46pp, @0.20 +4.48pp`）、`BeyondAIME-100@0.20` **`+10.18pp`**（`@0.15 +4.92pp`）、`BlindDeepMath-100@0.20` **`+5.94pp`**、`frozen200@0.10` **`+12.85pp`**、`DS_GLM_frozen200@0.15` **`+8.09pp`**、`fresh2025@0.20` **`+1.74pp`**（`p=0.0315`）、`GPQA-Diamond@0.10` **`+2.44pp`**、`Blind2026-90@0.15` **`+6.41pp`**；
   - 在严格四重去重、零重叠的全新独立盲测 **`BlindOmniCert-120`**（`120` 题，3 档难度×40 题，风险控制率均 `100%`）活跃区间 $\alpha=0.30/0.35/0.40$ 下，分别领先 `RISC_Add_Hull` **`+18.24pp` / `+16.45pp` / `+5.82pp`**（`p < 0.001`），剪枝省去 `-65.8k / -45.7k / -26.1k tok`。
   - 合并独立盲测 **`BlindMath-220`**（`220` 题、`0` 题干重叠、$n_{\mathrm{cal}}=110$）：`@0.25` 下 `CertRISCAdd_Tri248_m1.0` 覆盖 `43.0%` 领先 `RISC_Add_Hull` **`+11.54pp`**；`@0.30 / @0.35` 下 `CertPACT_Tri248_m1.0` 覆盖 `74.7% / 88.5%` 领先 **`+7.45pp / +5.74pp`**（均 $p<0.001$）。
2. **正交 2×2/2×3 消融与超加性交互效应（DiD）**：
   - 相比仅加收缩的固定策略（`0.0pp` 增量）与解耦早停，耦合策略与收缩 $m=1.0$ 产生了高度显著的超加性交互增益：`Hard-201@0.10` **`+13.62pp`**、`BeyondAIME-100@0.15` **`+8.24pp`**、`frozen200@0.10` **`+20.26pp`**、`GPQA-Diamond@0.10` **`+16.85pp`**、`BlindOmniCert-120@0.30/0.35/0.40` **`+27.13pp / +26.38pp / +19.13pp`**（全部 $p<0.001$）。
3. **跨验证器普适性与 Score-Agnostic 双实例化（Tier A A1 + A2）**：
   - **4 组零自训/跨骨干外部验证器全面成立**：零样本 `Qwen2.5-Math-PRM-7B`（`p_zs`，8/8 集显著胜出，最高 `Blind2026-90@0.15 +20.37pp`、`Hard-201@0.15 +13.06pp / DiD +42.92pp`）、开源 `ReasonFlux-PRM-7B`（5 集全胜，`Hard-201@0.15 +9.60pp`、`BlindDeepMath@0.20 +44.31pp / DiD +53.14pp`）、轻量 `ReasonFlux-PRM-1.5B`（3 集显著胜出）与跨骨干 `Llama-3.1-8B-PRM`（零样本 `+5.27pp` / 适配 `+4.01pp`, `p<0.001`）。
   - **Score-Agnostic 互补规律**：`CertRISCAdd_Tri248_m1.0` 在全 9 集同样击败固定 `RISC_Add_Hull`（`Hard-201@0.10 +12.54pp`, `GPQA@0.10 +6.49pp`, `BlindOmniCert@0.35 +19.70pp`），且在域外科学题 `GPQA@0.10/0.15` 反超 `CertPACT`（`+26.40pp / +5.56pp`）；而 `CertPACT`（`TPCS`）在高难数学与长链加权选答（如 `BeyondAIME@0.15 +23.42pp`、`DS_GLM@0.15 +2.56pp`）显著占优。
4. **超越 `VecCISC` 与真实在线 API + L4 BF16 闭环**：
   - **vs `VecCISC`（ACL 2026）**：在全部 9 集活跃区大幅击败 4 种 `VecCISC` 聚簇变体的等生成成本凹包络（如高难集领先 `+12.6pp ~ +35.4pp`, `p<0.001`），同时诚实分离 PRM 调用次数权衡（`VecCISC_K8` `1.10–2.42` 次 vs `CertPACT` `2.14–5.53` 次）。
   - **真实在线系统闭环（P1-2）**：在独立 `Colab NVIDIA L4 BF16` PRM 服务与真实 `DeepSeek + Qwen3.8` 并发 API 上完成 `60` 题完整序贯在线运行（实测覆盖 `61.7%`、风险 `16.22%`、平均 `K=4.10`、`87,827 tok`，实时代数剪枝触发 `13/60` 题；L4 PRM 纯 GPU 计算仅 `1.642s`、HTTP 含网络仅 `4.839s` 占端到端 `637.93s` 墙钟的 **`0.8%`**）；同题 `30` 题在线 `Fixed-K4` 对照验证离线并行关键路径延迟模型误差 **`< 0.8%`**（`277.33s vs 275.23s`），并测得单题交互串行延迟与节省 Token（`-18.5%`, 正确率/覆盖提升）之间的系统权衡。

---

## 3. 核心主张–证据与诚实边界对照表（Claim–Evidence & Honest Limitations）

| 主张维度 | 核心量化证据（严格来自 P0 / P1 / Tier A / Stage 0） | 诚实边界与审慎表述 |
| :--- | :--- | :--- |
| **1. 等风险 × 等成本超越 `RISC` 上凹包络** | P0 8 集 + P1 `BlindOmniCert-120` + `BlindMath-220` 活跃区稳定击败 `RISC_Add` / `RISC_TPCS` 凹包络：`+2.44pp ~ +19.70pp`（均 `p < 0.001` 或 `≤ 0.0315`）；`VecCISC` 对照领先 `+12.6pp ~ +35.4pp`。 | ① 与 `VecCISC` 对照按“生成 Token”等成本；若仅比 PRM 前向次数，`VecCISC_K8`（`1.10–2.42` 次）更少，但牺牲了大额 LTT 覆盖率。<br>② `Hard-201` 选型锁定，风险控制指 LTT 有限样本概率认证（$\delta=0.10$）。 |
| **2. 耦合 × 收缩的超加性交互（DiD）** | 固定策略收缩增量恒 `0`；无收缩 `m=0.0` 跨集尾部塌缩（`14.8%–65.5%`）；两者耦合在 6 个活跃代表场景产生 `+8.24pp ~ +53.14pp`（`p<0.001`）超加性交互效应；$m \in [0.25, 1.0]$ 呈宽稳定平台。 | ① 当分布极易饱和或错误率为 0 时（如 `Blind2026-90` `@0.15`），无收缩与收缩均逼近 `100%` 覆盖，交互项接近 `0`。<br>② 极弱 1.5B PRM（`RF_1.5B_last`）在极紧约束 `Hard-201@0.15` 下会因误放错题导致 `CertPACT` 退化（`-10.13pp`），此时未加权多数更抗噪的 `CertRISCAdd` 仍保住 `+4.85pp`。 |
| **3. 精确代数无用剪枝（0% 失配）** | Proposition 1 理论证明；90/90 跨集/跨拓扑/跨验证器正式审计 `acc/corr` 失配全部为 `0`（`0.0000%`），节省 `17.5%–89.9%`（`-6.3k ~ -87.2k tok`）；`10,000` 次对抗试炼 `max(actual−ub)=0.000e+00`。 | ① 前提是验证器打分落在有界区间 `[0, 1]`（已做防御性裁剪）且聚类满足前缀单调不变性。<br>② 剪枝本身不改变正确率上限，它把“注定不可认证题”提前释放以节省计算预算。 |
| **4. 独立盲测与验证器/协议泛化** | 4 类非自训/跨骨干验证器（`p_zs` 8 集、`RF-7B` 5 集、`RF-1.5B` 3 集、`Llama3.1-8B-PRM`）全部显著胜出；`BlindOmniCert-120` 零重叠复现 `+18.24pp / +16.45pp`；`n_cal` 曲线实证复现 Clopper-Pearson 理论下界。 | **LTT 可交换性边界（重要）**：跨难度零校准迁移（`Hard-201 → BlindOmniCert-120`）因目标基础错误率远高于校准集，控制率降至 `0%`；同时受 Proposition 2 下界约束，当 $n_{\mathrm{cal}}=60$ 且池错率 `~32.5%` 时活跃区后移至 $\alpha \ge 0.30$（增大样本至 $n=250\text{–}300$ 或纳入中难/高可解样本可拉回 $\alpha \in [0.15, 0.20]$）。 |
| **5. 真实在线 API + L4 闭环** | 60 题真在线运行完整跑通，PRM HTTP 开销占 `0.8%`（GPU `1.64s`），在线 `Fixed-K4` 实测延迟与离线模型仅差 `0.8%`（`277.33s vs 275.23s`），总 Token 相比 `Fixed-K4` 省 `18.5%`（`61.8k vs 75.8k`）。 | **交互单题延迟 vs 批处理吞吐权衡**：由于 `2→4→8` 存在最多 3 轮串行等待，在线单题均值墙钟慢于一次性并发 `Fixed-K4`（`481.56s vs 277.33s`, `1.74×`）；多轮拓扑 `2→8 / 2→4→8 / 2→4→6→8` 提供延迟–成本帕累托调节，且批处理队列总吞吐增益有待固定并发槽基准实测（B3）。 |
