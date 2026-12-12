# PACT · 论文核心 Story 与 Claim–Evidence 蓝图（v3 · Best Paper 冲刺定稿）

**文档定位**：现行论文顶会投稿叙事、科学主张与审定量化证据唯一真源（供 Abstract / Introduction / Method / Experiments / Limitations 严格对齐）  
**版本**：`PACT v3`（Prefix-Adaptive Certified Test-Time Scaling · 全部 P0 统计修复 + E1–E3 解剖刀机理闭环，2026-12-12）  
**配套理论与算法规格真源**：[METHOD_ALIGNMENT_PACT.md](METHOD_ALIGNMENT_PACT.md)  
**全部审定实证报告真源**（均基于修正单调上凹包络 + 免费拒答锚点 `(0,0)` + 严格数据无关 `Fixed40` 网格 + 增量前缀顺序重算）：  
[`PACT_P0_FRONTIER_REPORT.md`](../results/pact_p0_frontier/PACT_P0_FRONTIER_REPORT.md) · [`PACT_P1_BLIND120_REPORT.md`](../results/pact_p1_blind120/PACT_P1_BLIND120_REPORT.md) · [`PACT_B1_BLIND260_REPORT.md`](../results/pact_b1_blind260/PACT_B1_BLIND260_REPORT.md) · [`PACT_TIERA_STRESS_REPORT.md`](../results/pact_tierA_stress/PACT_TIERA_STRESS_REPORT.md) · [`PACT_AB_REFINEMENT_REPORT.md`](../results/pact_ab_refinement/PACT_AB_REFINEMENT_REPORT.md) · [`PACT_MECHANISM_SUITE_REPORT.md`](../results/pact_mechanism_suite/PACT_MECHANISM_SUITE_REPORT.md)

---

## 1. 论文标题、文献锚点与核心研究范式

### 核心标题（脱离狭窄的异构路由绑定，直指通用自适应推理计算分配）
- **主选**：***Escalate When Necessary, Prune When Futile: Risk-Controlled Adaptive Test-Time Scaling for LLM Reasoning***
- **副选（保留品牌缩写）**：***PACT: Risk-Controlled Adaptive Test-Time Scaling via Pessimistic Shrinkage and Exact Futility Pruning***

### 文献定位与核心问题（精准站上 EMNLP 2026 `RISC` 肩膀）
EMNLP 2026 *Agreement Is Not Truth*（`RISC`）已系统证明自洽共识不等于正确性（Consistent-but-Wrong, CBW），并结合验证器与 Learn-then-Test（LTT）给出了**固定采样预算 $K$** 下的有限样本风险控制方案。然而在长链推理（Long-CoT）时代，生成每条候选轨迹本身代价高昂。本论文直面 `RISC` 之后的下一个根本问题：
> **当采样本身成本高昂时，如何在严格维持有限样本选择性风险控制的前提下，跨采样规模自适应地决定为每道题分配多少生成算力，并把事后拒答转化为事前零损的计算剪枝？**

---

## 2. 四幕 Best Paper 级叙事结构与核心贡献

### 第一幕：悖论与两难——为什么将自适应采样接入有限样本风险认证如此反直觉？（诊断与机理发现）
我们在单模型同构（$1\to 2\to 4$）与跨家族异构（$2\to 4\to 8$）双设定下，首次揭示了风险受控自适应采样的**三重统计陷阱**：
1. **解耦早停错位（Decoupled Mismatch）**：固定前向门控（如 `t=0.50` 后接 LTT）对风险目标 $\alpha$ 盲目，在紧风险档下系统性输给固定预算 `RISC`；
2. **跨采样规模异方差尾部污染悖论（Cross-Scale Tail Contamination Paradox，E2a 铁证）**：将小 $K$ 早停层与大 $K$ 层直接耦合到同一共享阈值（$m=0$）会引发灾难性覆盖率塌缩（单模型同构下最高暴跌 **`-78.88pp`**，异构下暴跌 **`-28pp`**）。显微解剖揭示其根因：小 $K$ 层高分尾的错误共识率远高于大 $K$ 层（例如同构 `Hard-201_Q38` $K=1: 6.08\%$ vs $K=4: 2.44\%$；`BlindOmniCert-260_DS` $K=1: 19.89\%$ vs $K=4: 9.46\%$），导致 $m=0$ 时最高分尾中 **`73%–100%`** 的错误全部来自最低层早停，直接把 Clopper-Pearson 上界推过 $\alpha$；
3. **自由分层阈值的多重检验维数灾难（DoF Explosion，Theorem 2 + E1 铁证）**：直觉上“为每层单独学习阈值 $(\tau_1,\dots,\tau_L)$”会把 LTT 假设空间从 $M$ 指数放大到 $M^L$（即便加单调约束 $\tau_1 \ge \dots \ge \tau_L$ 仍达 $M=220$），令零错可行下界恶化 $O(L)$ 倍；两阶段数据拆分学偏移则因损失校准样本量同样触底。在 E1 正面对决中，自由 3-DoF 阈值（`Mono_Grid10`）与拆分学偏移（`SplitCal_Off`）在紧风险档普遍崩塌至 `0%–16%`！

### 第二幕：极简解与普适理论——`PACT` 通用框架（Simplicity as a Statistical Necessity）
我们提出完全 **score-agnostic、model-agnostic、verifier-agnostic** 的风险受控序贯缩放框架 `PACT[Φ]`，仅由两大极简理论支柱构成：
1. **1-DoF 悲观伪计数收缩（Pessimistic Pseudo-Count Shrinkage, $\tilde{s}_K(m) = \frac{K}{K+m}s_K$）**：
   - 严格对应含 $m$ 条虚拟反证的 $\mathrm{Beta}(0, m)$ 悲观先验后验均值；
   - 以 **零额外假设自由度（保持 $M=40$ 固定网格）** 将小 $K$ 层上界严格隔离于大 $K$ 之下（$m=1$ 时 $K=1/2/4/8$ 上界为 `0.50/0.67/0.80/0.89`），将最高尾 T1 错误占比从 **`73%–100%` 直接清零至 `0%`**；
   - **E1 正面交锋压倒性胜出**：相对带单调先验最强独立分层阈值 `Mono_Grid10` 胜出 **`+11.7pp ~ +85.5pp`**（`Hard-201@0.10 +49.40pp`, `frozen200@0.10 +85.46pp`, `GPQA@0.10 +67.77pp`, `Homo-Hard201-Q38@0.10 +59.69pp`, `Homo-frozen200-Q38@0.10 +70.60pp`, `Homo-Blind260-Q38@0.20 +34.81pp`，均 `p < 0.001`），且全面领先 `SplitCal_Off`（`+8.7pp ~ +86.4pp`）与另一 1-DoF 基线加法惩罚 `Add_SqrtK`（最高 `+35.0pp`）。
2. **普适精确代数无用剪枝定理（Theorem 1 & Corollaries 1a–1c）**：
   - 对任意有界单调共识泛函 $\Phi \in [0, 1]$，只要未来可达最乐观上界 $\mathrm{UB}_t < \hat{\tau}_\alpha$ 即提前停止并拒答，严格保证**逐样本路径恒等**与**零统计效度损失**，把传统“事后拒答”转变为“事前无损算力释放”；
   - 同时提供零聚类假设的 **Assumption-Free `Strict`** 推论、增量代表元聚类保证的 **`Cluster`** 推论（Lemma 1）与 **`RISC-Add`** 精确闭式推论；
   - **全仓 172/172 正式审计零失配**（横跨 11 数据配置 × 5 验证器 × 4 拓扑 × 同构/异构 × `Cluster`/`Strict`/`CertRISCAdd`/联合选参，全部 `acc=0, corr=0`, `ViolationRate = 0.0000%`），免去 **`17%–87%`** 无效扩采开销，且零假设 `Strict` 剪枝率紧贴 `Cluster`（如 `Hard-201: 47.8% vs 48.0%`, `BlindOmniCert-260: 36.8% vs 39.5%`）。
3. **选择性风险 FST 冷启动陷阱诊断与无泄漏修复（Remark 3 + A1 实证）**：
   - 首次揭示无跳空 High-to-Low FST 在选择性风险下因高尾小样本 $n_{\mathrm{acc}}$ 触发 `40/40` 全盘 `0.0%` 崩塌；给出严格无窥探的 `Split_FST_Fixed40`（25% pilot 定序 + 75% 独立 test 无跳空 FST），在 `Bonf_Fixed40` 不可行的极紧风险档（如 `BeyondAIME@0.10/0.12: 77.2%/78.9%`, `frozen200@0.08: 96.1%`, `BlindOmniCert-260@0.12/0.15: 53.8%/70.5%`）以 `99%–100%` 风险控率解锁高覆盖（主协议仍坚守最稳健的 `Bonf_Fixed40`）。

### 第三幕：四大正交实证支柱（严格修正真上凹包络 + 同评分器 Apples-to-Apples + 双主指标）

1. **支柱 1 · 通用性前置——单模型同构（B2, $1\to 2\to 4$）与跨家族异构双轨成立**：
   - **同构单模型（DS-only & Q38-only，4 集 × 2 独立模型）**：`m1 − m0` 收缩增益最高达 **`+78.88pp`**（`frozen200-Q38@0.10`）与 **`+70.49pp`**（`BlindOmniCert-260-DS@0.25`）。在**同评分器 `CertRISCAdd_Homo` vs `Homo_RISC_Add_Hull`** 对比中跨 4 集 2 模型活跃区间几乎全胜，同时提供大幅等覆盖率算力节省：`Hard-201 (DS/Q38)` **`+2.83pp (+28.6% tok)` / `+4.96 ~ +6.59pp (+13%–39% tok)`**、`frozen200 (DS/Q38)` **`+1.29 ~ +1.97pp (+27%–57% tok)` / `+7.34 ~ +11.08pp (+37% tok / >maxK)`**、`GPQA (DS/Q38)` **`+2.73 ~ +9.41pp (+56% tok / >maxK)` / `+3.33 ~ +9.64pp (+5%–48% tok)`**、`BlindOmniCert-260 (DS/Q38)` **`+10.31pp (>maxK)` / `+3.80 ~ +16.43pp (+8%–32% tok)`**（均 `p ≤ 0.0145`）。
   - **跨家族异构（DS+Qwen & DS+GLM，主 8 集活跃区）**：
     - `PACT248[TPCS]` vs `Fixed-Hull[TPCS]`：`Hard-201@0.10/0.15/0.20` **`+4.91pp (+26.9% tok) / +1.62pp (+20.7% tok) / +3.13pp (+29.0% tok)`**（`Tri2468` 更达 **`+9.21pp / +2.60pp / +3.44pp`**）；`BeyondAIME@0.20` **`+2.91pp (>maxK)`**；`BlindDeepMath@0.20` **`+1.60pp (+8.6% tok)`**（`Tri2468 +7.53pp`）；`frozen200@0.15` **`+0.77pp (+24.1% tok)`**（`Tri2468@0.10 +4.88pp`）；`DS_GLM@0.08/0.15/0.20` **`+2.47pp (>maxK) / +1.90pp (+50.6% tok) / +1.52pp (+51.7% tok)`**；`Blind2026-90@0.15` **`+3.94pp (+40.4% tok)`**（均 `p ≤ 0.0095`）。
     - `PACT248[RISC-Add]` vs `Fixed-Hull[RISC-Add]`：`Hard-201@0.10/0.15/0.20` **`+10.69pp (>maxK) / +4.09pp (>maxK) / +2.17pp (+25.5% tok)`**；`BlindDeepMath@0.20` **`+3.86pp (>maxK)`**；`frozen200@0.10/0.15` **`+1.93pp (>maxK) / +2.58pp (+30.3% tok)`**；`DS_GLM@0.15/0.20` **`+1.80pp (+41.1% tok) / +1.53pp (+51.7% tok)`**；`Blind2026-90@0.15` **`+4.93pp (+50.2% tok)`**；`GPQA@0.20` **`+0.66pp (+29.9% tok)`**（`@0.10–0.15` 持平前沿，彻底揭示域外 `TPCS` 退化源于评分函数而非序贯框架）。
   - **vs `VecCISC`（ACL 2026）**：在修正真凸包下，活跃区大幅击败 4 类 `VecCISC` 聚簇代表前沿（如 `Hard-201@0.10 +18.6~+31.6pp`, `BeyondAIME@0.20 +8.0~+34.7pp`, `GPQA@0.10 +41.6~+42.2pp`, `BlindOmniCert-120@0.35 +15.5~+27.1pp`，`p < 0.001`），同时透明报告 PRM 调用次数权衡。

2. **支柱 2 · 验证器无关性与评分函数适用相图（Tier A）**：
   - **4 类零自训/跨骨干外部 PRM 全线成立（同评分器修正真包络对比）**：
     - 零样本 `Qwen2.5-Math-PRM-7B (p_zs)`：`Hard-201@0.15/0.30` `CertRA +7.27pp (+19.7% tok)` / `PACT +5.91pp (+49.2% tok)`、`BeyondAIME@0.30 +8.41pp (>maxK)`、`frozen200@0.10` `CertRA +6.00pp (>maxK)`、`GPQA@0.15` `PACT +4.39pp (+22.0% tok)` & `CertRA +6.37pp (+27.6% tok)`、`Blind2026-90@0.15` **`+29.27 / +29.59pp (+40%–60% tok)`**；
     - `ReasonFlux-PRM-7B`：`Hard-201@0.20 +6.84pp (+51.8% tok)`、`BeyondAIME@0.30 +9.16pp (>maxK)`、`BlindDeepMath@0.20` **`+27.61pp (>maxK)` / `CertRA +26.26pp (+53.0% tok)`**、`Blind2026-90@0.15 +4.99pp (+40.4% tok)`；
     - 轻量弱验证器 `ReasonFlux-PRM-1.5B`：未加权多数抗噪的 `CertRISCAdd` 表现显著稳健于 `TPCS`（`Hard-201@0.20/0.30 +1.18/+1.59pp (+33.8% tok)`, `BeyondAIME@0.30 +5.83pp (+46.9% tok)`, `BlindDeepMath@0.20 +4.80pp (>maxK)`, `frozen200@0.10/0.15 +1.99/+1.54pp (+47.3% tok)`）；
     - 跨骨干 `Llama-3.1-8B-PRM`（零样本 / 适配）：`@0.15` **`+3.79pp (+39.6% tok)` / `+0.85pp (+24.4% tok)`**，`CertRA` **`+2.97pp (+33.4% tok)` / `+1.19pp (+35.2% tok)`**（均 `p < 0.001`）。
   - **清晰的实践相图（Scoring Regime Map）**：强数学 PRM 下 `TPCS` 剪枝更紧、难数学表现略优；域外科学问答（`GPQA`）或弱噪声 PRM（`1.5B` / 跨骨干零样本）下 `RISC-Add` 抗噪显著更强。

3. **支柱 3 · 机理拆解与边界规律（E1 + E2 + A2）**：
   - **E2b 退出层级风险分层**：在严格 `Fixed40` 网格下，早停层级天然对问题难度与条件风险实现剧烈分层（如 `BeyondAIME@0.20`：`T1 4.6% → T2 8.5% → T3 38.0%`；`frozen200@0.15`：`T1 0.9% → T2 42.2% → T3 83.3%`），使 PACT 以约一半算力即可逼近甚至微超满预算 `Fixed-K8` 的 AURC 与认证覆盖率；
   - **A2 联合选参机制教训**：在数据无关固定网格下将 `(score, m, tau)` 纳入联合 LTT 虽然零失配，但在小样本紧风险档因扩大搜索空间（总检验数增加）反而发生显著功效退化（如 `Hard-201@0.10` `JointScoreM` 降至 `0%`），进一步印证 Theorem 2 的 DoF–Power 定律，支持将主方法保持简洁固定。

4. **支柱 4 · 独立盲测与真实在线并发系统验证（诚实拆解新旧样本与长尾权衡）**：
   - **严格四重去重时间盲测**（清晰区分原 120 题超高难集 `BlindOmniCert-120`、纯新增 140 题 `140-New` 含 80 题中低难度带、合并 `260` 池及 `BlindMath-220`，不混淆独立复现与难度带分布差异）：
     - `BlindOmniCert-120@0.35`：`CertRISCAdd` 领先 `RISC_Add_Hull` **`+13.52pp (>maxK, p < 0.001)`**；2×2 DiD 高达 **`+28.52pp / +26.48pp`**；
     - `BlindOmniCert-140-New@0.20`：`PACT248[TPCS]` **`+4.38pp (+21.8% tok)`**、`PACT248` vs `Add` **`+6.93pp`**、`Tri2468` vs `Add` **`+9.79pp`**、`CertRISCAdd` **`+4.80pp (+23.1% tok)`**（均 `p < 0.001`），2×2 DiD **`+53.21pp`**；
     - `BlindOmniCert-260@0.20 / @0.30`：`PACT248[TPCS]` **`+2.54pp (+14.7% tok) / +1.49pp (>maxK)`**、`CertRISCAdd` **`+2.96pp (+23.3% tok) / +0.81pp (+23.4% tok)`**（均 `p ≤ 0.0115`），2×2 DiD **`+31.83pp`**；
     - `BlindMath-220@0.25 / @0.30`：`CertRISCAdd` **`+13.35pp (+29.6% tok) / +2.17pp (>maxK)`**（`p ≤ 0.0055`）。
   - **真实在线并发 API + GPU PRM 三臂对照（B3 v2 + E3 账单审计 + B4 队列仿真）**：
     - **公平 70% 等覆盖率对照（30 题, 8 并发槽）**：`Fixed-K4+Select`（风险 `23.81%`, `71.6k` tok） vs **`CertPACT`（风险 `19.05%`, 实录 `76.5k` / 含最坏重试计费 `79.1k` tok）** vs `Fixed-K8+Select`（风险 `19.05%`, `149.3k` / 含重试 `149.8k` tok）——**以约一半的 `Fixed-K8` Token（实录省 `48.75%`、计入最坏重试计费上界仍省 `47.21%`）达成完全相同的 70% 覆盖与 19.05% 风险**；
     - **长尾延迟透明归因**：整批 `4112.1s` Makespan 由单题重试异常 `omni_70_75__006`（`wall=4112.1s, retries=1`）独自拉高；其余 29 题仅耗时 **`2453.6s`**（几乎持平 `Fixed-K4` 的 `2480.2s`，并与 B4 离线队列仿真 `2582.7s` 高度吻合）。

---

## 3. 诚实边界与审慎表述清单（Limitations — 防审稿扣分护城河）

| 维度 | 审慎边界与透明披露 |
| :--- | :--- |
| **1. 饱和易题区冗余** | 当基础错误率远低于目标风险（$p_0 \ll \alpha$，如 `frozen200@0.20`、`fresh2025@0.20`，连无保护 `Fixed-K2` 即可 `100%` 覆盖）时，异构 T1 双家族一致门控 `agree_t1` 会对少量分歧题触发保守扩采（增加 ~20%–45% Token）；PACT 的核心优势区位于非平凡活跃风险认证区间。 |
| **2. 均匀固定网格高尾粒度** | 数据无关 `Fixed40` 均匀网格在极窄高置信上尾（`[0.85·U_max, U_max]`）步长偏粗，导致个别极紧临界档位（如 `BeyondAIME@0.15`、`BlindOmniCert-120@0.30`、`BlindOmniCert-260@0.15`）覆盖率低于连续分数极限；在紧约束场景可采用同样严格有效的 `Split_FST_Fixed40`（`BlindOmniCert-260@0.15` 从 `25.4%` 恢复至 `70.5%`）。 |
| **3. 评分器与验证器适配** | 域外科学题（`GPQA`）或极弱 PRM（`1.5B`）下乘性加权 `TPCS` 易受验证器噪声误导，应配合未加权多数选答的 `PACT[RISC-Add]` 使用。 |
| **4. LTT 可交换性边界** | 跨难度零校准阈值迁移（如 `Hard-201 → BlindOmniCert-120`）在目标池基础错率显著高于校准集时不再享有有限样本风险保证；同时所有 LTT 认证均受 $\alpha_{\min}(n_{\mathrm{cal}}, \delta, M)$ 有限样本下界约束。 |
| **5. 在线交互长尾与样本量** | B3 v2 仅含 30 题单次三臂并发运行，定位为系统可行性与计费验证而非统计等效证明；多轮串行扩展对交互式单题 P95 延迟更敏感（需靠批处理并发/LPT 调度与过量入队吸收）。 |
