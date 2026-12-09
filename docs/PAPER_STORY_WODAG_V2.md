# RiCL-woDAG v2 · 论文核心 Story 与 Claim–Evidence 蓝图

**文档定位**：现行论文核心叙事与投稿定位真源（供 Abstract / Introduction / Method / Experiments 对齐）  
**版本**：`RiCL-woDAG v2`（Phase 0–4 全量收官终版，2026-12-09）  
**配套规格真源**：[METHOD_ALIGNMENT_WODAG_V2.md](METHOD_ALIGNMENT_WODAG_V2.md)  
**审计与实验报告真源**：[`PHASE0_AUDIT_REPORT.md`](../results/wodag_v2_phase0/PHASE0_AUDIT_REPORT.md) · [`TRACK2_FROZEN200_REPORT.md`](../results/wodag_v2_track2/TRACK2_FROZEN200_REPORT.md) · [`PHASE2_ABLATION_COST_REPORT.md`](../results/wodag_v2_phase2/PHASE2_ABLATION_COST_REPORT.md) · [`PHASE2_7B_JUDGE_AND_ALT_PRM_REPORT.md`](../results/wodag_v2_phase2/PHASE2_7B_JUDGE_AND_ALT_PRM_REPORT.md) · [`PHASE3_DIAGNOSTICS_REPORT.md`](../results/wodag_v2_phase3/PHASE3_DIAGNOSTICS_REPORT.md) · [`PHASE3_FROZEN200_REPORT.md`](../results/wodag_v2_phase3/frozen200/PHASE3_FROZEN200_REPORT.md) · [`PHASE4_GENERALIZATION_REPORT.md`](../results/wodag_v2_phase4/PHASE4_GENERALIZATION_REPORT.md)

---

## 1. 论文标题、投稿定位与一句话 Elevator Pitch

### 核心标题
- **主选**：**Verifier-Gated Heterogeneous Test-Time Scaling with Truncation-Aware Calibration for Trustworthy Mathematical Reasoning**
- **副选**：**RiCL-woDAG v2: Breaking Homogeneous Blind Spots via Domain-Adapted Hybrid Verifiers and Adaptive Cross-Family Routing**

### 一句话 Elevator Pitch
> 面向**无法访问生成器 Token Logits、仅观测自然语言推理文本与结束状态**的黑盒强推理 API（如 DeepSeek、Qwen3、GLM），测试时扩展暴露出三大痛点——**长链截断删失（Truncation Censoring）、同家族高置信错答（Consistent-but-Wrong, `CW/CR`），以及通用过程奖励模型（PRM）在长思维链上的严重分布偏移（零样本 `Trace AUROC` 仅 `~0.61–0.65`）**。我们提出 **RiCL-woDAG v2**：以 **截断感知过滤与归一化获胜支持度（`CARE` + `WinSum_over_K`）** 为信任底座，结合 **等权三元混合验证器 `Hybrid_Tri_16d`（零样本尾步分 + 无泄漏 16 维单轨迹统计校准 + 一次性成本仅 `$0.144` 的 `1-epoch` PRM 适配）** 与 **严格前缀因果的三层异构自适应路由（`K=2 -> 4 -> 8`）**，在不拆解推理链路、不依赖外部在线裁判 API 的前提下实现**难度自适应双模式增益**：在**高难长链竞赛题（`Hard-201` / `BeyondAIME-100` / `fresh2025`）**上打破强单模型准确率上限并同步省 Token、压低风险；在**混合流量盲测（`frozen200`）**中以 `87.93%` 题目在 Tier 1 早退，省下 **`30.4%`–`50.2%` Token 与 `30.2%`–`39.6%` API 费用**并显著压低高置信错答与风险曲线下面积（`AURC`）。

---

## 2. 核心 Story 四幕结构

### 第一幕：三大实证动机（为什么原有投票与裸 PRM 都不足以解决问题）
1. **同家族采样存在高相关错误盲区（Phase 3 实证）**：在 `Hard-201` 上，同家族条件同错率高达 `0.7761`（联合错率是独立假设的 `3.728×`），即使采满 `K=4`，`Homo_Q38_K4_SC` 仍有 `9.45%` 的题目落入高置信错答 `CW(conf>=0.70)`；跨家族配对把条件同错率降至 `0.7149`（在 `frozen200` 上更从 `0.7761` 降至 `0.5522`，第三模型池 `GLM→DS` 降至 `0.3788`），将候选覆盖上限 `Pass@8` 拉升至 `90.05%`（`Hard-201`）与 `96.50%`（`frozen200`）。
2. **朴素异构投票互相稀释，且裸开源 PRM 与无微调 7B/API 裁判各有短板**：直接把弱快模型与强慢模型等权混合（`Hetero_K8_SC`）会在 `Hard-201` 上稀释强单模型准确率（`83.70%` vs `Homo_Q38_K4_SC 83.84%`）且耗费 `+78%` Token；未微调 PRM `Stage0_last` 存在严重长链域塌陷（`Qwen-7B` 在 `BeyondAIME` 仅 `0.6108`、`Llama3.1-8B-PRM` 仅 `0.4930`）；同尺寸 7B 开源裁判（`Qwen2.5-Math-7B-Instruct`）单轨迹 `AUROC` 仅 `0.7120`、`Pairwise Acc` 仅 `0.3167`；商业 API 裁判（`MiMo-v2.6-Flash`）单条耗时 `25.723s`、均耗 `1,596.6` tokens（`28.60%` 仍耗尽 `2048` thinking budget 无法吐出判别词），接入路由后 `AURC=0.00792` 仍劣于本方法（`0.00522`）。
3. **长链截断删失与单一组件短板**：超长推理触发 `max_tokens` 截断后直接参投会破坏风险排序；只做统计校准（`Stage2A_16d`）看不懂"全票算错"且易在领域漂移时退化；只做 2-epoch 微调（`Stage2B_ep2`）在干净集上过拟合。

### 第二幕：RiCL-woDAG v2 三项核心技术贡献
1. **截断感知过滤 + 验证器加权投票 + 归一化获胜支持度（`CARE` + `WinSum_over_K`）**：过滤 `is_length_truncated` 与空答案轨迹并保持分母为全池大小 $|T|$，消除原版边际公式在全票错 `CW` 题上的置信盲区。
2. **等权三元混合验证器（`Hybrid_Tri_16d`）**：零额外融合超参地等权平均 $1/3 \cdot (p_0 + p_{2A} + p_{2B}^{(1)})$，组合零样本尾步分 `Stage0_last`、纯单轨迹 16 维无泄漏逻辑回归 `Stage2A_16d`（17 标量参数）与基于 PRM 初始化的 `1-epoch` LoRA 适配器 `Stage2B_ep1`（Qwen-7B 仅训 `0.7458%` 参数、单次 BF16 训练成本 **`\$0.144`**，7B PRM 推理仅 `103–141 ms/trace`、`0.63s/题`，1-pass 变体仅 `0.37s/题`）。
3. **严格前缀因果的三层异构自适应路由（`2 -> 4 -> 8`, $\tau_1=0.50, \tau_2=0.50$）**：探针阶段两异构家族各采 1 条，仅当答案规范化一致**且**双轨最小验证分 $\ge 0.50$ 时早停；否则依序扩展至 $K=4$（投票 $\ge 3$ 且胜者均分 $\ge 0.50$）与全量 $K=8$，形成高度平坦的 `63/81 (77.8%)` 严格双赢参数高原。

### 第三幕：难度自适应双模式效果定位（主攻难题，混流省钱压险）
1. **高难竞赛主场（`Hard-201`, `BeyondAIME-100`, `fresh2025`）— 打破单模型上限 + 省 Token + 压低风险**：
   - `Hard-201`：`Tier 1` 以 `-61.59%` Token 稳住高把握题，`Tier 3` 集中对准 `18.36%` 疑难分歧题将准确率从 `Homo_Q38_K4_SC` 的 `48.02%` 拉高至 **`57.10%` (`+9.08pp`)**，驱动全局 `Acc` 达 **`85.96%`**（`+2.12pp, p=0.0075`）、Token 低于单家族 `K=4`（`-7.50%`）且 `AURC` 降至 `0.05425`；
   - `fresh2025`（防污染 `AIME 2025 + HMMT 2025`）：严禁用污染数据的条件下以 `AvgK=2.62` 取得 `98.33%` 准确度（`AIME2025 100.0%`, `HMMT2025 96.67%`），相比 `Homo_Q38_K4_SC` 节省 **`44.0%`** Token（`Stage2B_ep1` 省 **`48.7%`**），相比 `Hetero_K8_SC` 节省 **`60.9%`** Token。
2. **混合难度流量盲测（`frozen200`, `N=200`）— 高效省钱与尾部风险压制**：
   - 面对含 `MATH-500`、`OlympiadBench` 与 `Omni-MATH` 的混合流量，`87.93%` 题目在 Tier 1 两轨即退出，总体节省 `Homo_Q38_K4_SC` **`30.4%`** Token、**`30.2%–39.6%` USD** 与 **`20.4%` P50 延迟**，同时保持 `Acc=0.9422`（与 `Q38` 无显著差 `p=0.2284`，与 `Hetero_K8_SC 0.9434` 打平 `p=0.8131` 并省 `-50.2%` Token），`AURC=0.00522`（`AUROC=0.9480`）高度显著击败无门控自适应与 `ESC_W2`（`p=0.0015–0.0035`），并将 `CW(conf>=0.70)` 压降 **`75.7%`**（`3.00% -> 0.73%`）。

### 第四幕：诚实边界与局限性声明（Limitations & Scope）
1. **`Stage2A_16d` 的简单集 OOD 退化**：在偏简单、高正确率的 `frozen200` 上，`Stage2A_16d` 单轨迹 `AUROC` 从 `Hard-201` 的 `0.7208` 退化为 `0.5543`（ECE `0.29658`），导致全三元融合版（`0.9422`）略逊于单用 `Stage2B_ep1` / `RiCL_OnePass_S2B_Tri`（`0.9472`），并贡献了 `frozen200` 中 `28.31%` 的 `Tier3_VerifierSelectionError`（未来可通过难度门控或纯 `Stage2B` 步级派生替代 16 维线性校准）。
2. **串行分层升级的 P95 尾部延迟代价**：在 `frozen200` 上，虽然 P50 延迟降低 `20.4%`（`42.5s vs 53.4s`），但仍需进入 Tier 3 串行扩采的 `8.15%` 难题会将 P95 延迟推高至 `1,056.9s`（vs 并发固定池 `675.0s`）。
3. **跨学科非数学边界（`GPQA-Diamond N=198`，纯数学 PRM 零微调迁移）**：直接把数学 PRM 零样本迁移至研究生级物理/化学/生物多选题时，PRM 对科学长推理趋于保守（`Tier 1` 放行率跌至 `43.9%`，`Tier 3` 升至 `33.4%`），使自适应路由在 Token 端未能省过低耗主力 `Homo_DS_K4_SC`（`66,696 vs 25,444 tok`）；但在风控端，`RiCL_Hybrid_Tri_16d` 的 `AURC=0.02792` 仍显著击败无门控自适应（`0.04128, p=0.0485`）与 `ESC_W2_Hetero`（`0.04131, p=0.0495`），且在固定 `Q38_K4` 上将 `AURC` 腰斩（`0.03693 -> 0.01778, AUROC 0.8785`）。
4. **单家族干净集准确率边界**：如 `unseen405`（`87.41%`）与 `DS-1017`（`89.74%`）所示，在单家族高基线场景下，验证器的核心价值是压低 `AURC` 与 `CW/CR` 风险，而非大幅抬高最终准确率。

---

## 3. Claim–Evidence 全景对照表（Phase 0–4 全量无泄漏实测数据）

| 核心主张（Claim） | 验证场景与协议 | 实测指标与统计显著性（均经 `100` 共享置换 × `2000` QuestionGroup Bootstrap 验证） |
| :--- | :--- | :--- |
| **C1 · 跨基准盲测大幅压低风险并检出 `CW/CR`** | Phase 0 Protocol 1 `BeyondAIME-100` 盲测（训练不含 BeyondAIME） | `Qwen-7B` `Trace AUROC`: `0.6108 -> 0.7708`（`Stage2B_ep1 0.8042`；全 493 内 `BeyondAIME-100` `CW/CR` 达 `0.8426`）；单家族 `SF200` `AURC`: `0.08771 -> 0.04659` |
| **C2 · 2×N 解耦消融、5 折 OOF 与击败 `CISC/RISC/ESC/ASC`** | Phase 0 & Phase 2 `Hard-201` (`N=201`) + `DS-1017` (`N=117`) | `DS-1017`: `AURC`: `CISC 0.03425` / `SC_CARE 0.02541` / `Cross-RISC(GLM) 0.02323` / `Self-RISC 0.02146` vs **`Hybrid_Tri_16d 0.01115`** (`AUROC 0.9540`)；`Hard-201`: 击败 `ESC_W2_Hetero` (`Acc +2.38pp`, `AURC -0.03475 p=0.0055`) 与 `ASC_p0.90_Hetero` (`Acc +2.10pp`, `AURC -0.02324 p=0.0435`) |
| **C3 · 击败同尺寸 7B 开源裁判与商业 API 裁判** | Phase 2 `frozen200`（`1,563` 条有效轨, `N=200`） | 单轨迹校准：`Stage2B_ep1` `AUROC=0.8303, ECE=0.01713` vs `Qwen7B_Judge` (`0.7120 / 0.04459`) vs `MiMo_API_Judge` (`0.7166 / 0.13429`)；路由：`Hybrid_Tri_16d` **`AURC=0.00522, AUROC=0.9480`** 优于 `Qwen7B_Judge` (`0.00808 / 0.9098`) 与 `MiMo_API_Judge` (`0.00792 / 0.8854`)；且 `MiMo_API_Judge` 单条均耗 `25.723s` + `1,596.6` tokens（`28.60%` 仍写满 `2048` tokens 未解析） |
| **C4 · 高难竞赛主场实现 Acc/Token/AURC 帕累托支配** | Phase 0/2/3 `Hard-201` (`N=201`) & `BeyondAIME-100` (`N=100`) | `Hard-201`: `avg_k=3.36`（`71,430.2 tok`, vs `Q38_K4_SC -7.50%`, vs `Hetero_K8_SC -48.03%`），`Acc 85.96%`（vs `Q38_K4_SC +2.12pp p=0.0075`; vs `Q38_K4+Tri +1.88pp p=0.0395`; vs `Hetero_K4+Tri +2.00pp p=0.0055`），`AURC 0.05425`（vs `Ungated -0.03477 p=0.0055`）；9×9 平坦高原 `63/81 (77.8%)` 严格双赢；`Tier_3` 相比 `Q38` 净提 `+9.08pp` |
| **C5 · Track 2 `frozen200` 锁定冻结盲测省钱压险（Zero Tuning）** | Phase 1 `track2-frozen200`（`N=200`, 与训练集零重叠） | `RiCL_woDAG_v2`：`AvgK=2.57`, `Tier1=87.93%`, `41,580.6 tok`（vs `Q38_K4_SC -30.4%`, USD `-30.2% (1x) / -39.6% (2x)`, P50 `-20.4%`；vs `Hetero_K8_SC -50.2%`），`Acc 0.9422`（vs `Q38` `p=0.2284`, vs `K8` `p=0.8131`），`AURC 0.00522`（vs `Ungated/ESC_W2` `p=0.0015–0.0035`）；GPU 仅 **`0.63s/题`**（1-pass `RiCL_OnePass_S2B_Tri` **`0.37s/题`**, `Acc 0.9472, AURC 0.00527`） |
| **C6 · 第三家族非对称扩量依然反超强单模型** | Phase 4 P1-a `DS-v4.1 × GLM-5.3`（`frozen200`, `N=200`） | 尽管 `GLM53` 单池仅 `0.8484` 且含 `10.9%` 截断，`RiCL_Hybrid_Tri_16d`（`AvgK=3.15, 32,389.5 tok`）仍达 **`Acc 0.9341`**（vs `GLM53_K4 +8.57pp p<0.001`, vs `Hetero_K4 +1.65pp p<0.001`, vs `DS_K4 +1.29pp` 且 **`AURC 0.02589 -> 0.00589 (-77.2%, p=0.0185)`**；vs `Hetero_K8` 省 `-35.2%` Token） |
| **C7 · 时序防污染 2025 最新竞赛外推有效** | Phase 4 P1-b `fresh2025`（`30 AIME25 + 30 HMMT25`, 严格用 `lora_no_a25_ep1`） | `RiCL_Hybrid_Tri_16d`（`AvgK=2.62, 42,820.6 tok`）与 `RiCL_Stage2B_ep1`（`AvgK=2.36, 39,235.6 tok`）均达 **`Acc 0.9833`**（`aime_2025 100.0%`, `hmmt_2025 96.67%`），省 `Q38_K4 -44.0% / -48.7%`、省 `Hetero_K8 -60.9%` Token；`Stage2B_ep1` 将 `AURC` 从 `Stage0` 的 `0.00312` 压降 `-87.5%` 至 `0.00039`（`AUROC=0.9936`） |
| **C8 · 跨架构非绑定（Verifier-Agnostic）验证通过** | Phase 4 P2 `RLHFlow/Llama3.1-8B-PRM-Deepseek-Data`（1-pass 误差 `<=0.000157`） | Protocol 1 `beyondaime`：`Stage0_last` `AUROC 0.4930 -> Stage2A_16d 0.7197 -> Stage2B_ep1 0.8581`，`Hybrid_Tri_16d` `Pairwise Acc=0.7603`；`frozen200` 路由精准复现：`RiCL_Llama_Hybrid_Tri_16d` `Acc 0.9422, AURC 0.00548`（vs `Ungated p=0.0015`），`RiCL_Llama_Stage2B_ep1` `AURC 0.00429, AUROC 0.9605`（vs `Llama_Stage0 p=0.0215`） |

---

## 4. 全套数据集与报告资产总览

| 集合名称 | 规模 (`N` 题) | 来源构成 | 训练/盲测定位与重叠保障 |
| :--- | :---: | :--- | :--- |
| `all493_k4` | 493 (292 题组) | `aime_2024`: 30, `aime_2025`: 12, `beyondaime`: 200, `omni_math`: 251 | Track 1 验证器训练/5 折 OOF 池（`2,761` 有效轨迹） |
| `Hard201_DS_Q38` | 201 (201 题组) | `beyondaime`: 100, `omni_math`: 101 | Track 1 / T5 难题路由 Pilot 池 |
| `DS1017_117` | 117 (117 题组) | `aime_2024`: 30, `aime_2025`: 30, `beyondaime`: 57 | CISC / Self-RISC / Cross-RISC 既有基线池 |
| `track2_frozen200` | 200 (200 题组) | `math500`: 50, `olympiadbench`: 50, `omni_math`: 100 | **Track 2 / T9 锁定冻结盲测（与 Track 1 题组交集严格 `0`）** |
| `glm_frozen200` | 200 (200 题组) | 同 `track2_frozen200`（`DS-v4.1 × GLM-5.3`） | Phase 4 P1-a 跨模型非对称异构配对扩展 |
| `fresh2025` | 60 (60 题组) | `aime_2025`: 30, `hmmt_2025`: 30 | Phase 4 P1-b 时序防污染外推（配 `lora_no_a25_ep1`） |
| `gpqa_diamond` | 198 (198 题组) | 研究生级物理/化学/生物多选题 | Phase 4 P1-c 跨学科长链非数学边界压测 |

- **模型权重资产索引**：4 套 LoRA 适配器权重已由 [`CHECKPOINTS_MANIFEST.json`](../results/wodag_v2_checkpoints/CHECKPOINTS_MANIFEST.json) 记录完整 SHA-256 校验码与训练元数据（大体积 `.safetensors` 经 `.gitignore` 隔离于本地归档保存）。
