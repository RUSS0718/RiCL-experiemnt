# PACT · 在推理过程中，哪些计算可以放心省掉？

**建议英文题目**　*Who Wins, and Should We Answer? Exact Stopping for Selective LLM Reasoning*

2026-12-12 · PACT v3 · 证据截点 [PR #80 · f7b2e6e](https://github.com/RUSS0718/RiCL-experiemnt/pull/80)。本文给出投稿叙事与主张边界。新增回放属于事后机制分析，下一轮实验仍待预注册。[方法与证明](METHOD_ALIGNMENT_PACT.md) · [证据复核和实验设计](PR80_AUDIT_PACT.md)

## 1. 编辑判断

**ACL Main 有研究价值，现稿需要实质性修改。** 已有证据支持为带拒答门的终层策略构造逐路径等价的停止规则。它能在一部分问题上提前拒答，在另一部分问题上提前输出确定的答案。对“完整 PACT 在相同风险约束和成本下普遍多答对题”的判断仍取决于固定预算对照、认证失败处理、数据独立性和外部复验。

**若以奖项级影响为目标，最值得投入的是跨任务预判。** 目前可推导不同停止动作的可行区间，也能在已观察轨迹上分解节省量。若能在揭示新任务结果前判断何时运行精确停止、何时值得允许早答改变决定、何时保持固定预算，并在未见任务上兑现预测，其他研究者就能据此决定如何配置推理系统。ARR 强调严谨性、可复现性、新颖性和影响。奖项另看发现能否引发意外、改变判断或推动领域发展。以上是作者侧评估。[ARR 评审表](https://aclrollingreview.org/reviewform) · [ACL 奖项政策](https://www.aclweb.org/adminwiki/index.php/ACL_Conference_Awards_Policy)

## 2. 论文主问题与摘要草案

一批候选中，**哪个答案最终胜出**和**系统是否应该作答**可能在不同时间确定。拒答门有时能让系统在赢家出现前就结束推理，有时会让系统在赢家已确定后仍然付出计算成本。先求保持终层决定所需的最少采样，再量出允许提前改写决定的额外收益和错误。

> When can a reasoning system decide whether to answer? Even if additional samples can change the winning answer, no possible winner may have enough support to pass a selective threshold. Conversely, a fixed winner may still lack sufficient support. We characterize the earliest prefix that preserves the terminal decision under bounded, prefix-stable votes and decompose the cost of deciding whether to answer. At a fixed operating point on two existing mathematics cohorts, checking after every pair of samples saves 30.79% and 22.74% of generation tokens while preserving every terminal answer and abstention. At the same checkpoints and threshold, allowing adaptive answers saves 51.69% and 54.46%. Eight of the ten additional answers are wrong. These observations motivate evaluating adaptive policies against a decision-preserving baseline under the same risk and cost constraints.

以上数字来自按样本索引交错的同路径诊断。原始顺序共 260 组，四层对照新增回答仅 10 组。100 次组内顺序扰动下的平均节省和错误分解见复核表。摘要中所有经验结论均限于这两批数据与一个运行点。独立验证后再决定哪些进入最终摘要。

## 3. 从问题到证据的四步

### 第一步　知道谁会赢，与知道该不该回答，哪个更早

先固定同一条八候选路径和一个只在终层决策的选择器。当前领先簇的累积权重为 $W$，剩余 $r$ 条，每条贡献至多为 1。终层要求至少 $T=5.7312$ 的权重。第六条时，若两个候选簇各有 3 分，即使最后两票给同一簇也无法达标，此时可以立即拒答。若唯一有分的簇拿了 4 分，它一定赢，却要等剩余两票才知道能否作答。拿到 6 分则已经可以作答。首图用三条路径展示这三个状态。

在第 2、4、6 条依次检查，若任何后缀均不影响第 8 条的输出，就提前结束。按原样本索引回放，P1 和 140-New 分别提前输出 34 和 65 个确定答案，另有 38 和 19 个提前拒答。两批的规范答案和拒答决定均与终层逐题相同，生成 token 分别减少 **30.79% 与 22.74%**。这个新增对照使用 B3 的固定终层条件，检查点多了一层。按层直接套用 PR 的自适应阈值会产生另一种策略。

只要求锁定投票赢家时，同一批数据节省 15.96% 与 18.71%。加入选择门后，提前拒答可省去与最终服务决定无关的投票，另一方面已确定的赢家也可能要等待更多置信证据。两项的差决定净节省方向。两种服务输出含义不同，这组对照用于检验机制。[分解与证明](METHOD_ALIGNMENT_PACT.md) · [逐池读数](PR80_AUDIT_PACT.md)

### 第二步　允许早答改变决定，又能换来什么

先保持相同的 2、4、6、8 条检查点和 B3 阈值，允许按当前层分母做自适应早答。两批题的 token 节省升到 **51.69% 与 54.46%**。两池合计，作答数从 185 增到 195，错误数从 17 增到 25。多回答的 10 道题有 8 道错。两个策略共同接受的题中没有对错翻转。这个差值衡量同阈值的后果，两臂的风险水平可能不一样。

再回到 PR 的 2、4、8 条检查点。早答按当前层分母判断，允许偏离终层结果。四臂分别保留相同的终层选择器、单开提前拒答、单开这种早答、两者都开。记录每条路径的答案、错误、生成量与验证量。

| 原始顺序回放 | 终层 K8 | 仅早拒 | 仅早答 | 两者并用 |
| --- | ---: | ---: | ---: | ---: |
| P1 · 作答数 / 错误数 | 74 / 11 | 74 / 11 | 76 / 13 | 76 / 13 |
| P1 · 每题 token | 169,160 | 127,800 | 127,241 | 85,881 |
| 新增 140 · 作答数 / 错误数 | 111 / 6 | 111 / 6 | 115 / 9 | 115 / 9 |
| 新增 140 · 每题 token | 108,878 | 91,987 | 69,200 | 52,309 |

这里固定 B3 v2 运行点 `τ=0.6368, m=1`，所有臂共享终层条件 `W₈/9 ≥ τ`。先前 P1 与新增 140 题的离线生成记录可以复现这张表。它衡量策略机制，等风险比较另需各臂独立合法校准。[复核程序](../scripts/audit_pact_pr80.py) · [B3 运行点](../results/pact_b3_v2_batch_throughput/PACT_B3_V2_REPORT.md)

#### 为什么这四臂能分清节省来自哪里

主定理给出可达上界、最早安全拒答时刻，以及在 `2→4→8`、`m≥1` 下两种节省能逐路径相加的条件。对 TPCS，当前最大簇权重为 $W_j$，终层预算为 $H$。只要 $(W_j+H-j)/(H+m)<\tau$，任何后缀均无法达标。这个结论也能直接加到固定预算选择器上。对账时，所有方法都应享有这一能力。

在 `m=1` 时，第一层可能早答要求 $\tau\le 2/3$，可能早拒要求 $\tau>2/3$。第二层早拒要求 $\tau>4/9$。这些约束只依赖预算和阈值。B3 的阈值排除了第一层早拒，30 题实录中的四次提前拒答全在第二层。该一致性属于对既有轨迹的解释。[命题与反例](METHOD_ALIGNMENT_PACT.md)

### 第三步　有限样本下为什么会反转

把 $K/(K+m)$ 看作预先设定的分层阈值曲线。它对早期的小样本共识要求更高，同时允许用一维网格校准完整策略。每一条曲线的效果取决于真实错误率、可接受样本数、网格覆盖和多重检验代价。它没有唯一最优性的证据。

- E1 全部 21 格中，`m=1` 相对 `m=0` 取得 19 正、2 平。相对 `Mono_Grid10` 为 15 正、1 平、5 负，差值中位数 +3.48 pp。相对同为 40 个候选的 `Add_SqrtK` 为 15 正、1 平、5 负，中位数 +1.26 pp。260 题异构设置 α=0.15 时，加法方法高出 23.77 pp。[E1 全表](../results/pact_mechanism_suite/PACT_MECHANISM_SUITE_REPORT.md)
- 在 Hard-201 α=0.10，保持相同 40 条策略曲线，只把每条曲线的检验水平从 δ/40 收紧至 δ/220，覆盖率从 49.40% 变成 0%。这一干预单独就足以重现该格的崩塌。其他档位和方法仍需等价检验预算对照。[复核程序](../scripts/audit_pact_pr80.py)
- E2a 按 `0.85 Umax` 切分时，首层上限 2/3 已低于 0.7556。首层失误占比清零是阈值定义的直接结果。Hard-201 的平均 CP 上界反从 12.23% 升至 12.54%，260 题池则从 24.54% 降到 18.55%。应同时解释错题减少和有效样本流失。[E2a 数据](../results/pact_mechanism_suite/pact_mechanism_suite_report.json)

### 第四步　什么条件下值得部署

等风险的核心问题是给定目标风险 α、置信失败预算 δ 和每题成本上限，完整策略相对**同评分器且允许精确停止的终层策略**能多答对几题。主表应展示所有预定风险档、认证失败、选择性风险、覆盖率、每百题答对数和成本。固定 K 的事后上凹包络仅供描述。

| 证据 | 已有结果 | 可写入正文的判断 |
| --- | --- | --- |
| P0 锁定与 P1 复验 | 锁文件指定 `Tri2468_m0.5`，P1 在 0.05、0.10、0.15 均为零覆盖 | 原登记端点未提供有效服务。表中保留这些端点。[锁文件](../results/pact_p0_frontier/preregistration_lock_certified_pact.json) · [P1](../results/pact_p1_blind120/PACT_P1_BLIND120_REPORT.md) |
| `Tri248_m1.0` 的 B1 结果 | 260 题相对同分数前沿在 0.15/0.20/0.25/0.30 分别为 −6.36/+2.54/−0.89/+1.49 pp。新增 140 在 0.20 与 0.30 为 +4.38 与 −3.13 pp | 收益依赖档位。B1 是后续配置分析，260 包含 P1 和新增题。[B1](../results/pact_b1_blind260/PACT_B1_BLIND260_REPORT.md) |
| 同构与跨验证器 | 同构 RISC-Add 26 格有 19 正、2 平、5 负。异构 TPCS 主表 55 格有 17 正、26 平、12 负 | 评分器、任务和检验协议改变结论。格子共享题目，按配置描述方向。[A/B](../results/pact_ab_refinement/PACT_AB_REFINEMENT_REPORT.md) · [Tier A](../results/pact_tierA_stress/PACT_TIERA_STRESS_REPORT.md) |
| 在线 | 相对 K8 平均 token 少 48.75%，相对 K4 多 6.95%。整批 4,112.1 秒，K4 为 2,480.2 秒，K8 为 4,660.3 秒 | 工程可行。后验取前 21 题与实测覆盖对齐，不能由此推断等风险或延迟普遍降低。[B3](../results/pact_b3_v2_batch_throughput/PACT_B3_V2_REPORT.md) |

## 4. 相关工作的贡献边界

| 工作 | 已覆盖问题 | PACT 应给出的增量 |
| --- | --- | --- |
| Li 与 Li，[From Discovery to Decision](https://arxiv.org/pdf/2610.01014#page=15) | 终层投票赢家可达性、最早锁定和有界加权票已有推导。单票弃权与系统按总支持度拒答含义不同 | 给终层加入选择性阈值，解释两种确定时刻的先后顺序、带符号的成本差和允许改写终层决定的风险。避免声称首创精确投票早停 |
| Kim 等，EMNLP 2026 [RISC](https://aclanthology.org/2026.emnlp-main.631.pdf#page=10) | 以共识和验证信号做选择性作答，明确提出与自适应生成结合的方向 | 同一终层决策可提前拒答的最早时刻，及开放早答后的风险变化 |
| Kim 等，Findings ACL 2026 [ReASC](https://aclanthology.org/2026.findings-acl.1085/) | 以单样本置信度和加权证据决定是否继续采样 | 将此类停止器接入同一终端选择与认证协议，正面对比 |
| Wang 等，[Conformal Thinking](https://arxiv.org/abs/2602.03814)；Dong 等，[When Does Learning to Stop Help?](https://arxiv.org/abs/2606.30852) | 高低阈值停止、受控早退和静态预算的部署比较已有研究 | 对生成候选序列推导确定性可达界，区分选择性错误、相对满预算的损失与计算节省 |
| Angelopoulos 等，[Learn then Test](https://arxiv.org/pdf/2110.01052#page=8)；Laufer-Goldshtein 等，[Pareto Testing](https://arxiv.org/abs/2210.07913) | 选择性二项检验、固定序列检验、拆分数据后定序和测试 | 量化这些机制在序贯推理里的代价。Split-FST 为应用和对照 |
| Petullo 等，Findings ACL 2026 [VecCISC](https://aclanthology.org/2026.findings-acl.1305/) | 利用推理轨迹嵌入的语义聚类减少 critic 调用 | 仓内按规范答案选首条或最短代表的实现标 `answer-cluster proxy`。原算法对比需要嵌入、聚类、验证成本和真实轨迹。[实现](../scripts/run_pact_tierA_stress_suite.py#L163) |

## 5. 投稿结构与决策

首图给出赢家与作答决定的三种状态和可检验预言，第二图给出四臂回放和新增错误，第一张主表检验新任务上终层精确停止与完整策略的差距，第二张主表对比样本量、候选数和认证功效。上线账单与失败例子各留一小节。大规模验证器扫描、拓扑扫描、AURC、旧协议和队列仿真移入附录。

若独立实验只复现了决策等价与成本下降，主稿就聚焦终层选择性决策的计算代价与失效边界。若早答也能在相同约束下稳定增加正确覆盖，再将自适应扩采升级为共同主贡献。若跨任务预测优于固定选择和校准集直接选优，才有依据将“如何预先判断计算是否值得”放在标题中心。
