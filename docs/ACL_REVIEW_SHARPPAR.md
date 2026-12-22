# SharpPar 的 ACL 评审与奖项标尺备忘

## 官方评审与评奖标准

- **论证严谨性（Soundness）与研究吸引力（Excitement）分列评分**：[ARR 评审表](https://aclrollingreview.org/reviewform)将两项分开评估。Soundness 检验核心主张是否有严密推导或零漏洞实验支撑、评估口径是否无泄漏；Excitement 来自推翻领域普遍隐含假设的反直觉发现，或对推理成本与真实延迟的实质性突破。
- **推荐分锚点**：[ARR 总评](https://aclrollingreview.org/reviewform)中 `3` 分对应 Findings，`4` 分对应主会（Main），`5` 分建议考虑 Outstanding / Best Paper（`4.5` 与 `5` 分须给出明确推荐理由）。最终录用与奖项由 SAC/PC 综合终稿裁定（参见 [ACL 奖项政策](https://www.aclweb.org/adminwiki/index.php/ACL_Conference_Awards_Policy)）。
- **第 9 页必填 `Limitations` 的作用**：ACL 要求在第 8 页正文之后单列 `Limitations`（不计入 8 页正文限额）。具体、诚实、有定量边界支撑的局限性分析直接提升 Soundness 评价。

## 同领域 ACL 获奖论文参照

1. **Liu 等（ACL Outstanding Paper，*Rethinking the Role of Prompting Strategies in LLM Test-Time Scaling: A Perspective of Probability Theory*）**：以简洁概率模型打破“高 `pass@1` 复杂提示词在大采样预算下依然占优”的惯常认知，体现单主线理论洞察的力量。
2. **Chen 等（[ACL 2026 Outstanding Paper `CURE`](https://aclanthology.org/2026.acl-long.1321.pdf)）**：在 MATH-500 与 OlympiadBench 上同时报告准确率、生成 token 与端到端墙钟延迟（原文表 3 与表 8 显示节省 token 未必自动带来延迟下降），印证了 **“必须把调用数、token 账单与真实端到端等待耗时同表拆解”** 的评审高标准。

## 对 `SharpPar` 主线写作的四条硬纪律（路径一 · ACL 8 页正文）

1. **通用无损并行主轴 + 自然引入**：全文以 **`Sharp Bound on Overshoot-Free Parallelism`**（`Safe Lookahead Radius` $d^*$、`Maximum Safe Batch Size` $b^*$）与 **`SharpPar`** 为核心主轴，自然引入 `SharpPar`（切忌生硬展开），把主流外部停止器（`VoteLock`/`ASC`/`ESC-Sliding`/`ReASC`/`CISC`）与白盒 `DeepConf` 置于主实验地位，将选择性解耦（$D_t \neq J_t$）与三层信息格 $\text{Static-Safe} \le \text{Leader-Safe} \le \mathbf{SharpPar}$ 作为解释信息下界的理论深度支点。
2. **零内部代号泄漏**：正文、图表与标题一律使用正式学术命名（`SharpPar`、`Static-Safe`、`Leader-Safe`、`Serial-Exact`、`Naive-Batch`、`Seq-Select`、`Exact-Select`、`AIME-Frontier-80/60`、`AIME-HMMT'25`、`CompMath-911`、`Omni-Horizon-60`、`MathMix-300`），严禁出现研发阶段编号或内部切片缩写。
3. **费用与延迟全口径透明**：旗舰表（`AIME-Frontier-80` 与 `AIME-Frontier-60`）同列展示派发调用数、过冲违例、同步轮次、单题墙钟等待（Mean / P50 / P95）、含重试废料总 token 与实际计费 USD，并用 `[1, 10, 10, 1]` 反例诚实区分同步轮次最优与随机墙钟耗时。
4. **善用第 9 页 `Limitations` 承载系统与理论边界**：集中直陈（a）不可撤回同步批模型（商业 API / 协议级零浪费下界）与本地流式 abort 及附录 `Async-SlotPool` 的互补关系，（b）开放文本问答通用裁判不可分（`HotpotQA-200`）与 `Corollary 1a`，（c）严格因果在线评分前提。
