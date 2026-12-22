# SharpPar 的 ACL 评审与奖项标尺备忘

## 官方评审与评奖标准

- **论证严谨性（Soundness）与研究吸引力（Excitement）分列评分**：[ARR 评审表](https://aclrollingreview.org/reviewform)将两项分开评估。Soundness 检验核心主张是否有严密推导或零漏洞实验支撑、评估口径是否无泄漏；Excitement 来自推翻领域普遍隐含假设的反直觉发现，或对推理成本与真实延迟的实质性突破。
- **推荐分锚点**：[ARR 总评](https://aclrollingreview.org/reviewform)中 `3` 分对应 Findings，`4` 分对应主会（Main），`5` 分建议考虑 Outstanding / Best Paper（`4.5` 与 `5` 分须给出明确推荐理由）。最终录用与奖项由 SAC/PC 综合终稿裁定（参见 [ACL 奖项政策](https://www.aclweb.org/adminwiki/index.php/ACL_Conference_Awards_Policy)）。
- **第 9 页必填 `Limitations` 的作用**：ACL 要求在第 8 页正文之后单列 `Limitations`（不计入 8 页正文限额）。具体、诚实、有定量边界支撑的局限性分析直接提升 Soundness 评价。

## 同领域 ACL 获奖论文与关键竞品参照

1. **Liu 等（ACL Outstanding Paper）**：以简洁概率模型打破惯常认知，体现单主线理论洞察的力量。
2. **Chen 等（[ACL 2026 Outstanding Paper `CURE`](https://aclanthology.org/2026.acl-long.1321.pdf)）**：同时报告准确率、生成 token 与端到端墙钟延迟，印证 **“必须把调用数、token 账单、估算耗时与真实端到端等待耗时严格分列”** 的评审高标准。
3. **关键近作防线（Related Work 必须正面切分）**：
   - **`Li & Li (2026)`（[arXiv:2610.01014](https://arxiv.org/abs/2610.01014), *From Discovery to Decision*）**：纯投票固定预算下的终层赢家锁定与微批执行。`SharpPar` 的独立空间在于保持任意给定串行停止器（含非终层早停与外部规则）的首停位置、选择性拒答解耦（$D_t \neq J_t$）、信息充分性/最小性与相变、三条非平凡失效边界及实机 USD/白盒正交复合。
   - **`ReASC`（[ACL Findings 2026](https://aclanthology.org/2026.findings-acl.1085/) App. G.6）**：原论文已测批大小 `B=4` 并行生成；正文直接补入 `B=4` 同口径对照（固定批过冲 `67.5%–70.0%` vs `SharpPar` `0%` 过冲且省 `6.29–6.76` 轮）。

## 对 `SharpPar` 主线写作的四条硬纪律（路径一 · ACL 8 页正文）

1. **极值覆盖与共享归约为理论核心 + 保留 `SharpPar` 主角**：以 *How much parallelism does early stopping actually allow?* 破题，把 **Theorem 1** 明确表述为 *shared reduction from exact parallel scheduling to extremal stopping queries*（族内共用同一对闭式极值探针，重点论证极值后缀覆盖与三条非平凡失效边界；有界权重必要性仅用 2 行 Remark），并自然引入 `SharpPar`。
2. **单步—递归信息分离 + 零口径错配 + 显式忠实度分档**：以任意正整数 $L \ge 1$ 的带标签伏击构造证明固定 Top-$L$ 截断与匿名排序直方图均**不充分**，而带标签候选权重映射 $\{c \mapsto S_c\}$ 是一个**充分**右同余实现（不排除剪枝死簇等等价无损压缩）；严禁把 `Naive-Count` 的 `181/204 = 88.7%` 批大小差异误报为固定批 `Naive-Batch` 的停止失配（真实过冲 `78/80 = 97.5%` / `57/60 = 95.0%`）；外部规则主表将 `ESC-Block` 标为 **`Native`**、`ESC-Sliding` 标为 **`Adapted`**，`ASC` 引文年份为 **EMNLP 2023**，`Causal-CISC` 仅取零填充 `AIME-Frontier-80`。
3. **费用、延迟、状态归因与白盒估算全口径透明**：旗舰表同列展示实机在线墙钟、含重试总 token 与实际 USD；信息格表分开报告 `Seq-Select(0.45)` **实机 `0/204`（`2.55` 轮, `900.3s`）** 与 **完整轨迹回放 `0/199`（`2.488` 轮, `796.9s`）**，将纯 $W_2$ 收益归因于原生 `ASC Beta(1,1)` / `VoteLock` / `Exact-Select(0.35)` / `Seq-Select(0.35)`，而将 **`ReASC_LTT` 的 `3.313` 轮收益明确归因于规则专属额外状态 `(W_tot, n_valid)`**；白盒 `DeepConf` 统一 `H=32` 口径分配置报数，并显式标明为**单流吞吐模型估算墙钟时间**。
4. **善用第 9 页 `Limitations` 承载边界**：集中直陈不可撤回同步批模型与流式 abort/`Async-SlotPool` 互补、`HotpotQA-200` 通用裁判不可分与 `Corollary 1a`、严格因果权重前提与 `[1,10,10,1]` 轮次/墙钟区分。
