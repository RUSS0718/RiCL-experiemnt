# RiCL Experiment（v0.3 单仓整合 · 算法 + 实验 + 论文真源）

**RiCL**（`RUSS0718/RiCL-experiemnt`）现为 **RiCL v0.3 全部单题推理内核、反事实证伪、Trustworthy 评测、A5 受控因果归因与论文实验的统一单仓**；推送与复现只需围绕本仓进行（`Challenge-Cup-2026` 保留为历史 `v0.1/v0.2` 归档锚点，`RiCL-home` 仅保留顶层导航）。

> 方法规格与 `T0–T9` 路线见 [docs/METHOD_ALIGNMENT_v0.3.md](docs/METHOD_ALIGNMENT_v0.3.md)；论文叙事见 [docs/PAPER_STORY_ACL2027.md](docs/PAPER_STORY_ACL2027.md)；完整文档分级索引见 [docs/README.md](docs/README.md)。

---

## 1. 仓库目录结构

```text
RiCL_experiment/
├── src/ricl_experiment/
│   ├── runtime/                 # ✅ RiCL v0.3 通用单题内核（M1 4档L1 AST沙箱/首错后隔离L2 + M2 双轨CF + M3 全局修复控制 + 6项消融 + 本地vLLM桥接）
│   ├── evaluation/              # ✅ closed-answer-v1 确定性核对 + trustworthy.py（Risk–Coverage / AURC / Silent Error / LTT-RISC / Bootstrap CI）
│   ├── datasets/                # 固定 revision 快照校验与防泄漏分层抽样
│   ├── ccl_replay.py            # ✅ A5 同检查点受控因果回放引擎（harvest + CCL-Consensus C0–C3 + CCL-Failure T0–T5 + Pilot-80 构建）
│   ├── track1.py                # 基准池加载、答案归一化、统一曲线/帕累托评测
│   ├── track1_phase_a.py        # Track 1 摸底筛选与难度分层
│   └── track1_phase_c.py        # 同预算基线对比、Budget-SC、断点恢复与时间分片调度
├── scripts/
│   ├── run_track1_exp35.py      # 主线评测 CLI（phase-c / phase-c-b1sc / budget-sc / trustworthy-eval / eval-plot）
│   ├── run_a5_ccl.py            # ✅ A5 离线因果归因 CLI（build-pilot / harvest / ccl-consensus / ccl-failure）
│   ├── pack_colab_bundle.py     # ✅ 单仓 Colab Tarball 打包脚本
│   ├── colab_vllm_setup.py      # ✅ Colab GPU 本地 vLLM OpenAI-compatible 服务端启动器
│   └── colab_vllm_runner.py     # ✅ Colab 分片断点续跑脚本（max_wall_seconds + drivePush）
├── results/
│   └── track2-frozen200/        # ✅ 只读归档：Track 2 冻结 200 题基准 + 双模型最终结果与审计快照
├── docs/                        # ✅ 含 METHOD_ALIGNMENT_v0.3.md、PAPER_STORY_ACL2027.md、归因报告与历史归档
├── tests/                       # 离线单元测试（test_runtime_track1.py / test_trustworthy.py / test_ccl_replay.py 等）
├── data/                        # (gitignored) 本地数据集快照、track3-pilot80 等
└── artifacts/                   # (gitignored) Colab 打包、逐题运行轨迹与离线分析报告
```

---

## 2. 实验推进顺序与各阶段作用

1. **Stage 0 · Motivation Study（前导实证诊断）**：
   - **MS1（主证据）**：ProcessBench `20` 条含错轨迹双盲依赖分析，证明错误传播（`61/103`）与独立可复用命题（`33/131`）并存。
   - **MS2-A（辅助动机）**：证明普通前缀打分器仍给 `5/32 (15.6%)` 含明确错误的轨迹打高分。
   - *历史探索止损归档*：`MS2-B / MS3-A / MS3-B`（早期 `max_tokens=2000` 空正文与跨代修复天花板）保留为工程与方法论教训，不直接进入论文正文。详情见 [docs/motivation-study-report.md](docs/motivation-study-report.md)。
2. **Stage 1 · Track 1 Dev-30（探索与缺陷收敛 · `#35`）**：
   - 切换至同模型 On-Policy 竞赛难题，完成 5 基线同总预算框架、双模型运行器与答案评估兼容修复（PR `#37–#39`）。
3. **Stage 2 · Track 2 Frozen-200（双模型冻结验证 · `#35` / PR `#40`）**：
   - 在隔离 Track 1 的 `200` 题冻结集上完成 `DeepSeek-V4.1-Flash` 与 `Qwen/Qwen3-14B` 全量 `B1-SC / B2 / B3 / B4 / RiCL_v0.2` 对比（`0` Phase C `provider_error`）。
   - 完整数据与结论：[docs/track2-frozen200-report.md](docs/track2-frozen200-report.md)
   - 逐题败因与 `prune_graph()` / `consensus_passed` 深度归因：[docs/track2-frozen200-attribution.md](docs/track2-frozen200-attribution.md)
4. **Stage 3 · RiCL v0.3 单仓攻关（进行中 · `T0–T9`）**：
   - 本仓已整合并实现全部 `M1+M2+M3` 核心内核（[runtime/](src/ricl_experiment/runtime/)）、Trustworthy 指标体系（[trustworthy.py](src/ricl_experiment/evaluation/trustworthy.py)）、A5 同检查点受控因果回放（[ccl_replay.py](src/ricl_experiment/ccl_replay.py)）与 Colab vLLM 桥接脚本；详细规划见 [docs/METHOD_ALIGNMENT_v0.3.md](docs/METHOD_ALIGNMENT_v0.3.md) 与 [docs/PAPER_STORY_ACL2027.md](docs/PAPER_STORY_ACL2027.md)。

---

## 3. 快速开始（当前主线 CLI）

```powershell
# 1. 环境同步与离线回归测试
uv sync --frozen
$env:OPENBLAS_NUM_THREADS = "1"; $env:OMP_NUM_THREADS = "1"
uv run pytest
uv run ruff check .

# 2. 查看 Track 1/2 主实验编排入口
uv run python scripts/run_track1_exp35.py --help
```

运行外部强模型 API 默认使用 `https://eo.aigcpro.org`，凭据读取 Windows 用户环境变量 `API_KEY_GUO`（严禁写入仓库），候选模型为 `deepseek-v4.1flash`、`minimax-m3.1-flash`、`mimo-v2.6-pro`（批跑默认含 `--provider-retry-passes 2` 批次后 `provider_error` 审计重跑）；Colab 本地 vLLM 使用 `http://127.0.0.1:8000/v1`。历史 `track2-frozen200` 旧端点参数与冻结 SHA 见 [docs/track2-frozen200-report.md](docs/track2-frozen200-report.md)。

*(历史单样例 `ms2` / `ms3` / `prepare` CLI 仍完整保留以支持离线复现，操作说明见 [docs/dataset-manifests.md](docs/dataset-manifests.md) 与 [docs/README.md](docs/README.md)。)*
