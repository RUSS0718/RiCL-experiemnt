# RiCL vNext · Final Motivation Study Decision Report

**Status:** ARCHIVED / CLOSED (2026-12-07) · Archive Tag: `archive/ricl-vnext-ms-20261207`（4 个方向 A/B/C/D 均已按门禁收口：A 在 `MS-Audit` 撤销原 `MSA1` PASS 后与 `MSA2` 一并归档，B/C/D 保持 `HOLD/STOP`）  
**Date:** 2026-12-07  
**Branch:** `research/ricl-vnext-ms`  
**Model & Gateway:** `glm-5.3-flash` @ `tokenrhythm.studio` (`reasoning_effort=low`, hidden `reasoning_content` discarded)  
**Total Audited Spend:** `4,428` / `8,000` LLM calls (`5,831,890` tokens), **`$1.8123`** / `$25.00` global ceiling.

---

> **[MS-Audit 勘误与更新（2026-12-07）]**：零调用离线审计（详见 [MS_AUDIT_REPORT.md](MS_AUDIT_REPORT.md)）确认原 `MSA1_pilot48` 的 `PASS` 门禁受 `metrics.py` 分歧数统计 Bug（P0-1）与空串 Donor 污染（P0-8）影响，按主指标 `same_wrong` 真实分歧任务数重算后 **已正式撤销 PASS 并更正为 `FAIL`**（`Raw`: `C-D` 仅 `4` 题分歧、`C-I` `8` 题且方向相反；修复 P0-7 归一化假阴性后的 `Norm-Audited` 口径：`C-D` 仅 `3` 题分歧、`C-I` `7` 题且方向相反，`wrong_donor` 有效样本仅 `n=9~11` 而非 `35`）。此外，剔除 P0-7 评测假阴性后，`MSA2_pilot24` 全臂最高真实 `Selection Failure` 仅为 `8.33%`（`A2-I`: `2/24`，`A2-F`: `0/24`），主瓶颈仍为 `Generation Failure (29%–50%)`。

## 1. Protocol Section 8.2 Decision Matrix

| 方向 | 核心现象（MSx1） | 最小机制（MSx2） | 独立复验（MSx3） | 最大竞争工作差异 | 真实总成本 | 最终决策 |
|---|---|---|---|---|---|---|
| **A: Provenance-Aware Sharing** | **FAIL（原 PASS 已由 MS-Audit 撤销）**（`MSA1_pilot48`, N=48: 真实 `same_wrong` 分歧 `C-D` 仅 `3–4` 题 `< 10` 门禁） | **FAIL**（`MSA2_pilot24`, N=24: `A2-S` vs `A2-F` acc `-8.33 pp`, `A2-S` == `A2-E`） | `NOT_RUN`（stopped at A1/A2 gate） | Multi-agent debate / sycophancy & correlated-error studies; `A2-E` (raw tool obs only) achieves lowest `same_wrong` (`8.33%`) without provenance graph gating | `1,989` calls（超 `1,200` 方向上限 `+789`） / `2.99M` tok / **`$1.1240`** | **NO-GO / 撤销原 MSA1 PASS**；`k=3` 数学设定的真实 `Selection Failure` 仅 `0%–8.33%` |
| **B: Recoverability-Aware Execution** | **INCONCLUSIVE** (`MSB1_pilot24` N=4; `MSB1_v2` N=4; `MSB1_ci2` N=7/40 triggers `< 10`, though conditional `B1-E` `35.7%` > `B1-C` `14.3%`) | `NOT_RUN` (trigger count `< 10` gate) | `NOT_RUN` | AgentRewind, Rollback-Induced Reflection (RIR); conditional scope heterogeneity visible (`+21.43 pp`), blocked on low trigger density (`17.5%`) in single-file coding | `1,142` calls / `1.57M` tok / **`$0.4056`** | **HOLD / ARCHIVE** on BigCodeBench (requires true multi-file failing env e.g. SWE-bench Docker) |
| **C: Hypothesis-Discriminative Active Exploration** | **INCONCLUSIVE / FALSIFIED MECHANISM** (`MSC1_pilot24` N=5; `MSC1_ci2` N=5/40 triggers; `C1-Probe` == `C1-Masked` at `40.0%`, `act_chg = 0/10`) | `NOT_RUN` | `NOT_RUN` | Bayesian EIG / VoI debugging agents; masked probe control shows `0 pp` information effect and `0%` action-family switching | `471` calls / `0.46M` tok / **`$0.0981`** | **FAIL / STOP** (diagnostic probes did not alter committed action families) |
| **D: Self-Evolving Intervention Policies** | **INCONCLUSIVE / HOMOGENEOUS OPTIMUM** (`MSD1_pilot26` N=5; `MSD1_ci2` N=10/45 triggers `< 15`, `CONTINUE` `45%` beats `REPLAN` `15%` & `RESTART` `25%` in all 3 buckets, `CV = +0.00 pp`) | `NOT_RUN` | `NOT_RUN` | Contextual bandits (LinUCB/TS) & sentinel policies; no state-dependent heterogeneity observed (`n_distinct_best=1`) | `822` calls / `0.81M` tok / **`$0.1833`** | **FAIL / STOP** (`CONTINUE` uniformly dominates across observable state buckets) |

---

## 2. Detailed Evidence Synthesis per Direction

### Direction A (`MSA1_pilot24` → `MSA1_pilot48` → `MSA2_pilot24`)
1. **Real Problem Confirmed (`MSA1_pilot48`, N=48, 100% coverage):**
   - Sharing the *same* unverified donor hypothesis (`A1-C`) yielded `14.58%` majority same-wrong consensus vs. `8.33%` when agents received *distinct* independent donors (`A1-D`), a **`+6.25 pp`** increase (95% bootstrap CI `[0.00, +12.50] pp`, `28` discordant tasks).
   - In the post-hoc wrong-donor subgroup (`n=35`), `A1-C` vs `A1-D` widened to **`+8.57 pp`** (`17.14%` vs `8.57%`).
   - `A1-D` achieved the highest accuracy (`52.08%`) and coverage (`pass@3 = 59.38%`) while preserving wrong-answer entropy (`0.2919` vs `0.2146` in `A1-C`).
   - *Nuance recorded honestly:* Independent no-sharing (`A1-I`) had lower single-agent accuracy (`38.19%`) and higher same-wrong (`20.83%`) than `A1-C` (`46.18%` / `14.58%`), meaning sharing improved overall competence while same-source sharing hurt relative to multi-source sharing.
2. **Mechanism Falsified (`MSA2_pilot24`, N=24, `run_python_calc` enabled):**
   - Full sharing (`A2-F`) achieved **`62.50%`** aggregated accuracy (`same_wrong = 20.83%`); random filtering (`A2-R`) achieved **`60.87%`** (`same_wrong = 12.50%`).
   - Provenance-gated sharing (`A2-S`) dropped to **`54.17%`** (`S - F = -8.33 pp`, `same_wrong = 16.67%`), **identical** in accuracy to raw-tool-only sharing (`A2-E`: `54.17%`, `S - E = 0.00 pp`) and independent (`A2-I`: `54.17%`).
   - Notably, simple **`A2-E` (share verified raw tool observations only, keep hypotheses private)** reduced `same_wrong` to the lowest level across all arms (**`8.33%`** vs `20.83%` in `A2-F`, `-12.50 pp`) and matched `A2-S` accuracy without any provenance-graph gating complexity.
   - **Verdict:** Under protocol section 3.2, `MSA2` **FAIL**ed because `A2-S` did not beat `A2-E` or `A2-R` and lost `-8.33 pp` accuracy vs `A2-F`. Direction A mechanism development is stopped.

### Direction B (`MSB1_pilot24` → `MSB1_v2` → `MSB1_ci2`)
1. **Trigger Rate Bottleneck & Silent Failures:**
   - Under Regime-1 (`1` public `test_*` method), `36/40` tasks passed `public_check` despite `15/40 (37.5%)` failing hidden tests (`y_env=1, y_true=0`).
   - Even after upgrading to Regime-2 (`half_multitest_v2`, `2–6` public tests), `glm-5.3-flash` still passed public checks on `33/40` tasks, yielding only **`7/40 (17.5%)`** natural triggers (`< 10` gate).
2. **Conditional Signal (Exploratory Only):**
   - On the `7` triggered checkpoints in `MSB1_ci2`, `B1-E` (early clean rollback) reached **`35.71%`**, `B1-R` (replan) **`28.57%`**, and `B1-F` (restart) **`28.57%`** vs. `B1-C` (continue) **`14.29%`** (`B1-E - B1-C = +21.43 pp`, debiased R1/R2 oracle `+14.29 pp`, optimal actions split across `B1-E`/`B1-R`/`B1-F`).
   - **Verdict:** Stopped as `INCONCLUSIVE` due to insufficient trigger density (`7 < 10`) on single-file BigCodeBench tasks; cannot justify a generic recovery paper without a true long-horizon multi-file failing benchmark (e.g., Linux Docker SWE-bench).

### Direction C (`MSC1_pilot24` & `MSC1_ci2`)
- Across both regimes (`N=5` triggers each, `100%` valid discriminative probe construction), **`C1-Probe` (`20%` / `40%`) exactly tied the masked-output control `C1-Masked` (`20%` / `40%`)**, i.e., `Y_probe - Y_masked = +0.00 pp`, and **committed `action_family` switches were `0/10 (0.0%)`**.
- **Verdict:** Clean empirical refutation of the active-probe hypothesis in this domain; **STOP**.

### Direction D (`MSD1_pilot26` & `MSD1_ci2`)
- Under Regime-2 (`10` triggered checkpoints × `3` actions × `2` repeats = `60` recovery runs across `3` distinct observable state buckets), **`CONTINUE` dominated in every single state bucket** (`45.0%` `Y_true` / `+0.2914` net utility vs `RESTART` `25.0%` / `+0.1001` and `REPLAN` `15.0%` / `-0.0170`).
- Grouped CV gain over strongest fixed action was **`+0.00 pp`** and split-half debiased oracle regret was **`-30.00 pp`**.
- **Verdict:** No learnable state heterogeneity; **STOP**.

---

## 3. Protocol Weighted Comparison & Final Recommendation

Per Protocol Section 8.2, **hard disqualifiers (failing MSx2 or missing MSx1 sample gates) cannot be compensated by weighted scores**:

| Criterion (Weight) | A | B | C | D |
|---|---:|---:|---:|---:|
| Real Problem Evidence (30%) | High (`MSA1` PASS: `+6.25/+8.57 pp`) | Conditional (`+21.43 pp` on N=7, low trigger `17.5%`) | Refuted (`act_chg=0/10`, `P-M=0`) | Refuted (`n_distinct_best=1`) |
| Mechanism vs Strong Baseline (30%) | **Hard Fail** (`A2-S` == `A2-E`, `< A2-F`) | Not Run | Not Run | Not Run |
| Independent Recheck (20%) | `NOT_RUN` | `NOT_RUN` | `NOT_RUN` | `NOT_RUN` |
| Novelty vs Prior Work (15%) | Empirical `C vs D` & `A2-E` observation | Needs multi-file env | Low | Low |
| Engineering & Budget Feasibility (5%) | High | Blocked on Docker SWE-bench | High | High |
| **Protocol Gate Outcome** | **FAIL at MSx2** | **INCONCLUSIVE (Env Trigger Cap)** | **FAIL / STOP** | **FAIL / STOP** |

### Final Decision (No-Go on All Four vNext Architectures As-Is; Pivot Recommendation)

1. **Primary Pivot Recommendation (Option 1 — Direction A Empirical/Simplification Reframe, or Archive):**
   - Do **not** build a complex provenance-graph system (`A2-S`), as our controlled ablation proved `A2-S` underperforms full sharing (`-8.33 pp`) and offers zero gain over simple **raw-tool-only sharing (`A2-E`)**, which already achieves the lowest correlated error (`8.33%`).
   - **Recommended next step if pursuing Direction A:** Publish/pivot toward the clean empirical finding (*same-source vs. multi-source donor correlation* `A1-C` vs `A1-D` and *tool-observation-only sharing* `A2-E` vs `A2-F` tradeoff) on a harder multi-step tool environment where `A2-E` can also avoid `A2-F`'s aggregation drop, rather than complex provenance gating.
2. **Backup Option (Direction B — Environment Migration Only):**
   - Only pursue Direction B if relocated to a **Docker-enabled Linux SWE-bench** environment where natural multi-step failure rates exceed `50%` (since ALFWorld/Docker were blocked on this Windows host and single-file BigCodeBench yielded only `17.5%` public triggers).
3. **Hard Rejects:** Permanently retire **Direction C** (zero action switching, zero gain over masked control) and **Direction D** (fixed `CONTINUE` uniformly optimal across state buckets) for this task class.

---

## 4. Reproducibility & Traceability

- All runs are fully reproducible offline without API keys via:
  - `uv run --no-sync python scripts/run_vnext_ms.py analyze --run-id <RUN_ID> --offline`
  - `uv run --no-sync python scripts/run_vnext_ms.py decide --all --offline`
- Consolidated direction reports: [G0_REPORT.md](G0_REPORT.md), [MSA_REPORT.md](MSA_REPORT.md), [MSB_REPORT.md](MSB_REPORT.md), [MSC_REPORT.md](MSC_REPORT.md), [MSD_REPORT.md](MSD_REPORT.md).
- Raw ledgers, traces, isolated evals, and plots reside under `artifacts/vnext/<RUN_ID>/` (`G0_smoke`, `MSA1_pilot24`, `MSA1_pilot48`, `MSA2_pilot24`, `MSB1_pilot24`, `MSB1_v2`, `MSB1_ci2`, `MSC1_pilot24`, `MSC1_ci2`, `MSD1_pilot26`, `MSD1_ci2`).
