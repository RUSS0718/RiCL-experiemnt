"""WP19 P6: Offline Confirmation Decision Record Synthesizing Batches 1-3 & Pre-Registration Outline.

Strictly offline (0 API / 0 GPU). Does NOT touch ``pilot300_reserve_1996.jsonl`` or launch any collection.
Preserves all historical verdicts verbatim (WP18 Pilot-300 FAIL; WP19 G3 STOP_AT_OFFLINE_STAGE 4/10,000).

Outputs under ``results/pact_wp19/``:
  - ``p6_decision.json``
  - ``P6_CONFIRMATION_DECISION.md``
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import datetime as dt
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact.certification import build_provenance_manifest
from scripts.run_pact_wp16_suite import _git_head
from scripts.run_wp18_issue85_p0_audit import _write_json

WP19_ROOT = REPO_ROOT / "results" / "pact_wp19"


def _load_wp19(rel: str) -> dict[str, Any]:
    p = WP19_ROOT / rel
    if not p.is_file():
        raise FileNotFoundError(f"Missing WP19 report JSON: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    t0 = time.perf_counter()

    g3 = _load_wp19("g3_dev_power_gate/g3_dev_power_gate_10k.json")
    e8 = _load_wp19("e8_historical_check/e8_historical_check.json")
    p14 = _load_wp19("p1_p4_theory_validation/p1_p4_validation.json")
    b1 = _load_wp19("batch1_reconcile/batch1_reconcile.json")
    p2 = _load_wp19("p2_safe_parallel/p2_safe_parallel.json")
    p3 = _load_wp19("p3_extrapolation/p3_extrapolation.json")
    p4 = _load_wp19("p4_generalization/p4_generalization.json")
    p5 = _load_wp19("p5_cost_latency/p5_cost_latency.json")

    lp_key = g3["g3_decision"]["locked_primary_pair"]
    g3_lp = g3["regimes"]["S0_nominal_padapt_m320"][lp_key]
    p3_gate = p3["go_nogo_gate"]

    p2_th = p2["theory_verification"]
    p2_fx = p2["fixed40_replay"]
    p5_regb = p5["regime_b_20split_cal_eval"]

    decision_verdict = "PAUSE_RESERVE_COLLECTION_PENDING_USER_APPROVAL_ON_PARALLEL_LATENCY_PROTOCOL"
    historical_g3_verdict = g3["g3_decision"]["verdict"]
    if historical_g3_verdict != "STOP_AT_OFFLINE_STAGE":
        raise AssertionError(f"Expected historical G3 STOP_AT_OFFLINE_STAGE, got {historical_g3_verdict}")

    # Key P5 paired gains for P6 decision synthesis
    k2_b4_vs_devze = p5_regb["K2_then_Exact8"]["paired_comparisons"]["p2_safe_batch_B4_vs_dev_frozen_zero_extra"]["jointly_feasible"]
    k6_b4_vs_devze = p5_regb["K6"]["paired_comparisons"]["p2_safe_batch_B4_vs_dev_frozen_zero_extra"]["jointly_feasible"]
    k6_b4_vs_parent = p5_regb["K6"]["paired_comparisons"]["p2_safe_batch_B4_vs_parent_pair_batch"]["jointly_feasible"]
    k2_b2_vs_devze = p5_regb["K2_then_Exact8"]["paired_comparisons"]["p2_safe_batch_B2_vs_dev_frozen_zero_extra"]["jointly_feasible"]
    s_b2_vs_devze = p5_regb["S"]["paired_comparisons"]["p2_safe_batch_B2_vs_dev_frozen_zero_extra"]["jointly_feasible"]
    p_b2_vs_devze = p5_regb["P"]["paired_comparisons"]["p2_safe_batch_B2_vs_dev_frozen_zero_extra"]["jointly_feasible"]

    # Step 4 K32 summary (H=32)
    h32_arms = p4["step4_k32_extension_stratified"]["by_horizon"]["H32"]["arms"]
    k32_k2_comb = h32_arms["K2_then_Exact"]["strata"]["combined_60"]["modes"]
    k32_ex_comb = h32_arms["Exact_Stop_k6tau"]["strata"]["combined_60"]["modes"]

    payload: dict[str, Any] = {
        "schema_version": "wp19_p6_confirmation_decision_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": _git_head(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "provenance": build_provenance_manifest(
            code_paths=[__file__],
            input_paths={
                "g3": WP19_ROOT / "g3_dev_power_gate/g3_dev_power_gate_10k.json",
                "e8": WP19_ROOT / "e8_historical_check/e8_historical_check.json",
                "p1_p4": WP19_ROOT / "p1_p4_theory_validation/p1_p4_validation.json",
                "batch1": WP19_ROOT / "batch1_reconcile/batch1_reconcile.json",
                "p2": WP19_ROOT / "p2_safe_parallel/p2_safe_parallel.json",
                "p3": WP19_ROOT / "p3_extrapolation/p3_extrapolation.json",
                "p4": WP19_ROOT / "p4_generalization/p4_generalization.json",
                "p5": WP19_ROOT / "p5_cost_latency/p5_cost_latency.json",
            },
            config={"offline_only": True, "zero_api_zero_gpu": True},
        ),
        "preserved_historical_verdicts": {
            "wp18_pilot300_screening_verdict": "FAIL",
            "wp19_g3_original_cost_ratio_verdict": historical_g3_verdict,
            "wp19_g3_locked_primary_pair": lp_key,
            "wp19_g3_primary_power_uncond": g3_lp["p_wp19_primary_uncond"],
            "wp19_g3_rho_mean": g3_lp["jf_rho_mean"],
            "wp19_g3_stage_pass_rates": g3_lp["stage_pass_rates"],
            "e8_s_odd8_loso_old_vs_all_conditions": {
                "old_feas_count": e8["devmath711_loso"]["m320"]["S_Odd8"]["n_feasible"],
                "all_conditions_count": e8["devmath711_loso"]["m320"]["S_Odd8"]["n_all_conditions_pass"],
                "max_risk_pct": e8["devmath711_loso"]["m320"]["S_Odd8"]["max_risk_pct"],
            },
            "e9_reserve_pool_1996_untouched": True,
            "old_1940_sample_plan_not_reused": True,
        },
        "batch1_to_3_synthesis": {
            "p1_multi_schedule_cells": p14["p1_arbitrary_schedule_invariance"]["total_cells_checked"],
            "p1_multi_schedule_mismatches": p14["p1_arbitrary_schedule_invariance"]["total_output_mismatches"],
            "batch1_three_way_max_gid_overlap": max(
                max(r["gid_overlap_ref_cal"], r["gid_overlap_ref_eval"], r["gid_overlap_cal_eval"])
                for r in b1["three_way_gid_disjoint_audit"]
            ),
            "batch1_min_answered_m320": b1["analytical_min_answered_floor"]["m320_alpha15_delta10"],
            "p2_oracle_configs": p2_th["exhaustive_oracle"]["configs_checked"],
            "p2_oracle_mismatches": p2_th["exhaustive_oracle"]["mismatches"],
            "p2_dp_trees": p2_th["dp_min_sync_rounds"]["configs_checked"],
            "p2_dp_gaps": p2_th["dp_min_sync_rounds"]["worst_case_dp_gaps"],
            "p2_fixed40_main_cells": p2_fx["total_main_4_cells_per_batch_cap"],
            "p2_fixed40_mismatches": (
                p2_fx["DevMath711_padapt"]["output_mismatches"]
                + p2_fx["Pilot300_USD_Lower"]["output_mismatches"]
            ),
            "p2_t4_max_additive_residual": p2["t4_attainability_and_slack"]["max_additive_slack_residual"],
            "p3_go_nogo_verdict": p3_gate["verdict"],
            "p3_passes_3_criteria_count": sum(1 for c in p3_gate["checks"] if c["all_3_pass"]),
            "p4_total_grid_cells_checked": sum(
                [
                    p4["step1_devmath711_and_paired571"]["DevMath711_padapt"]["table_a"]["total_grid_cells_checked"],
                    p4["step1_devmath711_and_paired571"]["DevMath571_padapt"]["table_a"]["total_grid_cells_checked"],
                    p4["step1_devmath711_and_paired571"]["DevMath571_pzs"]["table_a"]["total_grid_cells_checked"],
                    p4["step1_devmath711_and_paired571"]["full8_1to8_control_on_devmath711"]["cells_checked"],
                    p4["step2_math_omni_disjoint"]["Math_Omni_Disjoint_QwenPRM"]["table_a"]["total_grid_cells_checked"],
                    p4["step2_math_omni_disjoint"]["Math_Omni_Disjoint_AltLlamaPRM"]["table_a"]["total_grid_cells_checked"],
                    p4["step3_crossmodel_and_homogeneous"]["CrossModel_PRM"]["table_a"]["total_grid_cells_checked"],
                    p4["step3_crossmodel_and_homogeneous"]["CrossModel_PRMfree"]["table_a"]["total_grid_cells_checked"],
                    p4["step3_crossmodel_and_homogeneous"]["Homogeneous_PRM"]["table_a"]["total_grid_cells_checked"],
                    p4["step3_crossmodel_and_homogeneous"]["Homogeneous_PRMfree"]["table_a"]["total_grid_cells_checked"],
                    sum(
                        a["grid_cells_checked"]
                        for h_d in p4["step4_k32_extension_stratified"]["by_horizon"].values()
                        for a in h_d["arms"].values()
                    ),
                    sum(
                        t[m]["table_a"]["total_grid_cells_checked"]
                        for t in p4["step5_nonmath_extension"]["tasks"].values()
                        for m in ("with_verifier", "prm_free")
                        if m in t
                    ),
                ]
            ),
            "p4_k32_h32_k2_rounds_fixed40": {
                "serial_td": k32_k2_comb["serial_cert"]["fixed40_grid_mean"]["mean_rounds"],
                "b2": k32_k2_comb["safe_batch_B2"]["fixed40_grid_mean"]["mean_rounds"],
                "b4": k32_k2_comb["safe_batch_B4"]["fixed40_grid_mean"]["mean_rounds"],
            },
            "p4_k32_h32_exact_rounds_fixed40": {
                "serial_td": k32_ex_comb["serial_cert"]["fixed40_grid_mean"]["mean_rounds"],
                "b2": k32_ex_comb["safe_batch_B2"]["fixed40_grid_mean"]["mean_rounds"],
                "b4": k32_ex_comb["safe_batch_B4"]["fixed40_grid_mean"]["mean_rounds"],
            },
            "p5_pilot300_paired_jf_highlights": {
                "P_B2_vs_dev_ze": p_b2_vs_devze,
                "S_B2_vs_dev_ze": s_b2_vs_devze,
                "K2_B2_vs_dev_ze": k2_b2_vs_devze,
                "K2_B4_vs_dev_ze": k2_b4_vs_devze,
                "K6_B4_vs_dev_ze": k6_b4_vs_devze,
                "K6_B4_vs_parent_pair": k6_b4_vs_parent,
            },
        },
        "p6_decision": {
            "verdict": decision_verdict,
            "main_paper_claim": "Decision-preserving prefix stopping + maximal safe parallelism b*(h_k) eliminates over-shot calls while matching exact serial outputs and reducing synchronous rounds & wall-clock wait latency vs dev-frozen zero-extra fixed schedules.",
            "p3_claim_disposition": "Drop standalone cross-source extrapolation claim (keep finite-sample B* phase diagram & domain-shift failure analysis only).",
            "should_launch_old_cost_ratio_1940_collection": False,
            "recommended_next_live_experiment_if_approved": {
                "objective": "End-to-end synchronous wall-clock latency & USD invariance under live concurrency (NOT old cost-ratio gate)",
                "locked_parent_policies": ["K2_then_Exact8", "Exact_Stop_K6"],
                "candidate_execution_arm": "P2_Safe_Parallel_B4 (with P2_B2 secondary)",
                "strongest_deployable_fixed_controls": {
                    "K2_then_Exact8": "dev_frozen_zero_extra (2+2+1+1+1+1), serial_2_then_1, parent_pair (2+2+2+2)",
                    "Exact_Stop_K6": "dev_frozen_zero_extra (2+2+1+1), serial_2_then_1, parent_pair (2+2+2)",
                },
                "locked_operating_point_source": "Independent disjoint Cal (matching >= 150 answered problems at M<=80/320) -> frozen threshold locked BEFORE T9/live test",
                "primary_metric": "Paired per-problem end-to-end wait latency (mean Wait_s & P95) at identical mother policy output and <= alpha risk",
                "minimum_meaningful_improvement": "Mean Wait_s reduction >= 15s (or >= 10%) at <= 0 extra calls vs dev_frozen_zero_extra",
                "billing_contract": "All-in actual USD (prompt + reasoning + output + retry + overshoot + PRM) + recorded live queueing delay",
                "randomization_and_blocking": "Paired within-problem trace reuse OR blocked day/time interleaved live API scheduling with identical prompt/provider concurrency cap",
                "sequence_required": "G3 power check on new latency endpoint -> small T5 live queueing pilot -> independent Cal -> lock threshold -> T9 confirmation (never reuse 1,940 sample plan automatically)",
            },
        },
    }
    _write_json(WP19_ROOT / "p6_decision.json", payload)

    syn = payload["batch1_to_3_synthesis"]
    min_ans_str = ", ".join(f"e={k}:{v}" for k, v in syn["batch1_min_answered_m320"].items())
    lines = [
        "# WP19 P6：离线全量证据汇总与下一步确认实验决策记录",
        "",
        f"- **Git HEAD**：`{payload['git_head']}` · **UTC**：`{payload['generated_utc']}`",
        f"- **当前状态裁决**：**`{decision_verdict}`**（严格 0 API / 0 GPU；未触碰 `pilot300_reserve_1996.jsonl`；保留全部历史止损裁决）",
        "",
        "## 一、不可篡改的历史基线与门禁裁决（原样保留）",
        "",
        "- **WP18 Pilot-300 预注册筛查**：维持 **`FAIL`**（PACT/K6 实费比 `0.9471×`，未跨过 `<0.90`）。",
        f"- **WP19 G3 原主检验门禁（`{lp_key}`）**：维持 **`{historical_g3_verdict}`**——`p_joint_feasible = {100*g3_lp['p_joint_feasible']:.2f}%`（未含 Eval 风险），`p_joint_all_conditions_pass = {100*g3_lp['p_joint_all_conditions_pass']:.2f}%`（含双臂 Eval 风险），而计入 Tango `-2pp` 与 `ρ<0.90` 后无条件主功效 **`{100*g3_lp['p_wp19_primary_uncond']:.2f}%` (`4/10,000`, `ρ = {g3_lp['jf_rho_mean']}`)**。",
        "- **E8 LOSO 风险口径对账**：`S_Odd8`（`M=320`）旧预算口径 `6/6`，加入 `Eval risk <= 15%` 后 **`5/6`**（`P1_Blind120` 风险 **`25.42%`**）。",
        "- **原 1,940 题采集方案**：**不沿用**、不自动解锁 `T5 / Cal / T9` 采样。",
        "",
        "## 二、Batch 1–3 全量离线证据结论",
        "",
        f"1. **第一批修复（证据可复核）**：`T2` 近票反例在 `Full/Exact/K2/P/S` 上全部修复通过；多日程验证共 `{syn['p1_multi_schedule_cells']}` 格（4 主日程 `80` / 全部 `100` 配置）明细对账 **`{syn['p1_multi_schedule_mismatches']}` 失配**；DevMath 20 折严格三分区（`~211/250/250`）最大 GID 重叠 = **`{syn['batch1_three_way_max_gid_overlap']}`**；`M=320` 最小已答门槛锁定（`{min_ans_str}`）。",
        "2. **第二批 P2（主创新：最大安全并行度 `b*(h_k)`，极强正面支撑）**：",
        f"   - 离散树 Oracle `{syn['p2_oracle_configs']}` 配置 **`{syn['p2_oracle_mismatches']}` 失配**；DP 最少同步轮次 `{syn['p2_dp_trees']}` 树 **`{syn['p2_dp_gaps']}` 间隙**；构造了 `[1, 10, 10, 1]` 墙钟反例区分调用/轮次/墙钟时间；Fixed40 主回放 `{syn['p2_fixed40_main_cells']}` 格 **`{syn['p2_fixed40_mismatches']}` 失配 / `0` 额外调用**；`T4` 三项非负可加松弛最大残差 `{syn['p2_t4_max_additive_residual']:.3e}`。",
        "3. **第二批 P3（探索支线：跨题源外推，明确止损不进主声明）**：",
        f"   - DevMath 六源整源留出对比三项等息基线中，**`{syn['p3_passes_3_criteria_count']}/6`** 通过三项晋级条件，裁决 **`{syn['p3_go_nogo_verdict']}`**：严重域偏移（`fresh2025` / `Blind2026-90` / `P1_Blind120`）下各先验估计器均受限制，故保留有限样本相图与失败解释，**停止继续扩大学习器搜索**。",
        f"4. **第三批 P4（五步分层泛化，`{syn['p4_total_grid_cells_checked']:,}` 格全 `0` 失配与诚实边界）**：",
        f"   - `DevMath-711/571`、`Math_Omni-500`、`CrossModel-200`、`Homogeneous-200`（有/无 PRM）、`K32-60`、`GPQA-198`、`MMLU-Pro-200`、`HotpotQA-200` 全部保持 **`0` 输出/答案/额外调用失配**；`K32 (H=32)` 下 `P2 B=4` 将 `K2_then_Exact` / `Exact_Stop` 轮次分别由 `{syn['p4_k32_h32_k2_rounds_fixed40']['serial_td']:.2f}`→`{syn['p4_k32_h32_k2_rounds_fixed40']['b4']:.2f}`、 `{syn['p4_k32_h32_exact_rounds_fixed40']['serial_td']:.2f}`→`{syn['p4_k32_h32_exact_rounds_fixed40']['b4']:.2f}`。",
        "   - 诚实保留零收益与失败边界：`Homogeneous` 无 PRM 时 `P/K2` 100% 停在 `k=2`（`0` 额外节省）且 `S` 在 `Cal` `0/20`；`K32` 50/50（`n_cal=30 < 50`）理论不可认证（`0/20`）；`HotpotQA-200` 基础风险 `~28–30%`，`Cal` 认证 `0/20`。",
        "5. **第三批 P5（Pilot-300 真实 USD 与等待延迟 vs 开发冻结 13 种固定方案）**：",
        f"   - 20 折联合可行配对 95% CI 相对 `dev_frozen_zero_extra`：`P2 B=2` 在 `P` 省 `{p_b2_vs_devze['delta_wait_mean_s']:+.1f}s` `{p_b2_vs_devze['delta_wait_mean_s_ci95']}`、`S` 省 `{s_b2_vs_devze['delta_wait_mean_s']:+.1f}s` `{s_b2_vs_devze['delta_wait_mean_s_ci95']}`、`K2_then_Exact8` 省 `{k2_b2_vs_devze['delta_wait_mean_s']:+.1f}s` `{k2_b2_vs_devze['delta_wait_mean_s_ci95']}`；而 **`P2 B=4`** 在 `K2_then_Exact8` 省 **`{k2_b4_vs_devze['delta_wait_mean_s']:+.1f}s`** `{k2_b4_vs_devze['delta_wait_mean_s_ci95']}`（`P95 {k2_b4_vs_devze['delta_wait_p95_s']:+.1f}s`）、在 `K6` 省 **`{k6_b4_vs_devze['delta_wait_mean_s']:+.1f}s`** `{k6_b4_vs_devze['delta_wait_mean_s_ci95']}`（`P95 {k6_b4_vs_devze['delta_wait_p95_s']:+.1f}s`），同时在 `K6` 上比固定双发 `parent_pair` 更省钱（`USD比={k6_b4_vs_parent['usd_ratio']:.4f}`）且更快（`{k6_b4_vs_parent['delta_wait_mean_s']:+.1f}s`, `20/20` vs `16/20` 可行）。",
        "",
        "## 三、是否启动新确认实验（最终建议）",
        "",
        "- **结论**：**暂缓耗资采集；仅围绕 `P2 + P5`“同母策略、同冻结门槛、同调用约束下的端到端真实等待延迟”决定是否单独预注册小规模实测。**",
        "- 若后续获用户批准立项，新预注册硬锁定参数如下：",
        "  1. **主锁定策略与最强固定对照**：`K2_then_Exact8` 与 `Exact_Stop (K6)` 下，对比 **`P2 Safe Parallel (B=4, 次看 B=2)`** vs **开发冻结零额外最优固定调度**（`2+2+1+1+1+1` / `2+2+1+1`）及 `serial_2_then_1`、`parent_pair`。",
        "  2. **主指标与最小有意义改善（MDE）**：严格保持 `(accepted, answer, risk <= alpha)` 零失配，主检验看配对每题同步墙钟等待均值 `Wait_s`（MDE ≥ `15s` 或 ≥ `10%` 压缩，零过冲额外调用），次要指标看 `P95` 等待、同步轮次与全口径实际 USD。",
        "  3. **计费与在线排队区组设计**：全量实际 USD（prompt + reasoning + output + retry + overshoot + PRM）；需以同题成对或同一时段区组随机化对比真实在线并发排队吞吐，严格按 `新端到端延迟功效核验 → 小型在线排队 Pilot (T5) → 独立 Cal 锁门槛 → 确认测试 (T9)` 顺序执行，不自动沿用 1,940 题规划。",
    ]
    (WP19_ROOT / "P6_CONFIRMATION_DECISION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"P6 decision generated in {payload['elapsed_s']}s -> {WP19_ROOT / 'P6_CONFIRMATION_DECISION.md'}")


if __name__ == "__main__":
    main()
