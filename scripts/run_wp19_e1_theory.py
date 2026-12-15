"""WP19 E1 / G1: Executable Stopping Theory Proofs, Boundaries, and DevMath-711 Lossless Audits.

Strictly offline (0 API / 0 GPU).
Outputs under ``results/pact_wp19/e1_theory/``:
  - ``e1_theory_verification.json``
  - ``WP19_E1_THEORY_PROOFS_AND_VERIFICATION.md``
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

from ricl_experiment.pact import build_fixed40_grid, evaluate_policy_grid_p0
from ricl_experiment.pact.certification import build_provenance_manifest
from ricl_experiment.pact.stopping_theory import (
    evaluate_lossless_odd_certificate_general_p0,
    verify_p1_t1_t2_t3_p2_suite,
)
from scripts.run_pact_wp16_suite import _git_head
from scripts.run_wp18_issue85_p0_audit import _write_json
from scripts.run_wp18_issue85_p1_dev import load_devmath711_strict

OUT_DIR = REPO_ROOT / "results" / "pact_wp19" / "e1_theory"


def _write_e1_markdown(payload: dict[str, Any]) -> None:
    th = payload["theorems"]
    t1 = th["T1_T2_decision_equivalence_and_earliest_stop"]
    p1 = th["P1_one_step_stability"]
    p2 = th["P2_strict_expansion_and_counterexamples"]
    dev = payload["devmath711_lossless_odd_certificates"]
    w_gap = p1["p1_s_support_ok_gap_fails_witness"]
    w_nref = p1["p1_holds_while_s_does_not_refire_next_step"]

    lines = [
        "# WP19 E1（G1）决策保持停止理论：形式化证明、反例与自动化验证报告",
        "",
        f"- **Git HEAD**：`{payload['git_head']}` · **UTC**：`{payload['generated_utc']}`",
        f"- **离散空间 + 2,000 随机边界回归失配**：`{t1['exhaustive_oracle_mismatches'] + t1['soundness_or_t2_mismatches']}`",
        "",
        "## 一、核心命题与定理的证明摘要及边界界定",
        "",
        "### P1（一步稳定性与两步翻盘反例 · 严格可实现前缀）",
        "- **前提与记号**：前缀深度 `k`，领先簇与次高簇质量 `w_1, w_2`，单条有限权重增量在 `[0, 1]`，可实现约束 $\\sum_{c} \\lceil w_c \\rceil \\le k$，未见簇初始质量 `0`，收缩分母 `k + m`（`m >= 0`）。",
        "- **已证结论**：当 `w_1 - w_2 > 1` 且 `w_1 / (k + m + 1) >= tau` 时，下一条任意合法证据 `(c_{k+1}, w_{k+1})` 至多令单一对手增长 `1`，故新领先差至少 `w_1 - (w_2 + 1) > 0`（对未见簇亦有 `w_1 > 1`），赢家身份不变且新支持度 `>= w_1 / (k + m + 1) >= tau`。",
        (
            "- **重要区分（支持度过线 vs `S` 再次满足全部判据）**：`P1` 仅保证第 `k+1` 步赢家与支持度过线；若 `k+1 < H`，策略 `S` 在 `k+1` 仍要求 `w_1 - w_2 > 1` 且分母 `k+2+m`。如严格可实现前缀 "
            f"`{w_gap['prefix']}`（`k={w_gap['k']}, w_A={w_gap['prefix_masses']['A']}, w_B={w_gap['prefix_masses']['B']}, gap={w_gap['gap_at_k4']:.1f} > 1.0`, `tau={w_gap['tau']}`）："
            f"`k=4` 满足 `P1`（`2.6/6.0={w_gap['support_k4_plus1']:.4f} >= 0.35`），但在 `k=5` 追加 `('B', 1.0)` 后变为 `w_A=2.6, w_B=2.0, gap=0.6 <= 1.0`，赢家仍为 `A`、支持度 `2.6/6.0` 与 `2.6/7.0={w_gap['support_k5_plus1']:.4f}` 均过 `0.35`，而领先差退化至 `0.6 <= 1.0` 致 `S` 返回 `continue`；"
            f"在 `tau={w_nref['tau']}` 下则同时出现 `support_k5=2.6/6.0 >= 0.40`（`P1` 成立）而 `support_k5_plus1=2.6/7.0 < 0.40` 且 `gap=0.6 <= 1.0`。"
        ),
        f"- **两步翻盘极小反例**（实测验证）：`k={p1['minimal_two_step_flip_counterexample']['k']}, m={p1['minimal_two_step_flip_counterexample']['m']}, tau={p1['minimal_two_step_flip_counterexample']['tau']}`，前缀 `('A', 0.9), ('A', 0.9)` 满足 `P1`（`w1=1.8 > 1, 1.8/4=0.45>=tau`），但连续两步 `('B', 1.0), ('B', 1.0)` 使终局 `w_B=2.0 > 1.8 = w_A`。",
        "",
        "### T1（任意检查点间距下的决策等价充要 / 保守充分条件）",
        "- **目标输出**：`(accepted, canonical_answer)`，在固定 `H, m, tau`、任意严格递增检查点序列 $C = (c_1, \\dots, c_L = H)$、因果序列顺序及首次出现胜出平局（earlier wins tie）下考察所有合法后缀 $\\mathcal{Z}_{H-k}$。设下一个母策略检查点 $c_{\\text{next}} = \\min\\{c \\in C : c > k\\}$，步距 $d = c_{\\text{next}} - k \\ge 1$，剩余步数 $r = H - k \\ge d$。",
        "- **范围分类（清晰标明已证充要 vs 保守充分）**：",
        "  1. **通用早拒（All Policies & Arbitrary `C`）**：`((w_1 + r)/(H + m)) < tau` 在精确算术（`prune_eps = 0`）下对全部 5 类策略与任意检查点分布均为**必要充分条件（Exact IFF）**；生产实现带 `prune_eps = 1e-11` 浮点保护。",
        "  2. **固定终点型**（`Full`、`Exact_Stop` 在任意 `1 <= k < H`；`K2_then_Exact_Stop` 在 `k >= 2` 或 `c_next > 2` 或 `het_tier1_agree=True` 时仅看终局分支 $\\phi_{\\text{term}}$，若 `k < 2, c_next = 2 < H` 且 `het_tier1_agree=False` 则取 $\\phi_{\\text{term}} \\lor \\phi_{k=2}$）：精确算术下为 **Exact IFF**。",
        "  3. **任意间隔序贯型 `P`**：当 $c_{\\text{next}} = H$ 或（$c_{\\text{next}} = 2$ 且 `het_tier1_agree=True`）时锁胜步长为 $r$、支持度分母为 $H+m$（终局分支）；否则锁胜步长为 $d = c_{\\text{next}} - k$、支持度分母为 $c_{\\text{next}} + m$（早停分支）。精确平局感知算术下为 **Exact IFF**，生产版带 `gap_eps` 严格大于保护，标为**保守充分证书（Conservative Sufficient）**。",
        "  4. **任意间隔序贯型 `S`**：",
        "     - 当 $c_{\\text{next}} = H$（终局紧邻或稀疏终局段如 `2 -> 4 -> 8` 的 `k=5`）：终局无领先差要求，精确平局感知 $r$-步锁胜 + $w_1/(H+m) \\ge \\tau$ 为 **Exact IFF**（修复了此前假设 `c_next = k + 1` 在稀疏间隔出错的范围缺陷）；生产版带 `gap_guard` 标为**保守充分**。",
        "     - 当 $c_{\\text{next}} < H$（非终局段）：取 $\\phi_{\\text{early}} \\lor \\phi_{\\text{term}}$，其中 $\\phi_{\\text{early}}$ 要求非 `(c_next=2 & het_tier1_agree)` 且 `w_1 - w_2 > d + 1` 且 `w_1/(c_next + 1 + m) >= tau`，而 $\\phi_{\\text{term}}$ 覆盖 `WinnerLocked(r)` 且 `w_1/(H+m) >= tau`（含 $c_{\\text{next}} = H - 1$ 时 `d+1 = r` 由先到平局锁定终局的边界情形）。精确算术下为 **Exact IFF**，生产版带浮点保护标为**保守充分**。",
        "",
        "### T2（构造性最早安全停止 Oracle）与 T4（局部性与无损省流解析上界）",
        "- **T2**：当且仅当精确 `T1` 证书返回 `continue` 时，`find_diverging_suffix_pair` 在 **`O(H)` 时间内显式构造两条合法后缀 `z_1, z_2`**，使 `replay_path_offline(prefix + z_1) != replay_path_offline(prefix + z_2)`。",
        "- **T4（区间局部性与闭式上界）**：当母策略在检查点兼具早接与早拒时（`Exact_Stop`、`K2_then_Exact_Stop`、`P`，以及 $H-1 \\notin C$ 的 `S`），所有无损退出必留在母策略退出区间 $(c_{j^*-1}, c_{j^*}]$ 内（跨区间违例 = **0**）。对固定终点策略有 $k_{\\min}^{\\text{acc}} = \\max(\\lceil H/2 \\rceil, \\lceil \\tau(H+m) \\rceil)$ 与 $k_{\\min}^{\\text{rej}} = \\lfloor H - \\tau(H+m) \\rfloor + 1$，总体可省调用期望上界为 $\\sum_j P(K_\\pi = c_j) u_j$。",
        "",
        "### T3（可行域包含与校验开销界）与 P2（严格扩张及反例）",
        "- **T3 已证**：当所有候选逐路径输出相同、且每题实耗成本 `C_opt <= C_orig`（即校验本身未引入超过所省费用的额外开销 `c_cert`）时，校准集可行掩码单调扩大 `F(Pi) subset F(Pi_opt)`，总体/固定 Cal 样本/固定工作点均满足预算保持与 `B*(Pi_opt) <= B*(Pi)`。",
        "- **P2 反例实证**：",
        f"  1. `P2-A` 省计算不增正确提交：计算降至 `{p2['p2a_cost_saving_zero_c100_gain_witness']['opt_eval_tok']:.0f}` vs `{p2['p2a_cost_saving_zero_c100_gain_witness']['parent_eval_tok']:.0f}`，但因母策略工作点已在预算帽内，Eval `C100` 同为 `{p2['p2a_cost_saving_zero_c100_gain_witness']['opt_eval_c100']:.2f}`（增益 `+0.00 pp`）。",
        f"  2. `P2-B` 重新选门槛致 Eval 变差反例（已构造并验证）：母策略选 `idx={p2['p2b_parent']['chosen_idx']}`（Eval `C100={p2['p2b_parent']['eval_c100']:.1f}`, `Tok={p2['p2b_parent']['eval_tok']:.0f}`），优化版在 Cal 下释放更松候选 `idx={p2['p2b_opt']['chosen_idx']}`，Eval 反而降至 `C100={p2['p2b_opt']['eval_c100']:.1f}` 且费用升至 `{p2['p2b_opt']['eval_tok']:.0f}`。",
        "",
        "## 二、自动化离散枚举、边界回归与 `DevMath-711` 无损实测结果",
        "",
        f"- **P1 网格校验**（已强制可实现性并核对 `PrefixState`）：`{p1['grid_checks']}` 次检查（跳过 `{p1['unrealizable_grid_skipped']}` 个不可实现格点），`{p1['mismatches']}` 次失配。",
        f"- **H=2/4/5/6/8 穷举后缀 Oracle（含稀疏检查点）**：`{t1['exhaustive_discrete_cases']}` 个前缀配置共 `{t1['exhaustive_total_suffixes']}` 条合法后缀，`{t1['exhaustive_oracle_mismatches']}` 次失配。",
        f"- **H=2/4/5/6/8 随机与边界回归（含稀疏日程 `(2,4,8)/(2,6,8)/(2,4,5)/(1,4,6)/(3,6)`、unseen、0 权、前后平局、等号边界、`skip_prm`）**：检查 `{t1['random_and_boundary_cases']}` 个可达前缀（另跳过 `{t1['unreachable_parent_halted_skipped']}` 个母策略已提前结束的不可达前缀），验证 `{t1['t2_diverging_suffix_witnesses_verified']}` 对 `T2` 分歧后缀，`{t1['soundness_or_t2_mismatches']}` 次失配。",
        f"- **H=2/4/5/6 详尽离散穷举与 `T2` 检验**（覆盖未见簇、零权、同/异构、首现平局、相邻浮点、`H-1` 与稀疏检查点）：`{t1['exhaustive_h_le_6_suite']['configs_checked']}` 组可达配置 / `{t1['exhaustive_h_le_6_suite']['total_suffixes_enumerated']}` 条后缀，Oracle 失配 = **`{t1['exhaustive_h_le_6_suite']['oracle_mismatches']}`**，`T2` 分歧对验证 `{t1['exhaustive_h_le_6_suite']['t2_pairs_verified']}` 组（失配 = **`{t1['exhaustive_h_le_6_suite']['t2_mismatches']}`**）。",
        f"- **H=8/16/32 大终点与生产保守守卫审计**：精确模式验证 `{t1['large_horizon_and_conservative_audit']['exact_cases_checked']}` 组（含 `{t1['large_horizon_and_conservative_audit']['exact_t2_witnesses_checked']}` 对 `T2` 见证，失配 = **`{t1['large_horizon_and_conservative_audit']['exact_mismatches']}`**）；生产保守模式检查 `{t1['large_horizon_and_conservative_audit']['conservative_cases_checked']}` 组，**错误提前停止 = `{t1['large_horizon_and_conservative_audit']['conservative_false_early_stops']}`**，漏停 = `{t1['large_horizon_and_conservative_audit']['conservative_missed_stops']}`（漏停率 `{100.0 * t1['large_horizon_and_conservative_audit']['conservative_missed_stop_rate']:.2f}%`，多付调用 `{t1['large_horizon_and_conservative_audit']['conservative_extra_calls_paid']}`）。",
        "",
        "| 无损奇数层衍生臂 | 母策略 | 终点 / 奇检查点 | (tau, 题) 总格子数 | 输出/答案/正误失配 | 提前退出格数 (接 / 拒) | 节省调用均值 | 均 token 节省 | 逐题并集触发率 (/711) |",
        "| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for arm_name, rec in dev.items():
        integ = rec["integrity"]
        lines.append(
            f"| `{arm_name}` | `{rec['parent_policy']}` | `H={rec['horizon']} / {rec['odd_checkpoints']}` | "
            f"{integ['arm_threshold_pairs']} | **{integ['output_mismatches']}** | "
            f"{integ['certified_exits']} ({integ['odd_accept_exits']} / {integ['odd_reject_exits']}) | "
            f"{integ['mean_saved_calls_per_pair']:.4f} | {integ['mean_saved_tok_per_pair']:.1f} | "
            f"{integ['problem_union_saved_count']}/{integ['n_problems']} ({100.0 * integ['problem_union_saved_frac']:.1f}%) |"
        )

    lines.append("")
    (OUT_DIR / "WP19_E1_THEORY_PROOFS_AND_VERIFICATION.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    theorems = verify_p1_t1_t2_t3_p2_suite(n_random_trials=2000, seed=20261215)
    t1_res = theorems["T1_T2_decision_equivalence_and_earliest_stop"]
    h6_res = t1_res["exhaustive_h_le_6_suite"]
    hl_res = t1_res["large_horizon_and_conservative_audit"]
    if (
        t1_res["exhaustive_oracle_mismatches"] != 0
        or t1_res["soundness_or_t2_mismatches"] != 0
        or h6_res["oracle_mismatches"] != 0
        or h6_res["t2_mismatches"] != 0
        or hl_res["exact_mismatches"] != 0
        or hl_res["conservative_false_early_stops"] != 0
    ):
        raise AssertionError(f"E1 T1/T2 verification reported mismatches: {t1_res}")
    pool = load_devmath711_strict(wmap_key="p_adapt")
    paths = pool["paths"]
    scores = pool["scores"]
    pids = pool["pids"]
    refs = pool["refs"]

    taus_h8 = build_fixed40_grid(8, 1.0)
    taus_h6 = build_fixed40_grid(6, 1.0)
    taus_h4 = build_fixed40_grid(4, 1.0)

    common_kw = {
        "cluster_mode": "v2_online",
        "angle_mode": "strict",
        "pids": pids,
        "refs": refs,
        "needs_audit_policy": "keep_orig",
    }

    specs = [
        ("Odd8", "P", (2, 4, 6, 8), (3, 5, 7), 8, taus_h8),
        ("S_Odd8", "S", (2, 4, 6, 8), (3, 5, 7), 8, taus_h8),
        ("K8_Odd", "Exact_Stop", (2, 4, 6, 8), (3, 5, 7), 8, taus_h8),
        ("K6_Odd", "Exact_Stop", (2, 4, 6), (3, 5), 6, taus_h6),
        ("K4_Odd", "Exact_Stop", (2, 4), (3,), 4, taus_h4),
        ("K2_then_Exact8_Odd", "K2_then_Exact_Stop", (2, 4, 6, 8), (3, 5, 7), 8, taus_h8),
        ("K2_then_Exact6_Odd", "K2_then_Exact_Stop", (2, 4, 6), (3, 5), 6, taus_h6),
    ]

    dev_summaries: dict[str, Any] = {}
    base_cache: dict[tuple[str, int, tuple[int, ...]], dict[str, Any]] = {}
    for arm_name, pname, evens, odds, h, taus in specs:
        ckey = (pname, h, evens)
        if ckey not in base_cache:
            base_cache[ckey] = evaluate_policy_grid_p0(
                paths, scores, evens, h, taus, pname, het_tier1_agree=True, **common_kw
            )
        res = evaluate_lossless_odd_certificate_general_p0(
            paths,
            scores,
            taus,
            parent_policy_name=pname,
            horizon=h,
            even_checkpoints=evens,
            odd_checkpoints=odds,
            het_tier1_agree=True,
            base_parent_arm=base_cache[ckey],
            arm_label=arm_name,
            **common_kw,
        )
        dev_summaries[arm_name] = {
            "parent_policy": pname,
            "horizon": h,
            "even_checkpoints": list(evens),
            "odd_checkpoints": list(odds),
            "integrity": res["integrity"],
        }

    payload = {
        "schema_version": "wp19_e1_theory_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": _git_head(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "provenance": build_provenance_manifest(
            code_paths=[
                __file__,
                REPO_ROOT / "src" / "ricl_experiment" / "pact" / "stopping_theory.py",
                REPO_ROOT / "src" / "ricl_experiment" / "pact" / "policy_engine.py",
            ],
            config={"n_random_trials": 2000},
            seeds={"suite_seed": 20261215, "large_horizon_seed": 20261234},
        ),
        "theorems": theorems,
        "devmath711_lossless_odd_certificates": dev_summaries,
    }
    _write_json(OUT_DIR / "e1_theory_verification.json", payload)
    _write_e1_markdown(payload)
    print(json.dumps(payload["theorems"]["T1_T2_decision_equivalence_and_earliest_stop"], indent=2))
    print("DevMath-711 union savings summary:")
    for k, v in dev_summaries.items():
        integ = v["integrity"]
        print(
            f"  {k:22s} mismatches={integ['output_mismatches']} "
            f"saved_calls/pair={integ['mean_saved_calls_per_pair']:.4f} "
            f"union_probs={integ['problem_union_saved_count']}/{integ['n_problems']} "
            f"({100.0 * integ['problem_union_saved_frac']:.1f}%)"
        )


if __name__ == "__main__":
    main()
