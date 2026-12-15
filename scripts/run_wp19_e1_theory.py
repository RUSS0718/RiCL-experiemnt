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

    lines = [
        "# WP19 E1（G1）决策保持停止理论：形式化证明、反例与自动化验证报告",
        "",
        f"- **Git HEAD**：`{payload['git_head']}` · **UTC**：`{payload['generated_utc']}`",
        f"- **离散空间 + 2,000 随机边界回归失配**：`{t1['exhaustive_oracle_mismatches'] + t1['soundness_or_t2_mismatches']}`",
        "",
        "## 一、五个核心命题的证明摘要与边界界定",
        "",
        "### P1（一步稳定性与两步翻盘反例）",
        "- **前提与记号**：前缀深度 `k`，领先簇与次高簇质量 `w_1, w_2`，单条有限权重增量在 `[0, 1]`，未见簇初始质量 `0`，收缩分母 `k + m`（`m >= 0`）。",
        "- **已证结论**：当 `w_1 - w_2 > 1` 且 `w_1 / (k + m + 1) >= tau` 时，下一条任意合法证据 `(c_{k+1}, w_{k+1})` 至多令单一对手增长 `1`，故新领先差至少 `w_1 - (w_2 + 1) > 0`（对未见簇亦有 `w_1 > 1` 当 `w_2 >= 0` 且总权重差保持严格正），赢家身份不变且新支持度 `>= w_1 / (k + m + 1) >= tau`。",
        ("- **重要区分（支持度过线 vs `S` 再次满足全部判据）**：`P1` 仅保证第 `k+1` 步赢家与支持度过线；若 `k+1 < H`，策略 `S` 在 `k+1` 仍要求 `w_1 - w_2 > 1`。如固定见证 "
        f"`k={p1['p1_s_support_ok_gap_fails_witness']['k']}, masses={p1['p1_s_support_ok_gap_fails_witness']['prefix_masses']}, tau={p1['p1_s_support_ok_gap_fails_witness']['tau']}`：`k=4` 满足 `P1`，但 `k=5` 来一条 `('B', 1.0)` 后 `w_A=2.6, w_B=2.4`，支持度 `2.6/7 = 0.3714 >= 0.35` 仍过线，而领先差退化为 `0.2 <= 1.0`，故 `S` 在 `k=5` 不再满足全部判据。"),
        f"- **两步翻盘极小反例**（实测验证）：`k={p1['minimal_two_step_flip_counterexample']['k']}, m={p1['minimal_two_step_flip_counterexample']['m']}, tau={p1['minimal_two_step_flip_counterexample']['tau']}`，前缀 `('A', 0.9), ('A', 0.9)` 满足 `P1`（`w1=1.8 > 1, 1.8/4=0.45>=tau`），但连续两步 `('B', 1.0), ('B', 1.0)` 使终局 `w_B=2.0 > 1.8 = w_A`。",
        "",
        "### T1（决策等价与合法后缀上的充要/充分条件）",
        "- **目标输出**：`(accepted, canonical_answer)`，在固定 `H, m, tau, checkpoints`、因果序列顺序及首次出现胜出平局（earlier wins tie）下考察所有合法后缀 $\\mathcal{Z}_{H-k}$。",
        "- **范围分类（清晰标明已证充要 vs 保守充分）**：",
        "  1. **固定终点型**（`Full`、`Exact_Stop` 在 `k < H`；`K2_then_Exact_Stop` 在已过 `k=2` 的 `k >= 2`）：在精确算术（`prune_eps = 0`）下为**必要充分条件（Exact IFF）**：恒拒 `iff (w_1 + H - k)/(H + m) < tau`；恒接 `iff w_1/(H + m) >= tau` 且逐对手锁胜（unseen `w_1 >= r`，先出现对手 `w_{op} + r < w_1`，后出现对手 `w_{op} + r <= w_1`）。生产实现带 `prune_eps = 1e-11` 浮点保护。",
        "  2. **偶数点序贯型 `P`**（在已到达且未停止的奇数点 `3 <= k <= H - 1`，对应下个偶数检查点 `k+1 <= H`）：在精确算术（`prune_eps = 0, gap_eps = 0`）且使用精确平局感知 `1`-步锁胜下为**必要充分条件（Exact IFF）**：恒接仅依赖 `1`-步看前方 `k+1`（因 `w_1/(k+1+m) >= w_1/(k'+m)` 且若任何单步对手能阻止 `k+1` 接受，后续全取该对手或全无效即可产生不同输出）。生产版 `Odd8` 对边界等号 `w_1 - w_2 == 1.0` 采取 `w_1 - w_2 > 1.0 + gap_eps`，严格标为**保守充分证书（Conservative Sufficient）**。",
        "  3. **偶数点序贯型 `S`**（在奇数点 `3 <= k <= H - 1`）：",
        "     - 当 `k + 1 = H`（`k = H - 1`，紧邻终局）：终局无领先差要求，精确平局感知 `1`-步锁胜 + `w_1/(H+m)>=tau` 为 **Exact IFF**；生产版 `S_Odd8` 要求 `w_1 - w_2 > 1 + 2*gap_eps + 1e-12`，标为**保守充分证书**。",
        "     - 当 `k + 1 < H`（非终局，如 `k=3, 5` for `H=8`）：精确算术下 `w_1 - w_2 > 2.0` 且 `w_1/(k+2+m) >= tau` 为**Exact IFF**（因若 `w_1 - w_2 <= 2.0`，第 `k+1` 步加 `1.0` 给对手即阻止 `S` 在 `k+1` 接受，剩余 `H-k-1 >= 2` 步继续追加 `+1.0` 给该对手即可完成反超）；带 `gap_guard` 的生产 `S_Odd8` 标为**保守充分（浮点保护）**。",
        "     - 当 `k = 1` 且 `het_tier1_agree=True` 时超出 `(cand, w)` 充分统计量范围（依赖 `k=2` 轨迹的模型家族标签 `side`），不纳入奇数提前退出范围。",
        "",
        "### T2（构造性最早安全停止 Oracle）",
        "- 当且仅当精确 `T1` 证书返回 `continue` 时，算法 `find_diverging_suffix_pair` 在 **`O(H)` 时间内显式构造两条合法后缀 `z_1, z_2`**（一条持续支持领先者或未见强答，另一条全无效截断或注入最小威胁对手），使 `replay_path_offline(prefix + z_1) != replay_path_offline(prefix + z_2)`。",
        "- **时间复杂度**：给定已维护的 `PrefixState`（含 `c` 个已见候选），单次判定复杂度为 `O(c) <= O(k)`，远低于指数级后缀搜索。",
        "",
        "### T3（可行域包含与校验开销界）与 P2（严格扩张及反例）",
        "- **T3 已证**：当所有候选逐路径输出相同、且每题实耗成本 `C_opt <= C_orig`（即校验本身未引入超过所省费用的额外开销 `c_cert`）时，校准集可行掩码单调扩大 `F(Pi) subset F(Pi_opt)`，总体/固定 Cal 样本/固定工作点均满足预算保持与 `B*(Pi_opt) <= B*(Pi)`。",
        "- **P2 反例实证**：",
        f"  1. `P2-A` 省计算不增正确提交：计算降至 `{p2['p2a_cost_saving_zero_c100_gain_witness']['opt_eval_tok']:.0f}` vs `{p2['p2a_cost_saving_zero_c100_gain_witness']['parent_eval_tok']:.0f}`，但因母策略工作点已在预算帽内，Eval `C100` 同为 `{p2['p2a_cost_saving_zero_c100_gain_witness']['opt_eval_c100']:.2f}`（增益 `+0.00 pp`）。",
        f"  2. `P2-B` 重新选门槛致 Eval 变差反例（已构造并验证）：母策略选 `idx={p2['p2b_parent']['chosen_idx']}`（Eval `C100={p2['p2b_parent']['eval_c100']:.1f}`, `Tok={p2['p2b_parent']['eval_tok']:.0f}`），优化版在 Cal 下释放更松候选 `idx={p2['p2b_opt']['chosen_idx']}`，Eval 反而降至 `C100={p2['p2b_opt']['eval_c100']:.1f}` 且费用升至 `{p2['p2b_opt']['eval_tok']:.0f}`。",
        "",
        "## 二、自动化离散枚举、边界回归与 `DevMath-711` 无损实测结果",
        "",
        f"- **P1 网格校验**：`{p1['grid_checks']}` 次检查，`{p1['mismatches']}` 次失配。",
        f"- **H=2/4/6 穷举后缀 Oracle**：`{t1['exhaustive_discrete_cases']}` 个前缀配置共 `{t1['exhaustive_total_suffixes']}` 条合法后缀，`{t1['exhaustive_oracle_mismatches']}` 次失配。",
        f"- **H=2/4/6/8 随机与边界回归（含 unseen、0 权、前后平局、等号边界、截断槽位、早接早拒互斥）**：检查 `{t1['random_and_boundary_cases']}` 个可达前缀（另跳过 `{t1['unreachable_parent_halted_skipped']}` 个母策略已提前结束的不可达前缀），验证 `{t1['t2_diverging_suffix_witnesses_verified']}` 对 `T2` 分歧后缀，`{t1['soundness_or_t2_mismatches']}` 次失配。",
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
