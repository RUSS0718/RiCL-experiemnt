"""WP19 E7: Four-Cell S vs S_Odd8 Decomposition & Fixed-K4 Counterfactuals with E3 Allocators.

Part 1: Complete 4-cell calibration decomposition (S@t_S, S_Odd8@t_S, S@t_SOdd, S_Odd8@t_SOdd)
across ALL splits on DevMath-711 p_adapt and DevMath-571 p_zs (M=80 & M=320, 20-split & LOSO),
with exact 6-bucket full failure/shift decomposition and both replacement orders.

Part 2: Fixed-K4 causal-inspired counterfactuals comparing SubmitNow (strictly on executable
st4.leader is not None subpopulation), RejectNow, and ContinueThen(S_Odd8) across
tau in {0.35, 0.40, 0.45}, plus conditional net utility E[dY - lam*(dW - alpha*dA) - mu*dC | h4]
evaluated with Train/Tune-selected E3 Question-only / Prefix-only / Joint allocators.

Reuses #85 M1 (P vs S) and B3 (DirectNetUtility & 30-rep shuffles) without re-running.

Outputs under ``results/pact_wp19/e7_counterfactuals/``:
  - ``e7_counterfactuals.json``
  - ``E7_COUNTERFACTUALS_REPORT.md``
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import collections
import datetime as dt
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact import (
    LTT_DELTA,
    DecisionConfig,
    PolicySpec,
    build_fixed40_grid,
    build_prefix_state,
    calibrate_ltt_arm_p0,
    decide,
    evaluate_odd_layer_certificate_for_s_p0,
    evaluate_policy_grid_p0,
    extract_k4_feature_matrix,
    grade_canonical_submission,
)
from ricl_experiment.pact.math_equivalence import online_prefix_cluster_answers
from ricl_experiment.pact.wp19_learn import (
    extract_question_text_feature_matrix,
    partition_positions_by_gid,
    run_strict_4way_k4_learn_split_multi_m,
)
from scripts.run_pact_wp16_suite import _git_head
from scripts.run_wp17_stage2_collect import is_truncated_trace
from scripts.run_wp18_18_1_mainline_offline import _make_group_split_positions
from scripts.run_wp18_issue85_p0_audit import _write_json
from scripts.run_wp18_issue85_p1_dev import DEVMATH_COHORTS, load_devmath711_strict
from scripts.run_wp19_e3_learn import load_devmath711_question_texts
from scripts.run_wp19_e6_pzs_paired import SHARED_5_COHORTS
from scripts.wp17_common import load_all_diagnostic_cohorts

OUT_DIR = REPO_ROOT / "results" / "pact_wp19" / "e7_counterfactuals"
ALPHA = 0.15
BUDGET_FRAC = 0.65


def _eval_arm_cell(arm: Mapping[str, Any], idx: int, ei: np.ndarray) -> dict[str, Any]:
    acc = np.asarray(arm["acc"][idx, ei], dtype=bool)
    y = acc & np.asarray(arm["corr"][idx, ei], dtype=bool)
    w = acc & (~y)
    tok = np.asarray(arm["tok"][idx, ei], dtype=np.float64)
    n = len(ei)
    na = int(np.sum(acc))
    return {
        "y_vec": y,
        "w_vec": w,
        "acc_vec": acc,
        "c100": 100.0 * float(np.sum(y)) / float(max(1, n)),
        "w100": 100.0 * float(np.sum(w)) / float(max(1, n)),
        "cov_pct": 100.0 * float(na) / float(max(1, n)),
        "risk_pct": (100.0 * float(np.sum(w)) / float(na)) if na > 0 else 0.0,
        "mean_tok": float(np.mean(tok)),
    }


def _decompose_s_vs_sodd8(
    arm_s: Mapping[str, Any],
    arm_so8: Mapping[str, Any],
    full_k8_tok: np.ndarray,
    split_pairs: list[tuple[str, np.ndarray, np.ndarray]],
    *,
    n_hypotheses: int,
) -> dict[str, Any]:
    """Replay ALL splits across S vs S_Odd8 four cells and exact 6 failure/shift buckets."""
    bucket_counts: collections.Counter[str] = collections.Counter()
    fs_dc_by_bucket: dict[str, list[float]] = collections.defaultdict(list)
    fs_dtok_by_bucket: dict[str, list[float]] = collections.defaultdict(list)
    joint_rows: list[dict[str, Any]] = []
    max_fixed_tau_c100_diff = 0.0

    def _cal(
        arm: Mapping[str, Any],
        cal_i: np.ndarray,
        ev_i: np.ndarray,
        b_cal_v: float,
        b_eval_v: float,
    ) -> tuple[dict[str, Any], bool, str]:
        acc, corr, tok = arm["acc"], arm["corr"], arm["tok"]
        # Check unconstrained risk certification first
        r_uncon = calibrate_ltt_arm_p0(
            acc[:, cal_i], corr[:, cal_i], tok[:, cal_i], acc[:, ev_i], corr[:, ev_i], tok[:, ev_i],
            (ALPHA,), n_hypotheses=n_hypotheses, delta=LTT_DELTA, budget_cap=None, free_uncertified=True
        )[ALPHA]
        r_cap = calibrate_ltt_arm_p0(
            acc[:, cal_i], corr[:, cal_i], tok[:, cal_i], acc[:, ev_i], corr[:, ev_i], tok[:, ev_i],
            (ALPHA,), n_hypotheses=n_hypotheses, delta=LTT_DELTA, budget_cap=b_cal_v, free_uncertified=True
        )[ALPHA]
        if not r_uncon["certified"]:
            return r_cap, False, "risk_uncertified"
        if not r_cap["certified"]:
            return r_cap, False, "cal_over_budget"
        if r_cap["n_acc"] == 0:
            return r_cap, False, "zero_cov"
        if float(r_cap["mean_tok"]) > b_eval_v + 1e-6:
            return r_cap, False, "eval_over_budget"
        return r_cap, True, "feasible"

    for tag, ci, ei in split_pairs:
        b_cal = BUDGET_FRAC * float(np.mean(full_k8_tok[ci]))
        b_eval = BUDGET_FRAC * float(np.mean(full_k8_tok[ei]))

        rs, fs, st_s = _cal(arm_s, ci, ei, b_cal, b_eval)
        ro, fo, st_o = _cal(arm_so8, ci, ei, b_cal, b_eval)

        fs_s_c = float(rs["correct_per_100"]) if fs else 0.0
        fs_o_c = float(ro["correct_per_100"]) if fo else 0.0
        fs_s_t = float(rs["mean_tok"]) if rs["certified"] else 0.0
        fs_o_t = float(ro["mean_tok"]) if ro["certified"] else 0.0
        dc_fs = fs_o_c - fs_s_c
        dtok_fs = fs_o_t - fs_s_t

        if fs and fo:
            bname = "both_feasible"
            is_, io = int(rs["chosen_idx"]), int(ro["chosen_idx"])
            c_ss = _eval_arm_cell(arm_s, is_, ei)
            c_os = _eval_arm_cell(arm_so8, is_, ei)
            c_so = _eval_arm_cell(arm_s, io, ei)
            c_oo = _eval_arm_cell(arm_so8, io, ei)
            max_fixed_tau_c100_diff = max(max_fixed_tau_c100_diff, abs(c_os["c100"] - c_ss["c100"]))
            joint_rows.append({"tag": tag, "idx_S": is_, "idx_SOdd": io, "S_tS": c_ss, "SOdd_tS": c_os, "S_tSOdd": c_so, "SOdd_tSOdd": c_oo})
        else:
            bname = f"S:{st_s}__SOdd:{st_o}"
        bucket_counts[bname] += 1
        fs_dc_by_bucket[bname].append(dc_fs)
        fs_dtok_by_bucket[bname].append(dtok_fs)

    # Summarize 4 cells on jointly feasible splits
    metrics = ("c100", "w100", "cov_pct", "risk_pct", "mean_tok")
    four_cell: dict[str, Any] = {"n_jointly_feasible": len(joint_rows), "max_fixed_tau_c100_diff": max_fixed_tau_c100_diff}
    if joint_rows:
        four_cell["cell_means"] = {
            ck: {m: round(float(np.mean([r[ck][m] for r in joint_rows])), 4) for m in metrics}
            for ck in ("S_tS", "SOdd_tS", "S_tSOdd", "SOdd_tSOdd")
        }
        decomp = {}
        for m in metrics:
            tot = np.mean([r["SOdd_tSOdd"][m] - r["S_tS"][m] for r in joint_rows])
            # Order 1: fix t_S (rule lossless S->S_Odd8), then release threshold t_S -> t_SOdd on S_Odd8
            o1_rule = np.mean([r["SOdd_tS"][m] - r["S_tS"][m] for r in joint_rows])
            o1_rel = np.mean([r["SOdd_tSOdd"][m] - r["SOdd_tS"][m] for r in joint_rows])
            # Order 2: shift threshold on S first, then apply odd rule
            o2_rel = np.mean([r["S_tSOdd"][m] - r["S_tS"][m] for r in joint_rows])
            o2_rule = np.mean([r["SOdd_tSOdd"][m] - r["S_tSOdd"][m] for r in joint_rows])
            decomp[m] = {
                "total_SOdd_minus_S": round(float(tot), 4),
                "order1_fixed_tau_odd_effect": round(float(o1_rule), 4),
                "order1_rethresholding_effect": round(float(o1_rel), 4),
                "order2_rethresholding_on_S": round(float(o2_rel), 4),
                "order2_odd_effect_at_tSOdd": round(float(o2_rule), 4),
                "interaction_term": round(float(o2_rule - o1_rule), 4),
            }
        four_cell["decompositions"] = decomp
        four_cell["n_threshold_changed"] = sum(1 for r in joint_rows if r["idx_S"] != r["idx_SOdd"])

    return {
        "n_splits": len(split_pairs),
        "all_split_buckets": {
            bk: {
                "count": int(cnt),
                "mean_full_service_delta_c100_pp": round(float(np.mean(fs_dc_by_bucket[bk])), 4),
                "mean_full_service_delta_tok": round(float(np.mean(fs_dtok_by_bucket[bk])), 1),
            }
            for bk, cnt in sorted(bucket_counts.items())
        },
        "four_cell_jointly_feasible": four_cell,
    }


def _evaluate_k4_counterfactuals_with_s_odd8(
    pool: Mapping[str, Any],
    *,
    taus_to_eval: Sequence[float] = (0.35, 0.40, 0.45),
) -> dict[str, Any]:
    """Part 2a: Potential outcomes (SubmitNow / RejectNow / ContinueThen S_Odd8) fixing h4."""
    paths, scores, pids, refs = pool["paths"], pool["scores"], pool["pids"], pool["refs"]
    pol_s = PolicySpec("S", (6, 8), 8, het_tier1_agree=True, shrink_m=1.0)

    def _cont_s_odd8(seq: Sequence[dict[str, Any]], ws: Sequence[float], tau: float) -> tuple[bool, str | None, int, float]:
        """Execute post-K4 continuation using S with lossless odd checkpoints (5, 7) on steps 5..8."""
        cfg = DecisionConfig(tau=float(tau))
        for k_cp in (5, 6, 7, 8):
            st = build_prefix_state(seq[:k_cp], ws[:k_cp], horizon=8, k=k_cp, cluster_mode="v2_online", angle_mode="strict")
            if k_cp in (6, 8):
                dec = decide(st, pol_s, cfg)
                if dec.action != "continue":
                    return (dec.action == "accept"), dec.canonical_answer, k_cp, float(st.cum_tokens)
            else:
                from ricl_experiment.pact.stopping_theory import certify_prefix_stopping
                cert = certify_prefix_stopping(st, pol_s, cfg, exact_tie_aware=False)
                if cert["action"] != "continue":
                    return (cert["action"] == "accept"), cert["canonical_answer"], k_cp, float(st.cum_tokens)
        raise AssertionError("Unreachable terminal state in _cont_s_odd8")

    out_by_tau: dict[str, Any] = {}
    for tau in taus_to_eval:
        recs = []
        for pid, seq, ws, ref in zip(pids, paths, scores, refs, strict=True):
            seq8 = seq[:8]
            ws8 = ws[:8]
            st4 = build_prefix_state(seq8[:4], ws8[:4], horizon=8, k=4, cluster_mode="v2_online", angle_mode="strict")
            raw4 = [
                None if (is_truncated_trace(t) or t.get("skip_prm") or not t.get("extracted_answer")) else str(t["extracted_answer"])
                for t in seq8[:4]
            ]
            can4 = online_prefix_cluster_answers(raw4, angle_mode="strict")
            can8 = online_prefix_cluster_answers(
                [None if (is_truncated_trace(t) or t.get("skip_prm") or not t.get("extracted_answer")) else str(t["extracted_answer"]) for t in seq8],
                angle_mode="strict",
            )
            sub_exec = st4.leader is not None
            sub_y = (
                grade_canonical_submission(pid, st4.leader, ref, seq8[:4], can4, cluster_mode="v2_online", angle_mode="strict")
                if sub_exec
                else False
            )
            sub_w = bool(sub_exec and (not sub_y))
            sub_tok = float(st4.cum_tokens)

            cs_acc, cs_ans, cs_k, cs_tok = _cont_s_odd8(seq8, ws8, tau)
            cs_y = (
                grade_canonical_submission(pid, cs_ans, ref, seq8[:cs_k], can8[:cs_k], cluster_mode="v2_online", angle_mode="strict")
                if cs_acc
                else False
            )
            cs_w = bool(cs_acc and (not cs_y))
            recs.append({
                "exec_submit": sub_exec,
                "submit": {"acc": sub_exec, "y": sub_y, "w": sub_w, "tok": sub_tok},
                "reject": {"acc": False, "y": False, "w": False, "tok": sub_tok},
                "cont": {"acc": cs_acc, "y": cs_y, "w": cs_w, "tok": cs_tok},
            })

        def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
            if len(sub) == 0:
                return {"n": 0}
            n = len(sub)
            d: dict[str, Any] = {"n": len(sub)}
            for ak in ("submit", "reject", "cont"):
                d[ak] = {
                    "c100": round(100.0 * sum(int(r[ak]["y"]) for r in sub) / n, 3),
                    "w100": round(100.0 * sum(int(r[ak]["w"]) for r in sub) / n, 3),
                    "cov_pct": round(100.0 * sum(int(r[ak]["acc"]) for r in sub) / n, 3),
                    "mean_tok": round(float(np.mean([r[ak]["tok"] for r in sub])), 1),
                }
            # Transitions (Y/W/R from Reject -> Cont and Submit -> Cont)
            def _lbl(obj: Mapping[str, Any]) -> str:
                return "Y" if obj["y"] else ("W" if obj["w"] else "R")

            d["trans_RejectNow_to_ContinueS_Odd8"] = dict(
                sorted(collections.Counter(f"{_lbl(r['reject'])}->{_lbl(r['cont'])}" for r in sub).items())
            )
            d["trans_SubmitNow_to_ContinueS_Odd8"] = dict(
                sorted(collections.Counter(f"{_lbl(r['submit'])}->{_lbl(r['cont'])}" for r in sub).items())
            )
            d["continue_minus_submit_pp"] = {
                "dC100": round(d["cont"]["c100"] - d["submit"]["c100"], 3),
                "dW100": round(d["cont"]["w100"] - d["submit"]["w100"], 3),
                "dCov": round(d["cont"]["cov_pct"] - d["submit"]["cov_pct"], 3),
                "dTok": round(d["cont"]["mean_tok"] - d["submit"]["mean_tok"], 1),
            }
            d["continue_minus_reject_pp"] = {
                "dC100": round(d["cont"]["c100"] - d["reject"]["c100"], 3),
                "dW100": round(d["cont"]["w100"] - d["reject"]["w100"], 3),
                "dCov": round(d["cont"]["cov_pct"] - d["reject"]["cov_pct"], 3),
                "dTok": round(d["cont"]["mean_tok"] - d["reject"]["mean_tok"], 1),
            }
            return d

        exec_sub = [r for r in recs if r["exec_submit"]]
        out_by_tau[f"tau_{tau:.2f}"] = {
            "full_stream": _agg(recs),
            "executable_leader_subpop": _agg(exec_sub),
            "no_valid_leader_subpop": _agg([r for r in recs if not r["exec_submit"]]),
        }
    return out_by_tau


def _evaluate_e3_allocator_conditional_utility(pool: Mapping[str, Any], qtexts: Sequence[str]) -> dict[str, Any]:
    """Part 2b: Evaluate E3 Question-only / Prefix-only / Joint conditional net utility & subgroup mechanism."""
    paths, scores, gids, pids, refs = pool["paths"], pool["scores"], pool["gids"], pool["pids"], pool["refs"]
    taus = build_fixed40_grid(8, 1.0)
    common = {"cluster_mode": "v2_online", "angle_mode": "strict", "pids": pids, "refs": refs, "needs_audit_policy": "keep_orig"}
    s_arm = evaluate_policy_grid_p0(paths, scores, (2, 4, 6, 8), 8, taus, "S", het_tier1_agree=True, **common)
    s_odd8 = evaluate_odd_layer_certificate_for_s_p0(paths, scores, taus, horizon=8, base_s_arm=s_arm, **common)
    st4_tok = np.asarray([sum(int(t.get("total_tokens", 0)) for t in seq[:4]) for seq in paths], dtype=np.float64)
    full_k8_tok = np.asarray([sum(int(t.get("total_tokens", 0)) for t in seq[:8]) for seq in paths], dtype=np.float64)

    xq = extract_question_text_feature_matrix(qtexts)
    xp = extract_k4_feature_matrix(paths, scores)
    xj = np.hstack([xq, xp])

    all_idx = np.arange(len(paths), dtype=np.int64)
    from ricl_experiment.pact.wp19_learn import build_strict_four_way_gid_split
    out_alloc: dict[str, Any] = {}
    for fname, x_mat in (("Question_only", xq), ("Prefix_only", xp), ("Joint", xj)):
        realized_u_cont = []
        realized_u_rej = []
        eval_rej_rates = []
        hps = []
        # Evaluate across first 10 strict 4-way splits for mechanism estimation
        for sp_i in range(10):
            non_ev, ev = partition_positions_by_gid(gids, all_idx, first_frac=0.70, seed=sp_i, salt="wp19_outer_eval")
            sp = build_strict_four_way_gid_split(gids, non_ev, ev, seed=sp_i, cal_frac_of_non_eval=0.56, learn_seed_offset=0)
            res = run_strict_4way_k4_learn_split_multi_m(
                x_mat, gids, s_odd8, st4_tok, full_k8_tok,
                sp["train_pos"], sp["tune_pos"], sp["cal_pos"], sp["eval_pos"],
                alpha=ALPHA, budget_frac=BUDGET_FRAC, m_list=(320,), basis="linear", policy_name=f"E3_{fname}"
            )[320]
            hps.append(res["selected_hyperparams"])
            c_idx = int(res["chosen_idx"])
            if not res["feasible"] or c_idx < 0:
                continue
            lam = float(res["selected_hyperparams"]["lam"])
            mu = float(res["selected_hyperparams"]["mu"])
            ei = sp["eval_pos"]
            act_k4 = s_odd8["exit_k"][c_idx, ei] > 4
            n_act = int(np.sum(act_k4))
            if n_act == 0:
                continue
            n_rej = int(res["n_eval_k4_rejected_at_chosen"])
            eval_rej_rates.append(float(n_rej) / float(n_act))
            # Compare realized conditional net utility on K4-active Eval problems
            dy = (s_odd8["acc"][c_idx, ei] & s_odd8["corr"][c_idx, ei]).astype(np.float64)
            dw = (s_odd8["acc"][c_idx, ei] & (~s_odd8["corr"][c_idx, ei])).astype(np.float64)
            da = s_odd8["acc"][c_idx, ei].astype(np.float64)
            dc = np.maximum(0.0, s_odd8["tok"][c_idx, ei] - st4_tok[ei]) / max(1.0, float(np.mean(full_k8_tok[ei])))
            u_continue = dy - lam * (dw - ALPHA * da) - mu * dc
            realized_u_cont.append(float(np.mean(u_continue[act_k4])))
            realized_u_rej.append(float(res["full_service_c100"]))

        out_alloc[fname] = {
            "n_splits": 10,
            "mean_k4_reject_rate_on_active": round(float(np.mean(eval_rej_rates)), 4) if eval_rej_rates else 0.0,
            "mean_realized_net_util_continue_on_active": round(float(np.mean(realized_u_cont)), 5) if realized_u_cont else None,
            "mean_eval_full_c100": round(float(np.mean(realized_u_rej)), 3) if realized_u_rej else None,
            "modal_lam": collections.Counter(h["lam"] for h in hps).most_common(1)[0][0],
            "modal_mu": collections.Counter(h["mu"] for h in hps).most_common(1)[0][0],
        }
    return out_alloc


def _write_e7_md(payload: dict[str, Any]) -> None:
    lines = [
        "# WP19 E7：四格校准分解与 K4 反事实机制报告",
        "",
        f"- **Git HEAD**：`{payload['git_head']}` · **UTC**：`{payload['generated_utc']}`",
        "- **复用与边界声明**：`P vs S` 四格归因与 `DirectNetUtility / 30次打乱` 直接复用 #85 Layer 2/3；固定前缀缓存仅识别**同一轨迹顺序上的反事实动作差**，不将自然停机组与续算组的观察差解释为因果效应，且继续暂停直接效应学习的独立优效主张。",
        "",
        "## 一、`S` vs `S_Odd8` 全划分四格分解与失败桶拆解",
        "",
        "| 队列 / 档位 | 共同可行 (`n`) | 固定同门槛最大 `|dC100|` | 同门槛省流 (`dTok`) | 仅重选门槛致变化数 | 四格总 `dC100` / 规则 / 放宽 / 交互 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rkey, rv in payload["four_cell_s_vs_sodd8"].items():
        fc = rv["four_cell_jointly_feasible"]
        if fc["n_jointly_feasible"] == 0:
            lines.append(f"| `{rkey}` | 0/{rv['n_splits']} | - | - | - | - |")
            continue
        dc = fc["decompositions"]["c100"]
        dt = fc["decompositions"]["mean_tok"]
        lines.append(
            f"| `{rkey}` | {fc['n_jointly_feasible']}/{rv['n_splits']} | {fc['max_fixed_tau_c100_diff']:.4f} | "
            f"{dt['order1_fixed_tau_odd_effect']:+.1f} | {fc['n_threshold_changed']} | "
            f"{dc['total_SOdd_minus_S']:+.3f} / {dc['order1_fixed_tau_odd_effect']:+.3f} / "
            f"{dc['order1_rethresholding_effect']:+.3f} / {dc['interaction_term']:+.3f} |"
        )

    lines.extend(["", "### 全划分桶计数（`p_zs 571, M=320` 重点拆解）", ""])
    for bk, bv in payload["four_cell_s_vs_sodd8"]["pzs571_20splits_m320"]["all_split_buckets"].items():
        lines.append(f"- `{bk}`: **{bv['count']}/20** splits · mean full `dC100={bv['mean_full_service_delta_c100_pp']:+.2f}` · `dTok={bv['mean_full_service_delta_tok']:+.1f}`")

    lines.extend([
        "",
        "## 二、K4 反事实潜力结果（`DevMath-711`, `SubmitNow / RejectNow / ContinueThen S_Odd8`）",
        "",
        "| 门槛 / 人群 (`n`) | `RejectNow (C100 / W100)` | `SubmitNow (C100 / W100 / Tok)` | `Continue S_Odd8 (C100 / W100 / Tok)` | `Cont - Submit (dC100 / dW100 / dTok)` |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for tk, tv in payload["k4_counterfactuals_devmath711"].items():
        for pop in ("full_stream", "executable_leader_subpop"):
            p = tv[pop]
            cs = p["continue_minus_submit_pp"]
            lines.append(
                f"| `{tk} / {pop}` ({p['n']}) | 0.00 / 0.00 | {p['submit']['c100']:.2f} / {p['submit']['w100']:.2f} / {p['submit']['mean_tok']:.0f} | "
                f"**{p['cont']['c100']:.2f} / {p['cont']['w100']:.2f}** / {p['cont']['mean_tok']:.0f} | "
                f"{cs['dC100']:+.2f} / {cs['dW100']:+.2f} / {cs['dTok']:+.0f} |"
            )

    lines.extend(["", "## 三、`E3` 无元数据 K4 分配器净效用参数与机制摘要", ""])
    for ak, av in payload["e3_allocator_k4_mechanism"].items():
        lines.append(
            f"- `{ak}`: modal `(lam={av['modal_lam']}, mu={av['modal_mu']})` · K4-active reject rate=`{100*av['mean_k4_reject_rate_on_active']:.2f}%` · Eval Full C100=`{av['mean_eval_full_c100']}`"
        )

    (OUT_DIR / "E7_COUNTERFACTUALS_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cohorts = load_all_diagnostic_cohorts()
    p711 = load_devmath711_strict(cohorts, wmap_key="p_adapt")
    p571z = load_devmath711_strict(cohorts, wmap_key="p_zs", cohort_names=SHARED_5_COHORTS)

    taus = build_fixed40_grid(8, 1.0)

    def _s_pair(p: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any], np.ndarray]:
        kw = {"cluster_mode": "v2_online", "angle_mode": "strict", "pids": p["pids"], "refs": p["refs"], "needs_audit_policy": "keep_orig"}
        s = evaluate_policy_grid_p0(p["paths"], p["scores"], (2, 4, 6, 8), 8, taus, "S", het_tier1_agree=True, **kw)
        so = evaluate_odd_layer_certificate_for_s_p0(p["paths"], p["scores"], taus, horizon=8, base_s_arm=s, **kw)
        k8 = np.asarray([sum(int(t.get("total_tokens", 0)) for t in seq[:8]) for seq in p["paths"]], dtype=np.float64)
        return s, so, k8

    s7, so7, k8_7 = _s_pair(p711)
    s5z, so5z, k8_5z = _s_pair(p571z)

    sp7 = [(f"sp{i}", *_make_group_split_positions(p711["gids"], i)) for i in range(20)]
    sp5 = [(f"sp{i}", *_make_group_split_positions(p571z["gids"], i)) for i in range(20)]
    lo7 = [(h, np.asarray([i for i, s in enumerate(p711["srcs"]) if s != h], dtype=np.int64), np.asarray([i for i, s in enumerate(p711["srcs"]) if s == h], dtype=np.int64)) for h in DEVMATH_COHORTS]

    four_cell = {
        "padapt711_20splits_m80": _decompose_s_vs_sodd8(s7, so7, k8_7, sp7, n_hypotheses=80),
        "padapt711_20splits_m320": _decompose_s_vs_sodd8(s7, so7, k8_7, sp7, n_hypotheses=320),
        "padapt711_loso6_m320": _decompose_s_vs_sodd8(s7, so7, k8_7, lo7, n_hypotheses=320),
        "pzs571_20splits_m80": _decompose_s_vs_sodd8(s5z, so5z, k8_5z, sp5, n_hypotheses=80),
        "pzs571_20splits_m320": _decompose_s_vs_sodd8(s5z, so5z, k8_5z, sp5, n_hypotheses=320),
    }

    qtexts_711 = load_devmath711_question_texts(p711)
    cf_k4 = _evaluate_k4_counterfactuals_with_s_odd8(p711, taus_to_eval=(0.35, 0.40, 0.45))
    alloc_mech = _evaluate_e3_allocator_conditional_utility(p711, qtexts_711)

    payload = {
        "schema_version": "wp19_e7_counterfactuals_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": _git_head(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "reused_issue85_archives": {
            "p_vs_s_m1_four_cell": "results/pact_wp18/issue85_p1_dev/m1_four_cell_decomposition.json",
            "b3_direct_net_utility_and_shuffles": "results/pact_wp18/issue85_p1_dev/baseline_registry.json",
        },
        "identifiability_scope": (
            "Cached fixed-order prefix replay identifies counterfactual along-path action differences "
            "(SubmitNow on valid-leader subset vs RejectNow vs ContinueThen S_Odd8). It does not equate "
            "observational natural-stop vs continue gaps to causal treatment effects."
        ),
        "four_cell_s_vs_sodd8": four_cell,
        "k4_counterfactuals_devmath711": cf_k4,
        "e3_allocator_k4_mechanism": alloc_mech,
    }
    _write_json(OUT_DIR / "e7_counterfactuals.json", payload)
    _write_e7_md(payload)
    print(f"E7 completed in {payload['elapsed_s']}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
