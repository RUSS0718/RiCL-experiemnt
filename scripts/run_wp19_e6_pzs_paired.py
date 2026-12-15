"""WP19 E6: Paired 571-Problem (p_adapt vs p_zs) Evaluation & Controlled Score Perturbation.

Strictly compares ``p_adapt`` vs ``p_zs`` on the EXACT same 571 shared DevMath problems
(Hard-201, fresh2025, BlindDeepMath-100, Blind2026-90, P1_Blind120; excluding B1_New140
which has no p_zs). Reports four distinct tables:
  1. Fixed-threshold (same tau)
  2. Re-calibrated Full-Service (M=80 / M=320, 20 splits & 5 LOSO)
  3. Jointly-Feasible Paired Comparison (resolving S vs S_Odd8 on p_zs M=320!)
  4. Controlled synthetic score perturbation on DevMath-571 (shrinkage & Gaussian noise).

Outputs under ``results/pact_wp19/e6_pzs_paired/``:
  - ``e6_pzs_paired.json``
  - ``E6_PZS_PAIRED_REPORT.md``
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
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact import (
    LTT_DELTA,
    build_fixed40_grid,
    calibrate_ltt_arm_p0,
    evaluate_f2r_p0,
    evaluate_policy_grid_p0,
)
from ricl_experiment.pact.stopping_theory import evaluate_lossless_odd_certificate_general_p0
from ricl_experiment.pact.wp19_learn import (
    build_strict_oof_k4_learn_arm,
    extract_question_text_feature_matrix,
)
from scripts.run_pact_wp16_suite import _git_head
from scripts.run_wp18_18_1_mainline_offline import _make_group_split_positions
from scripts.run_wp18_issue85_p0_audit import _write_json
from scripts.run_wp18_issue85_p1_dev import load_devmath711_strict
from scripts.run_wp19_e3_learn import load_devmath711_question_texts
from scripts.wp17_common import load_all_diagnostic_cohorts

OUT_DIR = REPO_ROOT / "results" / "pact_wp19" / "e6_pzs_paired"
SHARED_5_COHORTS: tuple[str, ...] = (
    "Hard-201",
    "fresh2025",
    "BlindDeepMath-100",
    "Blind2026-90",
    "P1_Blind120",
)
ALPHA = 0.15
BUDGET_FRAC = 0.65


def _build_pool_arms(
    pool: Mapping[str, Any],
    *,
    x_joint_571: np.ndarray | None = None,
) -> tuple[dict[str, dict[str, Any]], np.ndarray]:
    paths, scores, gids, pids, refs = (
        pool["paths"], pool["scores"], pool["gids"], pool["pids"], pool["refs"]
    )
    taus_h8 = build_fixed40_grid(8, 1.0)
    taus_h6 = build_fixed40_grid(6, 1.0)
    common = {"cluster_mode": "v2_online", "angle_mode": "strict", "pids": pids, "refs": refs, "needs_audit_policy": "keep_orig"}

    arm_p = evaluate_policy_grid_p0(paths, scores, (2, 4, 6, 8), 8, taus_h8, "P", het_tier1_agree=True, **common)
    arm_s = evaluate_policy_grid_p0(paths, scores, (2, 4, 6, 8), 8, taus_h8, "S", het_tier1_agree=True, **common)
    arm_k6 = evaluate_policy_grid_p0(paths, scores, (2, 4, 6), 6, taus_h6, "Exact_Stop", het_tier1_agree=True, **common)
    arm_k2 = evaluate_policy_grid_p0(paths, scores, (2, 4, 6, 8), 8, taus_h8, "K2_then_Exact_Stop", het_tier1_agree=True, **common)

    arms = {
        "P": arm_p,
        "Odd8": evaluate_lossless_odd_certificate_general_p0(
            paths, scores, taus_h8, parent_policy_name="P", horizon=8, even_checkpoints=(2, 4, 6, 8),
            odd_checkpoints=(3, 5, 7), base_parent_arm=arm_p, arm_label="Odd8", **common
        ),
        "Stable": arm_s,
        "S_Odd8": evaluate_lossless_odd_certificate_general_p0(
            paths, scores, taus_h8, parent_policy_name="S", horizon=8, even_checkpoints=(2, 4, 6, 8),
            odd_checkpoints=(3, 5, 7), base_parent_arm=arm_s, arm_label="S_Odd8", **common
        ),
        "K6": arm_k6,
        "K6_Odd": evaluate_lossless_odd_certificate_general_p0(
            paths, scores, taus_h6, parent_policy_name="Exact_Stop", horizon=6, even_checkpoints=(2, 4, 6),
            odd_checkpoints=(3, 5), base_parent_arm=arm_k6, arm_label="K6_Odd", **common
        ),
        "K2_then_Exact8": arm_k2,
        "K2_then_Exact8_Odd": evaluate_lossless_odd_certificate_general_p0(
            paths, scores, taus_h8, parent_policy_name="K2_then_Exact_Stop", horizon=8, even_checkpoints=(2, 4, 6, 8),
            odd_checkpoints=(3, 5, 7), base_parent_arm=arm_k2, arm_label="K2_then_Exact8_Odd", **common
        ),
        "F2R3_LTT_per_trace": evaluate_f2r_p0(paths, gids, scores, taus_h8, m_repeat=3, horizon=8, batch_size=1, **common),
    }
    full_k8_tok = np.asarray([sum(int(t.get("total_tokens", 0)) for t in seq[:8]) for seq in paths], dtype=np.float64)
    st4_tok = np.asarray([sum(int(t.get("total_tokens", 0)) for t in seq[:4]) for seq in paths], dtype=np.float64)
    if x_joint_571 is not None:
        arms["S_Odd8_Joint_lin_OOF"] = build_strict_oof_k4_learn_arm(
            x_joint_571, gids, arms["S_Odd8"], st4_tok, full_k8_tok, alpha=ALPHA, budget_frac=BUDGET_FRAC,
            n_hypotheses=320, n_outer_folds=5, basis="linear", seed=2026571, policy_name="S_Odd8_Joint_lin_OOF"
        )
    return arms, full_k8_tok


def _eval_split_dict(
    arms: Mapping[str, Mapping[str, Any]],
    full_k8_tok: np.ndarray,
    split_pairs: list[tuple[str, np.ndarray, np.ndarray]],
    *,
    n_hypotheses: int,
) -> dict[str, Any]:
    per_arm: dict[str, Any] = {}
    for nm, arm in arms.items():
        acc = np.asarray(arm["acc"], dtype=bool)
        corr = np.asarray(arm["corr"], dtype=bool)
        tok = np.asarray(arm["tok"], dtype=np.float64)
        rows = []
        for tag, ci, ei in split_pairs:
            b_cal = BUDGET_FRAC * float(np.mean(full_k8_tok[ci]))
            b_eval = BUDGET_FRAC * float(np.mean(full_k8_tok[ei]))
            res = calibrate_ltt_arm_p0(
                acc[:, ci], corr[:, ci], tok[:, ci],
                acc[:, ei], corr[:, ei], tok[:, ei],
                (ALPHA,), n_hypotheses=n_hypotheses, delta=LTT_DELTA, budget_cap=b_cal, free_uncertified=True
            )[ALPHA]
            ev_tok = float(res["mean_tok"])
            feas = bool(res["certified"] and res["n_acc"] > 0 and ev_tok <= b_eval + 1e-6)
            rows.append({
                "tag": tag,
                "feasible": feas,
                "chosen_idx": int(res["chosen_idx"]),
                "full_c100": float(res["correct_per_100"]) if feas else 0.0,
                "full_tok": ev_tok if res["certified"] else 0.0,
                "cond_c100": float(res["correct_per_100"]),
                "mean_tok": ev_tok,
                "cond_risk_pct": (100.0 * float(res["conditional_risk"])) if res["conditional_risk"] is not None else None,
            })
        feas_r = [r for r in rows if r["feasible"]]
        per_arm[nm] = {
            "n_splits": len(rows),
            "n_feasible": len(feas_r),
            "full_service_c100": round(float(np.mean([r["full_c100"] for r in rows])), 4),
            "full_service_tok": round(float(np.mean([r["full_tok"] for r in rows])), 1),
            "cond_feasible_c100": round(float(np.mean([r["cond_c100"] for r in feas_r])), 4) if feas_r else None,
            "cond_feasible_tok": round(float(np.mean([r["mean_tok"] for r in feas_r])), 1) if feas_r else None,
            "rows": rows,
        }
    return per_arm


def _jointly_feasible_pair(a_tbl: Mapping[str, Any], b_tbl: Mapping[str, Any]) -> dict[str, Any]:
    """Compare two arms strictly on splits where BOTH arms are feasible (shared problem groups note)."""
    ra, rb = a_tbl["rows"], b_tbl["rows"]
    both = [(x, y) for x, y in zip(ra, rb, strict=True) if x["feasible"] and y["feasible"]]
    a_only = sum(1 for x, y in zip(ra, rb, strict=True) if x["feasible"] and (not y["feasible"]))
    b_only = sum(1 for x, y in zip(ra, rb, strict=True) if (not x["feasible"]) and y["feasible"])
    both_infeas = sum(1 for x, y in zip(ra, rb, strict=True) if (not x["feasible"]) and (not y["feasible"]))
    if not both:
        return {"n_both_feasible": 0, "a_only_feasible": a_only, "b_only_feasible": b_only, "both_infeasible": both_infeas}
    dc = [x["cond_c100"] - y["cond_c100"] for x, y in both]
    rho = [x["mean_tok"] / max(1.0, y["mean_tok"]) for x, y in both]
    return {
        "n_splits_total": len(ra),
        "n_both_feasible": len(both),
        "a_only_feasible": a_only,
        "b_only_feasible": b_only,
        "both_infeasible": both_infeas,
        "a_cond_c100_on_common": round(float(np.mean([x["cond_c100"] for x, _ in both])), 4),
        "b_cond_c100_on_common": round(float(np.mean([y["cond_c100"] for _, y in both])), 4),
        "delta_c100_on_common_pp": round(float(np.mean(dc)), 4),
        "a_cond_tok_on_common": round(float(np.mean([x["mean_tok"] for x, _ in both])), 1),
        "b_cond_tok_on_common": round(float(np.mean([y["mean_tok"] for _, y in both])), 1),
        "mean_tok_ratio_a_over_b": round(float(np.mean(rho)), 5),
        "note": "Resplits share problem groups across the 571 pool; counts are resplit proportions, NOT independent replications.",
    }


def _fixed_tau_pair_table(
    arms_adapt: Mapping[str, Mapping[str, Any]],
    arms_pzs: Mapping[str, Mapping[str, Any]],
    ref_idxs_adapt: Sequence[int | None],
    split_pairs: list[tuple[str, np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for nm in arms_adapt:
        if arms_adapt[nm]["acc"].shape[0] != 40 or arms_pzs[nm]["acc"].shape[0] != 40:
            continue
        vals_a, vals_z = [], []
        for sp_i, (_t, _ci, ei) in enumerate(split_pairs):
            idx = ref_idxs_adapt[sp_i]
            if idx is None or idx < 0:
                continue
            aa, ya, ta = arms_adapt[nm]["acc"][idx, ei], arms_adapt[nm]["corr"][idx, ei], arms_adapt[nm]["tok"][idx, ei]
            az, yz, tz = arms_pzs[nm]["acc"][idx, ei], arms_pzs[nm]["corr"][idx, ei], arms_pzs[nm]["tok"][idx, ei]
            vals_a.append((100.0 * float(np.mean(aa & ya)), float(np.mean(ta))))
            vals_z.append((100.0 * float(np.mean(az & yz)), float(np.mean(tz))))
        out[nm] = {
            "p_adapt_c100": round(float(np.mean([x[0] for x in vals_a])), 4),
            "p_adapt_tok": round(float(np.mean([x[1] for x in vals_a])), 1),
            "p_zs_c100": round(float(np.mean([x[0] for x in vals_z])), 4),
            "p_zs_tok": round(float(np.mean([x[1] for x in vals_z])), 1),
            "delta_c100_pzs_minus_padapt": round(float(np.mean([z[0] - a[0] for a, z in zip(vals_a, vals_z, strict=True)])), 4),
        }
    return out


def _controlled_perturbation_sim(
    pool_adapt: Mapping[str, Any],
    split_pairs: list[tuple[str, np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Synthetic verifier degradation simulation on DevMath-571: shrinkage to 0.5 & Gaussian noise."""
    paths, scores, pids, refs = (
        pool_adapt["paths"], pool_adapt["scores"], pool_adapt["pids"], pool_adapt["refs"]
    )
    taus_h8 = build_fixed40_grid(8, 1.0)
    common = {"cluster_mode": "v2_online", "angle_mode": "strict", "pids": pids, "refs": refs, "needs_audit_policy": "keep_orig"}
    full_k8_tok = np.asarray([sum(int(t.get("total_tokens", 0)) for t in seq[:8]) for seq in paths], dtype=np.float64)
    rng = np.random.default_rng(20261215)

    def _run_one(sc_list: list[list[float]]) -> dict[str, Any]:
        s_a = evaluate_policy_grid_p0(paths, sc_list, (2, 4, 6, 8), 8, taus_h8, "S", het_tier1_agree=True, **common)
        so8_a = evaluate_lossless_odd_certificate_general_p0(
            paths, sc_list, taus_h8, parent_policy_name="S", horizon=8, even_checkpoints=(2, 4, 6, 8),
            odd_checkpoints=(3, 5, 7), base_parent_arm=s_a, arm_label="S_Odd8", **common
        )
        k2_a = evaluate_policy_grid_p0(paths, sc_list, (2, 4, 6, 8), 8, taus_h8, "K2_then_Exact_Stop", het_tier1_agree=True, **common)
        k2o_a = evaluate_lossless_odd_certificate_general_p0(
            paths, sc_list, taus_h8, parent_policy_name="K2_then_Exact_Stop", horizon=8, even_checkpoints=(2, 4, 6, 8),
            odd_checkpoints=(3, 5, 7), base_parent_arm=k2_a, arm_label="K2_then_Exact8_Odd", **common
        )
        tbl320 = _eval_split_dict({"Stable": s_a, "S_Odd8": so8_a, "K2_then_Exact8_Odd": k2o_a}, full_k8_tok, split_pairs, n_hypotheses=320)
        return {
            "S_feas": tbl320["Stable"]["n_feasible"],
            "S_full_c100": tbl320["Stable"]["full_service_c100"],
            "S_Odd8_feas": tbl320["S_Odd8"]["n_feasible"],
            "S_Odd8_full_c100": tbl320["S_Odd8"]["full_service_c100"],
            "S_Odd8_cond_tok": tbl320["S_Odd8"]["cond_feasible_tok"],
            "K2_Odd_feas": tbl320["K2_then_Exact8_Odd"]["n_feasible"],
            "K2_Odd_full_c100": tbl320["K2_then_Exact8_Odd"]["full_service_c100"],
            "common_S_vs_SOdd8": {
                k: v
                for k, v in _jointly_feasible_pair(tbl320["S_Odd8"], tbl320["Stable"]).items()
                if k != "note"
            },
        }

    shrink_out = {}
    for lam in (0.0, 0.2, 0.4, 0.6, 0.8):
        sc_shr = [[round((1.0 - lam) * w + lam * 0.5, 6) for w in ws] for ws in scores]
        shrink_out[f"shrink_{lam:.1f}"] = _run_one(sc_shr)

    noise_out = {}
    for sig in (0.05, 0.10, 0.20, 0.30):
        # Average metrics across 3 independent Gaussian perturbation draws
        draws = []
        for _ in range(3):
            sc_n = [[float(np.clip(w + rng.normal(0.0, sig), 0.0, 1.0)) for w in ws] for ws in scores]
            draws.append(_run_one(sc_n))
        noise_out[f"gauss_{sig:.2f}"] = {
            "S_feas_mean": round(float(np.mean([d["S_feas"] for d in draws])), 2),
            "S_full_c100": round(float(np.mean([d["S_full_c100"] for d in draws])), 3),
            "S_Odd8_feas_mean": round(float(np.mean([d["S_Odd8_feas"] for d in draws])), 2),
            "S_Odd8_full_c100": round(float(np.mean([d["S_Odd8_full_c100"] for d in draws])), 3),
            "K2_Odd_feas_mean": round(float(np.mean([d["K2_Odd_feas"] for d in draws])), 2),
            "K2_Odd_full_c100": round(float(np.mean([d["K2_Odd_full_c100"] for d in draws])), 3),
        }
    return {"note": "Synthetic perturbation on DevMath-571; real unadapted scorer is p_zs.", "shrink_toward_0_5": shrink_out, "gaussian_noise": noise_out}


def _strip_rows(tbl: Mapping[str, Any]) -> dict[str, Any]:
    return {nm: {k: v for k, v in d.items() if k != "rows"} for nm, d in tbl.items()}


def _write_e6_md(payload: dict[str, Any]) -> None:
    lines = [
        "# WP19 E6：严格配对 571 题（`p_adapt` vs `p_zs`）与可控评分扰动报告",
        "",
        f"- **Git HEAD**：`{payload['git_head']}` · **UTC**：`{payload['generated_utc']}`",
        "- **严格配对边界**：共同 5 队列 `n=571`（`Hard-201, fresh2025, BlindDeepMath-100, Blind2026-90, P1_Blind120`；已排除缺 `p_zs` 的 `B1_New140`，严禁 `711` vs `571` 差值归因）；20 次重拆共享题组，可行划分占比为重拆比例，不作 20 次独立复现。",
        "",
        "## 一、全流对比（`p_adapt` vs `p_zs`, `M=80` 与 `M=320`）",
        "",
        "| 策略臂 | `M=80 p_adapt` (`feas / C100 / Tok`) | `M=80 p_zs` (`feas / C100 / Tok`) | `M=320 p_adapt` (`feas / C100 / Tok`) | `M=320 p_zs` (`feas / C100 / Tok`) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    a80, z80 = payload["tables_recalibrated"]["padapt_20splits_m80"], payload["tables_recalibrated"]["pzs_20splits_m80"]
    a320, z320 = payload["tables_recalibrated"]["padapt_20splits_m320"], payload["tables_recalibrated"]["pzs_20splits_m320"]
    for nm in a80:
        def _fmt(r: Mapping[str, Any]) -> str:
            return f"{r['n_feasible']}/{r['n_splits']} / **{r['full_service_c100']:.2f}** / {r['full_service_tok']:.0f}"
        lines.append(f"| `{nm}` | {_fmt(a80[nm])} | {_fmt(z80[nm])} | {_fmt(a320[nm])} | {_fmt(z320[nm])} |")

    lines.extend([
        "",
        "## 二、共同可行配对拆解（`p_zs 571`, `M=320` — 解释全流差与可交付增益）",
        "",
        "| 配对 (`A vs B`) | 共同可行 (`n/20`) | 仅 A / 仅 B / 双不 | 共同子集 `A C100` | 共同子集 `B C100` | `dC100 (A-B)` | `Tok 比 A/B` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for pk, pv in payload["jointly_feasible_paired"]["pzs_m320"].items():
        if pv["n_both_feasible"] == 0:
            lines.append(f"| `{pk}` | 0 | {pv['a_only_feasible']} / {pv['b_only_feasible']} / {pv['both_infeasible']} | - | - | - | - |")
        else:
            lines.append(
                f"| `{pk}` | **{pv['n_both_feasible']}/20** | {pv['a_only_feasible']} / {pv['b_only_feasible']} / {pv['both_infeasible']} | "
                f"{pv['a_cond_c100_on_common']:.2f} | {pv['b_cond_c100_on_common']:.2f} | "
                f"{pv['delta_c100_on_common_pp']:+.2f} | {pv['mean_tok_ratio_a_over_b']:.4f} |"
            )

    lines.extend([
        "",
        "## 三、固定同门槛 (`tau_S(p_adapt)`) 切换 `p_adapt -> p_zs`（仅换分不重选门槛）",
        "",
        "| 策略臂 | `p_adapt C100 / Tok` | `p_zs C100 / Tok` | `dC100 (p_zs - p_adapt)` |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for nm, fx in payload["fixed_tau_padapt_anchor_m320"].items():
        lines.append(f"| `{nm}` | {fx['p_adapt_c100']:.2f} / {fx['p_adapt_tok']:.0f} | {fx['p_zs_c100']:.2f} / {fx['p_zs_tok']:.0f} | {fx['delta_c100_pzs_minus_padapt']:+.2f} |")

    lines.extend([
        "",
        "## 四、可控评分扰动模拟（DevMath-571 合成退化实验，`M=320`）",
        "",
        "| 扰动条件 | `Stable feas / C100` | `S_Odd8 feas / C100` | `K2_then_Exact8_Odd feas / C100` |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for sk, sv in payload["controlled_perturbation_m320"]["shrink_toward_0_5"].items():
        lines.append(f"| `{sk}` | {sv['S_feas']}/20 / {sv['S_full_c100']:.2f} | **{sv['S_Odd8_feas']}/20 / {sv['S_Odd8_full_c100']:.2f}** | {sv['K2_Odd_feas']}/20 / {sv['K2_Odd_full_c100']:.2f} |")
    for nk, nv in payload["controlled_perturbation_m320"]["gaussian_noise"].items():
        lines.append(f"| `{nk}` (3次均值) | {nv['S_feas_mean']:.1f}/20 / {nv['S_full_c100']:.2f} | **{nv['S_Odd8_feas_mean']:.1f}/20 / {nv['S_Odd8_full_c100']:.2f}** | {nv['K2_Odd_feas_mean']:.1f}/20 / {nv['K2_Odd_full_c100']:.2f} |")

    (OUT_DIR / "E6_PZS_PAIRED_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cohorts = load_all_diagnostic_cohorts()
    pool_adapt = load_devmath711_strict(cohorts, wmap_key="p_adapt", cohort_names=SHARED_5_COHORTS)
    pool_zs = load_devmath711_strict(cohorts, wmap_key="p_zs", cohort_names=SHARED_5_COHORTS)

    assert len(pool_adapt["pids"]) == 571 and len(pool_zs["pids"]) == 571
    assert pool_adapt["full_pids"] == pool_zs["full_pids"]
    assert pool_adapt["gids"] == pool_zs["gids"]

    # Build aligned 571 question+prefix feature matrix for OOF E3 arm comparison
    pool_711 = load_devmath711_strict(cohorts, wmap_key="p_adapt")
    qt_711 = load_devmath711_question_texts(pool_711)
    qmap_571 = dict(zip(pool_711["full_pids"], qt_711, strict=True))
    qt_571 = [qmap_571[fp] for fp in pool_adapt["full_pids"]]
    xq_571 = extract_question_text_feature_matrix(qt_571)
    from ricl_experiment.pact import extract_k4_feature_matrix
    xj_adapt = np.hstack([xq_571, extract_k4_feature_matrix(pool_adapt["paths"], pool_adapt["scores"])])
    xj_zs = np.hstack([xq_571, extract_k4_feature_matrix(pool_zs["paths"], pool_zs["scores"])])

    arms_a, k8_a = _build_pool_arms(pool_adapt, x_joint_571=xj_adapt)
    arms_z, k8_z = _build_pool_arms(pool_zs, x_joint_571=xj_zs)

    gids = pool_adapt["gids"]
    srcs = pool_adapt["srcs"]
    splits_20 = [(f"sp{s}", *_make_group_split_positions(gids, s)) for s in range(20)]
    loso_5 = [
        (
            h,
            np.asarray([i for i, s in enumerate(srcs) if s != h], dtype=np.int64),
            np.asarray([i for i, s in enumerate(srcs) if s == h], dtype=np.int64),
        )
        for h in SHARED_5_COHORTS
    ]

    t_a80 = _eval_split_dict(arms_a, k8_a, splits_20, n_hypotheses=80)
    t_a320 = _eval_split_dict(arms_a, k8_a, splits_20, n_hypotheses=320)
    t_z80 = _eval_split_dict(arms_z, k8_z, splits_20, n_hypotheses=80)
    t_z320 = _eval_split_dict(arms_z, k8_z, splits_20, n_hypotheses=320)
    l_a320 = _eval_split_dict(arms_a, k8_a, loso_5, n_hypotheses=320)
    l_z320 = _eval_split_dict(arms_z, k8_z, loso_5, n_hypotheses=320)

    pairs_to_check = [
        ("S_Odd8_vs_Stable", "S_Odd8", "Stable"),
        ("S_Odd8_vs_Odd8", "S_Odd8", "Odd8"),
        ("S_Odd8_vs_K2_then_Exact8_Odd", "S_Odd8", "K2_then_Exact8_Odd"),
        ("S_Odd8_vs_K6_Odd", "S_Odd8", "K6_Odd"),
        ("S_Odd8_vs_F2R3_LTT_per_trace", "S_Odd8", "F2R3_LTT_per_trace"),
        ("S_Odd8_Joint_lin_OOF_vs_Stable", "S_Odd8_Joint_lin_OOF", "Stable"),
        ("S_Odd8_Joint_lin_OOF_vs_S_Odd8", "S_Odd8_Joint_lin_OOF", "S_Odd8"),
        ("S_Odd8_Joint_lin_OOF_vs_K2_then_Exact8_Odd", "S_Odd8_Joint_lin_OOF", "K2_then_Exact8_Odd"),
    ]
    jf_paired = {
        "padapt_m320": {pk: _jointly_feasible_pair(t_a320[a], t_a320[b]) for pk, a, b in pairs_to_check},
        "pzs_m320": {pk: _jointly_feasible_pair(t_z320[a], t_z320[b]) for pk, a, b in pairs_to_check},
        "pzs_m80": {pk: _jointly_feasible_pair(t_z80[a], t_z80[b]) for pk, a, b in pairs_to_check},
    }
    ref_idxs_320 = [r["chosen_idx"] if r["feasible"] else None for r in t_a320["Stable"]["rows"]]
    fixed_tau_tbl = _fixed_tau_pair_table(arms_a, arms_z, ref_idxs_320, splits_20)
    pert = _controlled_perturbation_sim(pool_adapt, splits_20)

    payload = {
        "schema_version": "wp19_e6_pzs_paired_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": _git_head(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_shared_problems": 571,
        "shared_cohorts": list(SHARED_5_COHORTS),
        "excluded_cohort": "B1_New140 (no p_zs)",
        "tables_recalibrated": {
            "padapt_20splits_m80": _strip_rows(t_a80),
            "padapt_20splits_m320": _strip_rows(t_a320),
            "pzs_20splits_m80": _strip_rows(t_z80),
            "pzs_20splits_m320": _strip_rows(t_z320),
            "padapt_loso5_m320": _strip_rows(l_a320),
            "pzs_loso5_m320": _strip_rows(l_z320),
        },
        "jointly_feasible_paired": jf_paired,
        "fixed_tau_padapt_anchor_m320": fixed_tau_tbl,
        "controlled_perturbation_m320": pert,
    }
    _write_json(OUT_DIR / "e6_pzs_paired.json", payload)
    _write_e6_md(payload)
    print(f"E6 completed in {payload['elapsed_s']}s -> {OUT_DIR}")
    print("p_zs M=320 S_Odd8 vs Stable common-feasible:", json.dumps(jf_paired["pzs_m320"]["S_Odd8_vs_Stable"], indent=2))


if __name__ == "__main__":
    main()
