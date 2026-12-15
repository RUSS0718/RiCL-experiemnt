"""WP19 E5: Minimum Feasible Budget Phase Diagram B*(Pi, alpha, gamma) & Infeasibility Breakdown.

Strictly offline (0 API / 0 GPU). Sweeps alpha in {0.10, 0.15}, gamma in {75, 80, 85},
budget caps 0.45..0.90x + uncapped, M=80 & M=320, plus Cal sample-size sensitivity
N_cal in {150, 250, 355, 500, 600} via 500-rep GID bootstrap.

Outputs under ``results/pact_wp19/e5_phase_diagram/``:
  - ``e5_phase_diagram.json``
  - ``E5_PHASE_DIAGRAM_REPORT.md``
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
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact import (
    LTT_DELTA,
    calibrate_ltt_arm_p0,
    evaluate_f2r_p0,
)
from ricl_experiment.pact.certification import build_provenance_manifest
from ricl_experiment.pact.phase_diagram import (
    compute_min_feasible_budget_point,
    compute_pooled_min_feasible_budget,
)
from ricl_experiment.pact.stopping_theory import evaluate_lossless_odd_certificate_general_p0
from scripts.run_pact_wp16_suite import _git_head
from scripts.run_wp18_18_1_mainline_offline import _make_group_split_positions
from scripts.run_wp18_issue85_p0_audit import _write_json
from scripts.run_wp18_issue85_p1_dev import build_p0_arm_suite, load_devmath711_strict

OUT_DIR = REPO_ROOT / "results" / "pact_wp19" / "e5_phase_diagram"
E3_NPZ_PATH = REPO_ROOT / "results" / "pact_wp19" / "e3_learn_nofeatures" / "e3_oof_frozen_arms.npz"

ALPHAS = (0.10, 0.15)
GAMMAS = (75.0, 80.0, 85.0)
BUDGET_FRACS = (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, None)
NCAL_LIST = (150, 250, 355, 500, 600)


def _summarize_20splits_phase(
    arms: Mapping[str, Mapping[str, Any]],
    full_k8_tok: np.ndarray,
    split_pairs: list[tuple[np.ndarray, np.ndarray]],
    *,
    alpha: float,
    gamma: float,
    n_hypotheses: int,
) -> dict[str, Any]:
    out_arms: dict[str, Any] = {}
    cap_keys = ["uncapped" if b is None else f"{b:.2f}x" for b in BUDGET_FRACS]

    for nm, arm in arms.items():
        b_stars = []
        reasons: collections.Counter[str] = collections.Counter()
        cap_counts: dict[str, int] = dict.fromkeys(cap_keys, 0)
        cap_reasons: dict[str, collections.Counter[str]] = {ck: collections.Counter() for ck in cap_keys}
        cap_eval_c100: dict[str, list[float]] = {ck: [] for ck in cap_keys}
        fixed065_cal = fixed065_ev_bud = fixed065_ev_rsk = fixed065_ev_gam = fixed065_all = 0

        for ci, ei in split_pairs:
            res = compute_min_feasible_budget_point(
                arm, full_k8_tok, ci, ei, alpha=alpha, gamma=gamma,
                budget_fracs=BUDGET_FRACS, n_hypotheses=n_hypotheses,
            )
            bs = res["b_star"]
            b_stars.append(bs)
            reasons[bs["reason"]] += 1
            for ck, cv in res["cap_curve"].items():
                if cv["feasible"]:
                    cap_counts[ck] += 1
                cap_reasons[ck][cv["reason"]] += 1
                cap_eval_c100[ck].append(float(cv["eval_c100"]))

            # Standard LTT fixed 0.65xK8 cap (no gamma constraint during Cal selection)
            b_cal_65 = 0.65 * float(np.mean(full_k8_tok[ci]))
            b_ev_65 = 0.65 * float(np.mean(full_k8_tok[ei]))
            ev65 = calibrate_ltt_arm_p0(
                arm["acc"][:, ci], arm["corr"][:, ci], arm["tok"][:, ci],
                arm["acc"][:, ei], arm["corr"][:, ei], arm["tok"][:, ei],
                (alpha,), n_hypotheses=n_hypotheses, delta=LTT_DELTA, budget_cap=b_cal_65, free_uncertified=True,
            )[float(alpha)]
            cal65_ok = bool(ev65["certified"])
            bud65_ok = bool(cal65_ok and ev65["n_acc"] > 0 and float(ev65["mean_tok"]) <= b_ev_65 + 1e-6)
            rsk65_ok = bool(cal65_ok and ev65["conditional_risk"] is not None and float(ev65["conditional_risk"]) <= alpha + 1e-12)
            gam65_ok = bool(cal65_ok and float(ev65["correct_per_100"]) >= gamma - 1e-12)
            all65_ok = bool(bud65_ok and rsk65_ok and gam65_ok)
            fixed065_cal += int(cal65_ok)
            fixed065_ev_bud += int(bud65_ok)
            fixed065_ev_rsk += int(bud65_ok and rsk65_ok)
            fixed065_ev_gam += int(bud65_ok and gam65_ok)
            fixed065_all += int(all65_ok)

        feas_bs = [b for b in b_stars if b["feasible"]]
        ag_ok_cnt = sum(1 for b in feas_bs if b.get("eval_meets_alpha") and b.get("eval_meets_gamma"))
        ho_ok_cnt = sum(1 for b in feas_bs if b.get("eval_joint_ok"))
        cal_fr = [float(b["cal_frac_k8"]) for b in feas_bs]
        ev_fr = [float(b["eval_frac_k8"]) for b in feas_bs]
        cal_tok = [float(b["cal_mean_cost"]) for b in feas_bs]
        ev_tok = [float(b["eval_mean_cost"]) for b in feas_bs]

        out_arms[nm] = {
            "n_splits": len(split_pairs),
            "n_b_star_feasible": len(feas_bs),
            "b_star_feas_rate": round(len(feas_bs) / float(len(split_pairs)), 4),
            "n_b_star_eval_alpha_gamma_ok": int(ag_ok_cnt),
            "b_star_eval_alpha_gamma_rate": round(ag_ok_cnt / float(len(split_pairs)), 4),
            "n_b_star_holdout_joint_ok": int(ho_ok_cnt),
            "b_star_holdout_joint_rate": round(ho_ok_cnt / float(len(split_pairs)), 4),
            "b_star_reasons": dict(reasons),
            "b_star_cal_frac_median": round(float(np.median(cal_fr)), 4) if cal_fr else None,
            "b_star_cal_frac_iqr": [round(float(x), 4) for x in np.percentile(cal_fr, [25, 75])] if cal_fr else None,
            "b_star_cal_frac_p5_p95": [round(float(x), 4) for x in np.percentile(cal_fr, [5, 95])] if cal_fr else None,
            "b_star_eval_frac_median": round(float(np.median(ev_fr)), 4) if ev_fr else None,
            "b_star_cal_tok_median": round(float(np.median(cal_tok)), 1) if cal_tok else None,
            "b_star_eval_tok_median": round(float(np.median(ev_tok)), 1) if ev_tok else None,
            "b_star_eval_meets_gamma_rate": round(float(np.mean([b["eval_meets_gamma"] for b in feas_bs])), 4) if feas_bs else None,
            "b_star_eval_meets_alpha_rate": round(float(np.mean([b["eval_meets_alpha"] for b in feas_bs])), 4) if feas_bs else None,
            "fixed_065x_ltt_breakdown": {
                "n_cal_feasible": int(fixed065_cal),
                "n_eval_budget_ok": int(fixed065_ev_bud),
                "n_eval_budget_and_risk_ok": int(fixed065_ev_rsk),
                "n_eval_budget_and_gamma_ok": int(fixed065_ev_gam),
                "n_eval_budget_risk_gamma_all_ok": int(fixed065_all),
            },
            "cap_feasibility_curve": {
                ck: {
                    "n_feasible": cap_counts[ck],
                    "feas_rate": round(cap_counts[ck] / float(len(split_pairs)), 4),
                    "mean_full_c100": round(float(np.mean(cap_eval_c100[ck])), 3),
                    "reasons": dict(cap_reasons[ck]),
                }
                for ck in cap_keys
            },
        }

    # Pooled candidate set Pi* across all arms in arms (if M matched or total pool noted)
    pooled_rows = [
        compute_pooled_min_feasible_budget(arms, full_k8_tok, ci, ei, alpha=alpha, gamma=gamma, n_hypotheses=n_hypotheses)
        for ci, ei in split_pairs
    ]
    p_feas = [r for r in pooled_rows if r["feasible"]]
    p_ag_ok = sum(1 for r in p_feas if r.get("eval_meets_alpha") and r.get("eval_meets_gamma"))
    p_ho_ok = sum(1 for r in p_feas if r.get("eval_joint_ok"))
    out_arms["Pooled_Pi"] = {
        "n_splits": len(split_pairs),
        "n_b_star_feasible": len(p_feas),
        "b_star_feas_rate": round(len(p_feas) / float(len(split_pairs)), 4),
        "n_b_star_eval_alpha_gamma_ok": int(p_ag_ok),
        "b_star_eval_alpha_gamma_rate": round(p_ag_ok / float(len(split_pairs)), 4),
        "n_b_star_holdout_joint_ok": int(p_ho_ok),
        "b_star_holdout_joint_rate": round(p_ho_ok / float(len(split_pairs)), 4),
        "b_star_cal_frac_median": round(float(np.median([r["cal_frac_k8"] for r in p_feas])), 4) if p_feas else None,
        "b_star_eval_frac_median": round(float(np.median([r["eval_frac_k8"] for r in p_feas])), 4) if p_feas else None,
        "chosen_arm_counts": dict(collections.Counter(r["chosen_arm"] for r in p_feas if r["chosen_arm"])),
    }
    return out_arms


def _ncal_sensitivity_bootstrap(
    arms: Mapping[str, Mapping[str, Any]],
    full_k8_tok: np.ndarray,
    *,
    alpha: float = 0.15,
    gamma: float = 80.0,
    n_hypotheses: int = 320,
    n_reps: int = 500,
    seed: int = 20261215,
) -> dict[str, Any]:
    """Bootstrap Cal sets of size N_cal in {150..600} with Eval size 355 to measure uncertainty in B*."""
    n_pop = len(full_k8_tok)
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {}
    for n_cal in NCAL_LIST:
        cal_draws = [rng.integers(0, n_pop, size=n_cal, dtype=np.int64) for _ in range(n_reps)]
        ev_draws = [rng.integers(0, n_pop, size=355, dtype=np.int64) for _ in range(n_reps)]
        arm_dict = {}
        for nm, arm in arms.items():
            fr_vals = []
            reasons: collections.Counter[str] = collections.Counter()
            for ci, ei in zip(cal_draws, ev_draws, strict=True):
                bs = compute_min_feasible_budget_point(
                    arm, full_k8_tok, ci, ei, alpha=alpha, gamma=gamma,
                    budget_fracs=(None,), n_hypotheses=n_hypotheses,
                )["b_star"]
                reasons[bs["reason"]] += 1
                if bs["feasible"]:
                    fr_vals.append(float(bs["cal_frac_k8"]))
            arm_dict[nm] = {
                "n_cal": n_cal,
                "n_reps": n_reps,
                "feas_rate": round(len(fr_vals) / float(n_reps), 4),
                "cal_frac_median": round(float(np.median(fr_vals)), 4) if fr_vals else None,
                "cal_frac_iqr": [round(float(x), 4) for x in np.percentile(fr_vals, [25, 75])] if fr_vals else None,
                "cal_frac_p5_p95": [round(float(x), 4) for x in np.percentile(fr_vals, [5, 95])] if fr_vals else None,
                "reasons": dict(reasons),
            }
        out[str(n_cal)] = arm_dict
    return out


def _write_e5_md(payload: dict[str, Any]) -> None:
    lines = [
        "# WP19 E5：风险–服务目标–最低可行预算相图 `B*(Pi, alpha, gamma)` 报告",
        "",
        f"- **Git HEAD**：`{payload['git_head']}` · **UTC**：`{payload['generated_utc']}`",
        "- **严格约定**：不可行划分明确记为不可行与原因分类（`risk_uncertified` / `c100_below_gamma_cal` / `budget_exceeded_cal`），**严禁回填 0 费用**。`B*` 为相对同题 `Full-K8` 的最小可行 Cal 预算比例。",
        "",
        "## 一、`alpha = 15%` 主风险档下各服务目标 `gamma = 75 / 80 / 85` 的最低可行预算 (`M=80` vs `M=320`)",
        "",
        "| 策略臂 | `M=80 g=75` 可行/中位 `B*` | `M=80 g=80` 可行/中位 `B*` | `M=80 g=85` 可行/中位 `B*` | `M=320 g=75` 可行/中位 `B*` | `M=320 g=80` 可行/中位 `B*` | `M=320 g=85` 可行/中位 `B*` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    def _cell(tbl: Mapping[str, Any], arm: str) -> str:
        r = tbl[arm]
        if r["b_star_cal_frac_median"] is None:
            top_r = max(r["b_star_reasons"].items(), key=lambda x: x[1])[0] if r.get("b_star_reasons") else "infeas"
            return f"0/{r['n_splits']} (`{top_r}`)"
        return f"{r['n_b_star_feasible']}/{r['n_splits']} (**{r['b_star_cal_frac_median']:.3f}×**)"

    arms_order = list(payload["phase_grid"]["m80"]["a0.15_g80.0"].keys())
    for arm in arms_order:
        lines.append(
            f"| `{arm}` | "
            + " | ".join(
                _cell(payload["phase_grid"][mkey][f"a0.15_g{g:.1f}"], arm)
                for mkey in ("m80", "m320")
                for g in GAMMAS
            )
            + " |"
        )

    lines.extend([
        "",
        "## 二、`alpha = 10%` 严格风险档敏感性 (`gamma = 75 / 80`)",
        "",
        "| 策略臂 | `M=80 a=10% g=75` | `M=80 a=10% g=80` | `M=320 a=10% g=75` | `M=320 a=10% g=80` |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for arm in arms_order:
        lines.append(
            f"| `{arm}` | "
            + " | ".join(
                _cell(payload["phase_grid"][mkey][f"a0.10_g{g:.1f}"], arm)
                for mkey in ("m80", "m320")
                for g in (75.0, 80.0)
            )
            + " |"
        )

    lines.extend([
        "",
        "## 三、校准样本量 `N_cal = 150..600` 对 `B*` 与可行率的影响 (`alpha=15%, gamma=80, M=320`, 500次重采)",
        "",
        "| 策略臂 | `N=150` 可行 / 中位 `B*` | `N=250` 可行 / 中位 `B*` | `N=355` 可行 / 中位 `B*` | `N=500` 可行 / 中位 `B*` | `N=600` 可行 / 中位 `B*` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    nc_tbl = payload["ncal_sensitivity_m320_a15_g80"]
    for arm in list(nc_tbl["150"].keys()):
        cells = []
        for ncal in NCAL_LIST:
            r = nc_tbl[str(ncal)][arm]
            med = f"{r['cal_frac_median']:.3f}×" if r["cal_frac_median"] is not None else "NA"
            cells.append(f"{100*r['feas_rate']:.1f}% / {med}")
        lines.append(f"| `{arm}` | " + " | ".join(cells) + " |")

    ho_tbl = payload["phase_grid"]["m320"]["a0.15_g80.0"]
    ag_summary = ", ".join(
        f"`{a}` {ho_tbl[a]['n_b_star_eval_alpha_gamma_ok']}/20"
        for a in ("S_Odd8", "S_Odd8_Q_lin_OOF", "K2_then_Exact8_Odd", "K2_Exact8_Odd_Joint_lin_OOF", "S_Odd8_Joint_lin_OOF")
        if a in ho_tbl
    )
    lines.extend([
        "",
        "## 四、`Eval` 留出联合泛化审计（`alpha=15%, gamma=80, M=320`）与非稳态分布边界",
        "",
        "- **双重留出指标说明**：在 `Cal` 锁定 `B*` 对应单一门槛后，(1) **`Eval (α & γ)`** 检验 `eval_risk <= alpha` 且 `eval_c100 >= gamma`；(2) **严格 `eval_joint_ok`** 额外要求 `eval_frac_k8 <= cal_frac_k8 + 1e-6`。",
        f"- **样本外 `B*` 波动与胜者诅咒效应**：由于 `B*` 在 `Cal` 上主动挑选**最低成本**可行门槛（post-selection downward bias），在 `50/50` 切分（`~355` 题）下 `Eval` 成本比例普遍向均值回归上浮（如 `S_Odd8`: `{ho_tbl['S_Odd8']['b_star_cal_frac_median']:.3f}× -> {ho_tbl['S_Odd8']['b_star_eval_frac_median']:.3f}×`），因此 `Eval (α & γ)` 达标率（{ag_summary}）高于附带严苛成本不回弹条件的 `eval_joint_ok`。同时 Clopper–Pearson 保证仅对 i.i.d. 分布成立，**不宣称跨分布最差组风险恒定**（例如在 DevMath-711 LOSO `M=320` 上，`S_Odd8` 最差组 `P1_Blind120` 的已答风险为 **`25.42%`** > `15%`）。",
        "",
        "| 策略臂 | `Cal` 可行 (/20) | `Eval (α & γ)` (/20) | `Eval` 严格联合达标 `eval_joint_ok` (/20) | 中位 `Cal B*` | 中位 `Eval B*` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for arm in arms_order:
        r = ho_tbl[arm]
        c_med = f"{r['b_star_cal_frac_median']:.3f}×" if r["b_star_cal_frac_median"] is not None else "NA"
        e_med = f"{r['b_star_eval_frac_median']:.3f}×" if r["b_star_eval_frac_median"] is not None else "NA"
        lines.append(
            f"| `{arm}` | {r['n_b_star_feasible']}/{r['n_splits']} | **{r['n_b_star_eval_alpha_gamma_ok']}/{r['n_splits']}** ({100.0 * r['b_star_eval_alpha_gamma_rate']:.0f}%) | "
            f"{r['n_b_star_holdout_joint_ok']}/{r['n_splits']} ({100.0 * r['b_star_holdout_joint_rate']:.0f}%) | {c_med} | {e_med} |"
        )

    lines.extend([
        "",
        "## 五、`B*` 模式 vs 固定 `0.65×K8` 预算帽对照（`alpha=15%, gamma=80, M=320`）",
        "",
        "- **用途区分**：`gamma=80` 仅用于相图与既定 `B*` 选点研究，**不构成 `G3` 主检验额外否决条件**。",
        "",
        "| 策略臂 | `B*`: Cal可行 / Eval(`α&γ`) / Eval(`α&γ&费用≤Cal`) | 固定 `0.65×K8`: Cal可行 / Eval预算&风险 / Eval预算&风险&`γ` |",
        "| :--- | :---: | :---: |",
    ])
    for arm in arms_order:
        r = ho_tbl[arm]
        fx = r.get("fixed_065x_ltt_breakdown")
        fx_s = (
            f"{fx['n_cal_feasible']}/20 / {fx['n_eval_budget_and_risk_ok']}/20 / {fx['n_eval_budget_risk_gamma_all_ok']}/20"
            if fx is not None
            else "NA (pooled)"
        )
        lines.append(
            f"| `{arm}` | {r['n_b_star_feasible']}/20 / {r['n_b_star_eval_alpha_gamma_ok']}/20 / {r['n_b_star_holdout_joint_ok']}/20 | {fx_s} |"
        )

    (OUT_DIR / "E5_PHASE_DIAGRAM_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not E3_NPZ_PATH.is_file():
        raise FileNotFoundError(f"Missing E3 OOF npz: {E3_NPZ_PATH}")

    pool = load_devmath711_strict(wmap_key="p_adapt")
    paths, scores, gids, pids, refs = pool["paths"], pool["scores"], pool["gids"], pool["pids"], pool["refs"]
    suite = build_p0_arm_suite(pool)
    taus_h8 = suite["taus_h8"]
    taus_h6 = suite["taus_h6"]
    full_k8_tok = suite["full_k8_tok_vec"]
    common_kw = {"cluster_mode": "v2_online", "angle_mode": "strict", "pids": pids, "refs": refs, "needs_audit_policy": "keep_orig"}

    base_arms = suite["arms"]
    arms: dict[str, dict[str, Any]] = {
        "P": base_arms["P"],
        "Odd8": evaluate_lossless_odd_certificate_general_p0(
            paths, scores, taus_h8, parent_policy_name="P", horizon=8, even_checkpoints=(2, 4, 6, 8), odd_checkpoints=(3, 5, 7),
            base_parent_arm=base_arms["P"], arm_label="Odd8", **common_kw
        ),
        "Stable": base_arms["Stable"],
        "S_Odd8": evaluate_lossless_odd_certificate_general_p0(
            paths, scores, taus_h8, parent_policy_name="S", horizon=8, even_checkpoints=(2, 4, 6, 8), odd_checkpoints=(3, 5, 7),
            base_parent_arm=base_arms["Stable"], arm_label="S_Odd8", **common_kw
        ),
        "K6": base_arms["K6"],
        "K6_Odd": evaluate_lossless_odd_certificate_general_p0(
            paths, scores, taus_h6, parent_policy_name="Exact_Stop", horizon=6, even_checkpoints=(2, 4, 6), odd_checkpoints=(3, 5),
            base_parent_arm=base_arms["K6"], arm_label="K6_Odd", **common_kw
        ),
        "K2_then_Exact8": base_arms["K2_then_Exact8"],
        "K2_then_Exact8_Odd": evaluate_lossless_odd_certificate_general_p0(
            paths, scores, taus_h8, parent_policy_name="K2_then_Exact_Stop", horizon=8, even_checkpoints=(2, 4, 6, 8), odd_checkpoints=(3, 5, 7),
            base_parent_arm=base_arms["K2_then_Exact8"], arm_label="K2_then_Exact8_Odd", **common_kw
        ),
        "F2R3_LTT_batch2": base_arms["F2R3_LTT"],
        "F2R3_LTT_per_trace": evaluate_f2r_p0(paths, gids, scores, taus_h8, m_repeat=3, horizon=8, batch_size=1, **common_kw),
    }

    npz = np.load(E3_NPZ_PATH)
    for k in ("S_Odd8_Q_lin", "S_Odd8_Joint_lin", "K2_Exact8_Odd_Joint_lin"):
        arms[f"{k}_OOF"] = {
            "policy": f"{k}_OOF",
            "acc": npz[f"{k}__acc"],
            "corr": npz[f"{k}__corr"],
            "tok": npz[f"{k}__tok"],
        }

    split_pairs = [_make_group_split_positions(gids, s) for s in range(20)]
    phase_grid: dict[str, Any] = {"m80": {}, "m320": {}}
    for mkey, m_hyp in (("m80", 80), ("m320", 320)):
        for alpha in ALPHAS:
            for gamma in GAMMAS:
                ckey = f"a{alpha:.2f}_g{gamma:.1f}"
                phase_grid[mkey][ckey] = _summarize_20splits_phase(
                    arms, full_k8_tok, split_pairs, alpha=alpha, gamma=gamma, n_hypotheses=m_hyp
                )

    ncal_sens = _ncal_sensitivity_bootstrap(arms, full_k8_tok, alpha=0.15, gamma=80.0, n_hypotheses=320, n_reps=500, seed=20261215)

    payload = {
        "schema_version": "wp19_e5_phase_diagram_v1",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "git_head": _git_head(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "provenance": build_provenance_manifest(
            code_paths=[
                __file__,
                REPO_ROOT / "src" / "ricl_experiment" / "pact" / "phase_diagram.py",
                REPO_ROOT / "src" / "ricl_experiment" / "pact" / "certification.py",
            ],
            input_paths={"e3_oof": E3_NPZ_PATH},
            config={"alphas": list(ALPHAS), "gammas": list(GAMMAS), "ncal_list": list(NCAL_LIST)},
            seeds={"split_seeds": list(range(20)), "ncal_bootstrap_seed": 20261215},
        ),
        "alphas": list(ALPHAS),
        "gammas": list(GAMMAS),
        "budget_fracs": [b if b is not None else "uncapped" for b in BUDGET_FRACS],
        "ncal_sensitivity_sizes": list(NCAL_LIST),
        "phase_grid": phase_grid,
        "ncal_sensitivity_m320_a15_g80": ncal_sens,
    }
    _write_json(OUT_DIR / "e5_phase_diagram.json", payload)
    _write_e5_md(payload)
    print(f"E5 Phase Diagram completed in {payload['elapsed_s']}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
