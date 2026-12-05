"""CLI entrypoint for isolated CARE + CARE-Scale empirical pipeline."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ricl_experiment.care_study.care_metrics import evaluate_calibration_mc, simulate_trace_at_cap
from ricl_experiment.care_study.care_scale import (
    calibrate_care_scale_on_dev60,
    compute_quintile_budget_flow,
    evaluate_care_scale_mc,
)
from ricl_experiment.care_study.client_pool import CARE_MODELS, LIVE_CARE_MODELS
from ricl_experiment.care_study.datasets import CareProblem, load_care_splits
from ricl_experiment.care_study.historical_bridge import run_historical_care_eval
from ricl_experiment.care_study.intervention_32k import generate_pillar2_report, run_pillar2_audit
from ricl_experiment.care_study.plotting import (
    plot_fig1_care_calibration,
    plot_fig2_pareto_frontier,
    plot_fig3_quintile_budget_flow,
)
from ricl_experiment.care_study.pool_builder import (
    _load_keyed_jsonl,
    collect_cisc_conf,
    collect_risc_verify,
    collect_traces,
)

DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "care_study"


def _models_from_arg(model_arg: str) -> list[str]:
    if model_arg == "all":
        return list(CARE_MODELS.keys())
    if model_arg == "live2":
        return list(LIVE_CARE_MODELS)
    if "," in model_arg:
        parts = [p.strip() for p in model_arg.split(",") if p.strip()]
        for p in parts:
            if p not in CARE_MODELS:
                raise ValueError(f"Unsupported model {p}")
        return parts
    if model_arg not in CARE_MODELS:
        raise ValueError(f"Unsupported model {model_arg}; choose from {list(CARE_MODELS)}, 'live2', or 'all'")
    return [model_arg]


def _group_traces(traces: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in traces:
        out[t["problem_id"]].append(t)
    for pid in out:
        out[pid].sort(key=lambda r: int(r["sample_idx"]))
    return dict(out)


def cmd_smoke(args: argparse.Namespace) -> None:
    splits = load_care_splits()
    smoke6 = splits["smoke6"]
    smoke_dir = Path(args.out_dir) / "smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    models = _models_from_arg(args.model)

    def _run_model(m: str) -> tuple[str, dict[str, Any]]:
        traces = collect_traces(m, smoke6, smoke_dir, k=args.k, max_workers=args.max_workers)
        cisc = collect_cisc_conf(m, smoke6, smoke_dir, k=args.k, max_workers=args.max_workers)
        risc = collect_risc_verify(m, m, smoke6, smoke_dir, k=args.k, k_v=4, label="self", max_workers=args.max_workers)
        n_ok = sum(1 for t in traces if t.get("ok"))
        n_trunc = sum(1 for t in traces if t.get("is_length_truncated"))
        n_err = sum(1 for t in traces if t.get("is_parse_or_exec_empty"))
        n_corr = sum(1 for t in traces if t.get("correct"))
        out_toks = [int(t["output_tokens"]) for t in traces]
        reas_toks = [int(t["reasoning_tokens"]) for t in traces]
        lats = [float(t["latency_s"]) for t in traces]
        cisc_ok = sum(1 for c in cisc if c.get("parsed_ok"))
        risc_tot = sum(int(r["yes_count"]) + int(r["no_count"]) + int(r["unparsed"]) for r in risc)
        risc_parsed = sum(int(r["yes_count"]) + int(r["no_count"]) for r in risc)
        return m, {
            "n_traces": len(traces),
            "api_ok_rate": round(n_ok / max(1, len(traces)), 4),
            "trace_acc": round(n_corr / max(1, len(traces)), 4),
            "m_trunc_count": n_trunc,
            "m_err_count": n_err,
            "mean_output_tokens": round(sum(out_toks) / max(1, len(out_toks)), 1),
            "max_output_tokens": max(out_toks, default=0),
            "mean_reasoning_tokens": round(sum(reas_toks) / max(1, len(reas_toks)), 1),
            "mean_latency_s": round(sum(lats) / max(1, len(lats)), 1),
            "max_latency_s": round(max(lats, default=0.0), 1),
            "cisc_total": len(cisc),
            "cisc_parse_rate": round(cisc_ok / max(1, len(cisc)), 4),
            "risc_clusters": len(risc),
            "risc_vote_parse_rate": round(risc_parsed / max(1, risc_tot), 4),
        }

    summary: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=len(models)) as ex:
        for m, m_sum in ex.map(_run_model, models):
            summary[m] = m_sum

    (smoke_dir / "smoke_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[care-smoke] summary:", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def cmd_collect(args: argparse.Namespace) -> None:
    splits = load_care_splits()
    probs: list[CareProblem] = splits[args.split]
    out_dir = Path(args.out_dir)
    models = _models_from_arg(args.model)
    with ThreadPoolExecutor(max_workers=len(models)) as ex:
        list(ex.map(lambda m: collect_traces(m, probs, out_dir, k=args.k, max_workers=args.max_workers), models))


def cmd_score_cisc(args: argparse.Namespace) -> None:
    splits = load_care_splits()
    probs = splits[args.split]
    out_dir = Path(args.out_dir)
    models = _models_from_arg(args.model)
    with ThreadPoolExecutor(max_workers=len(models)) as ex:
        list(ex.map(lambda m: collect_cisc_conf(m, probs, out_dir, k=args.k, max_workers=args.max_workers), models))


def cmd_score_risc(args: argparse.Namespace) -> None:
    splits = load_care_splits()
    probs = splits[args.split]
    out_dir = Path(args.out_dir)
    models = _models_from_arg(args.model)
    verifier = args.verifier
    label = args.label or ("self" if verifier == "self" else f"cross_{verifier.replace('.', '_')}")
    with ThreadPoolExecutor(max_workers=len(models)) as ex:
        list(
            ex.map(
                lambda m: collect_risc_verify(
                    m,
                    m if verifier == "self" else verifier,
                    probs,
                    out_dir,
                    k=args.k,
                    label=label,
                    max_workers=args.max_workers,
                ),
                models,
            )
        )


def cmd_eval_offline(args: argparse.Namespace) -> None:
    splits = load_care_splits()
    out_dir = Path(args.out_dir)
    dev_ids = {p.problem_id for p in splits["dev60"]}
    test_ids = {p.problem_id for p in splits[args.split]}
    report: dict[str, Any] = {}

    for m in _models_from_arg(args.model):
        mdir = out_dir / "pools" / m.replace(".", "_")
        t_path = mdir / "traces.jsonl"
        if not t_path.exists():
            continue
        traces = [json.loads(l) for l in t_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        c_raw = _load_keyed_jsonl(mdir / "cisc_conf.jsonl", lambda r: (r["problem_id"], int(r["sample_idx"])))
        cisc_map = {k: v.get("verbal_conf") for k, v in c_raw.items()}
        r_raw = _load_keyed_jsonl(mdir / "risc_self.jsonl", lambda r: (r["problem_id"], r["canonical_answer"]))
        risc_map = {k: float(v.get("p_yes", 0.5)) for k, v in r_raw.items()}

        grouped = _group_traces(traces)
        dev_pools = {pid: grouped[pid] for pid in dev_ids if pid in grouped}
        test_pools = {pid: grouped[pid] for pid in test_ids if pid in grouped}
        cal_res = calibrate_care_scale_on_dev60(dev_pools, k_max=args.k) if dev_pools else {"best": {"tau_stop": 0.5, "k_0": 2}}
        best = cal_res["best"]
        cal_eval = evaluate_calibration_mc(test_pools, method="SC", k_sub=args.k, n_perms=args.n_perms) if test_pools else {}
        cisc_eval = evaluate_calibration_mc(test_pools, method="CISC", k_sub=args.k, cisc_map=cisc_map, n_perms=args.n_perms) if test_pools else {}
        risc_eval = evaluate_calibration_mc(test_pools, method="Self-RISC", k_sub=args.k, risc_map=risc_map, n_perms=args.n_perms) if test_pools else {}
        scale_eval = (
            evaluate_care_scale_mc(test_pools, cisc_map=cisc_map, tau_stop=best["tau_stop"], k_0=best["k_0"], k_max=args.k, n_perms=args.n_perms)
            if test_pools
            else {}
        )
        report[m] = {
            "dev60_calibration": cal_res,
            "calibration": {"SC": cal_eval, "CISC": cisc_eval, "Self-RISC": risc_eval},
            "care_scale": scale_eval,
        }

    (out_dir / "offline_eval.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


def cmd_eval_historical(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    res = run_historical_care_eval(out_dir, n_perms=args.n_perms)
    print(f"[eval-historical] Wrote {out_dir / 'tables' / 'HISTORICAL_CARE_REPORT.md'} ({len(res)} cohorts)", flush=True)


def cmd_pillar2_run(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    for m in _models_from_arg(args.model):
        print(f"[pillar2-run] Running 32k 3-arm audit on {m}...", flush=True)
        recs = run_pillar2_audit(m, out_dir, max_n=30, max_workers=args.max_workers)
        print(f"[pillar2-run] {m} completed {len(recs)} problems.", flush=True)


def cmd_pillar2_report(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    summary = generate_pillar2_report(out_dir, models=_models_from_arg(args.model))
    print(f"[pillar2-report] Wrote {out_dir / 'pillar2' / 'PILLAR2_32K_REPORT.md'}", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def cmd_build_report(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    splits = load_care_splits()
    dev_ids = {p.problem_id for p in splits["dev60"]}
    aime_ids = {p.problem_id for p in splits["aime60"]}
    beyond_ids = {p.problem_id for p in splits["beyondaime100"]}
    hard_ids = {p.problem_id for p in splits["hard310"]}

    hist_res = run_historical_care_eval(out_dir, n_perms=args.n_perms)
    live_res: dict[str, Any] = {}
    partial_pools: dict[str, Any] = {}
    cal_chart_rows: list[dict[str, Any]] = []
    pareto_panels: dict[str, dict[str, Any]] = {}
    flow_tables: dict[str, dict[str, Any]] = {}
    flow_for_plot: dict[str, Any] = {}

    def _evaluate_scope(
        scope_label: str,
        eval_pools: dict[str, list[dict[str, Any]]],
        dev_pools: dict[str, list[dict[str, Any]]],
        cisc_map: dict[tuple[str, int], float | None],
        r_self_map: dict[tuple[str, str], float],
        r_cross_map: dict[tuple[str, str], float],
        *,
        include_cap_curve: bool,
    ) -> dict[str, Any]:
        k_max = min(args.k, min(len(v) for v in eval_pools.values()))
        cal_res = calibrate_care_scale_on_dev60(dev_pools, k_max=k_max) if dev_pools else {"best": {"tau_stop": 0.50, "k_0": 2}}
        best = cal_res["best"]
        methods_eval: dict[str, Any] = {}
        for k_sub in sorted({4, k_max}):
            if k_sub > k_max:
                continue
            methods_eval[f"K={k_sub}"] = {
                "SC": evaluate_calibration_mc(eval_pools, method="SC", k_sub=k_sub, n_perms=args.n_perms, lam=0.5),
                "CISC": evaluate_calibration_mc(eval_pools, method="CISC", k_sub=k_sub, cisc_map=cisc_map, n_perms=args.n_perms, lam=0.5) if cisc_map else {},
                "Self-RISC": evaluate_calibration_mc(eval_pools, method="Self-RISC", k_sub=k_sub, risc_map=r_self_map, n_perms=args.n_perms, lam=0.5) if r_self_map else {},
                "Cross-RISC": evaluate_calibration_mc(eval_pools, method="Cross-RISC", k_sub=k_sub, risc_map=r_cross_map, n_perms=args.n_perms, lam=0.5) if r_cross_map else {},
            }

        cap_curve: dict[str, Any] = {}
        if include_cap_curve:
            for cap_tok, cap_lbl in ((8192, "8k"), (16384, "16k"), (32768, "32k")):
                capped_pools = {
                    pid: [simulate_trace_at_cap(t, cap_tok) for t in pool]
                    for pid, pool in eval_pools.items()
                }
                all_capped = [t for pool in capped_pools.values() for t in pool]
                trunc_rate = sum(1 for t in all_capped if t.get("is_length_truncated")) / max(1, len(all_capped))
                ev_cap = evaluate_calibration_mc(capped_pools, method="SC", k_sub=k_max, n_perms=args.n_perms, lam=0.5)
                ev_cap["trunc_rate"] = round(trunc_rate, 4)
                cap_curve[cap_lbl] = ev_cap

        sc_eval = evaluate_care_scale_mc(
            eval_pools, cisc_map=cisc_map, tau_stop=best["tau_stop"], k_0=best["k_0"], k_max=k_max, n_perms=args.n_perms
        )
        flow_eval = compute_quintile_budget_flow(eval_pools, tau_stop=best["tau_stop"], k_0=best["k_0"], k_max=k_max)
        return {
            "scope": scope_label,
            "n_problems_eval": len(eval_pools),
            "k_max": k_max,
            "dev60_calibration": cal_res,
            "calibration": methods_eval,
            "cap_sensitivity": cap_curve,
            "care_scale": sc_eval,
            "quintile_flow": flow_eval,
        }

    for m in _models_from_arg("live2" if args.model == "all" else args.model):
        mdir = out_dir / "pools" / m.replace(".", "_")
        t_path = mdir / "traces.jsonl"
        if not t_path.exists():
            continue
        traces = [json.loads(l) for l in t_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        grouped = _group_traces(traces)
        c_raw = _load_keyed_jsonl(mdir / "cisc_conf.jsonl", lambda r: (r["problem_id"], int(r["sample_idx"])))
        cisc_map = {k: v.get("verbal_conf") for k, v in c_raw.items()}
        r_self_raw = _load_keyed_jsonl(mdir / "risc_self.jsonl", lambda r: (r["problem_id"], r["canonical_answer"]))
        r_self_map = {k: float(v.get("p_yes", 0.5)) for k, v in r_self_raw.items()}
        cross_files = sorted(mdir.glob("risc_cross_*.jsonl"))
        r_cross_map: dict[tuple[str, str], float] = {}
        if cross_files:
            rc_raw = _load_keyed_jsonl(cross_files[0], lambda r: (r["problem_id"], r["canonical_answer"]))
            r_cross_map = {k: float(v.get("p_yes", 0.5)) for k, v in rc_raw.items()}

        dev_pools = {pid: grouped[pid] for pid in dev_ids if pid in grouped and len(grouped[pid]) >= 4}
        beyond_ge8 = {pid: grouped[pid] for pid in beyond_ids if pid in grouped and len(grouped[pid]) >= 8}
        hard_ge8 = {pid: grouped[pid] for pid in hard_ids if pid in grouped and len(grouped[pid]) >= 8}
        beyond_pools = beyond_ge8 if len(beyond_ge8) >= 20 else {pid: grouped[pid] for pid in beyond_ids if pid in grouped and len(grouped[pid]) >= 4}
        hard_pools = hard_ge8 if len(hard_ge8) >= 20 else {pid: grouped[pid] for pid in hard_ids if pid in grouped and len(grouped[pid]) >= 4}

        if len(hard_pools) < 10:
            partial_pools[m] = {
                "n_traces": len(traces),
                "n_problems_total": len(grouped),
                "n_problems_ge4": len(hard_pools),
            }
            continue

        scopes: list[tuple[str, dict[str, list[dict[str, Any]]], bool]] = []
        if len(beyond_pools) >= 20:
            scopes.append((f"{m} [beyondaime100]", beyond_pools, True))
        scopes.append((f"{m} [hard]", hard_pools, False))

        for scope_label, eval_pools, do_cap in scopes:
            res = _evaluate_scope(
                scope_label,
                eval_pools,
                dev_pools,
                cisc_map,
                r_self_map,
                r_cross_map,
                include_cap_curve=do_cap,
            )
            live_res[scope_label] = res
            k_max = res["k_max"]
            top_k = f"K={k_max}"
            short_m = "DS-v4.1" if "deepseek" in m else m[:10]
            short_s = "beyond100" if "beyondaime100" in scope_label else f"hard{len(eval_pools)}"
            for mname, md in res["calibration"][top_k].items():
                if md:
                    cal_chart_rows.append({
                        "label": f"{short_m} {short_s} {mname}",
                        "naive_aurc": md["naive_aurc"],
                        "care_aurc": md["care_aurc"],
                        "rel_pct": md["rel_aurc_reduction_pct"],
                    })
            pareto_panels[f"{scope_label} (n={len(eval_pools)}, K={k_max})"] = res["care_scale"]
            if res["quintile_flow"].get("quintiles"):
                flow_tables[scope_label] = res["quintile_flow"]
                if not flow_for_plot:
                    flow_for_plot = res["quintile_flow"]

    for cname, label in (
        ("qwen3_14b_hard310_sc", "Qwen3-14B hard310 SC"),
        ("ds_v41_beyondaime100_tir", "DS-v4.1(hist) TIR"),
        ("qwen3_14b_frozen200_sc", "Qwen3-14B frozen200"),
        ("ds_v41_frozen200_sc", "DS-v4.1(hist) frozen200"),
    ):
        ch = hist_res.get(cname)
        if not ch:
            continue
        e05 = ch["calibration_by_lambda"]["0.5"]
        cal_chart_rows.append({
            "label": label,
            "naive_aurc": e05["naive_aurc"],
            "care_aurc": e05["care_aurc"],
            "rel_pct": e05["rel_aurc_reduction_pct"],
        })

    # Add Qwen3-14B hard310 historical cohort into Fig 2 & Fig 3 for 3-family coverage
    q3_hist = hist_res.get("qwen3_14b_hard310_sc")
    if q3_hist:
        if q3_hist.get("care_scale"):
            pareto_panels[f"Qwen3-14B hard310 (n={q3_hist['n_problems']})"] = q3_hist["care_scale"]
        if q3_hist.get("quintile_flow"):
            flow_tables["Qwen3-14B hard310 (n=310, K=8)"] = q3_hist["quintile_flow"]
            flow_for_plot = q3_hist["quintile_flow"]

    plot_fig1_care_calibration(cal_chart_rows, fig_dir)
    plot_fig2_pareto_frontier(pareto_panels, fig_dir)
    if flow_for_plot:
        plot_fig3_quintile_budget_flow(flow_for_plot, fig_dir)

    p2_path = out_dir / "pillar2" / "pillar2_summary.json"
    p2_sum = json.loads(p2_path.read_text(encoding="utf-8")) if p2_path.exists() else {}

    md_lines = [
        "# CARE & CARE-Scale Comprehensive Empirical Results",
        "",
        "## Pillar 1: Plug-and-Play Censored Calibration (`+CARE`, lambda=0.5)",
        "| Cohort / Model | Method | K | N | Acc | Uncal AURC | +CARE AURC | Rel Δ% | AUROC (Base -> +CARE) | Risk@80% (Base -> +CARE) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for scope_lbl, md in live_res.items():
        for _, k_dict in md["calibration"].items():
            for meth, d in k_dict.items():
                if not d:
                    continue
                md_lines.append(
                    f"| `{scope_lbl}` | `{meth}` | {d['k_sub']} | {d['n_problems']} | {100*d['accuracy']:.1f}% | "
                    f"{d['naive_aurc']:.5f} | **{d['care_aurc']:.5f}** | **{d['rel_aurc_reduction_pct']:+.2f}%** | "
                    f"{d['naive_auroc']} -> {d['care_auroc']} | {d['naive_risk_at_80']} -> {d['care_risk_at_80']} |"
                )
    for cname, cd in hist_res.items():
        d = cd["calibration_by_lambda"]["0.5"]
        md_lines.append(
            f"| `{cname}` ({cd['model_family']}) | `SC` | {d['k_sub']} | {d['n_problems']} | {100*d['accuracy']:.1f}% | "
            f"{d['naive_aurc']:.5f} | **{d['care_aurc']:.5f}** | **{d['rel_aurc_reduction_pct']:+.2f}%** | "
            f"{d['naive_auroc']} -> {d['care_auroc']} | {d['naive_risk_at_80']} -> {d['care_risk_at_80']} |"
        )

    for scope_lbl, md in live_res.items():
        cc = md.get("cap_sensitivity") or {}
        if not cc:
            continue
        md_lines.extend([
            "",
            f"### Live Prefix-Cap Censoring Curve (`{scope_lbl}`, K={md['k_max']}, lambda=0.5)",
            "| Cap | Trunc Rate | Acc | Uncal AURC | +CARE AURC | Rel Δ% | AUROC (Base -> +CARE) |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for cap_lbl in ("8k", "16k", "32k"):
            cd = cc.get(cap_lbl)
            if not cd:
                continue
            md_lines.append(
                f"| `{cap_lbl}` | {100*cd['trunc_rate']:.1f}% | {100*cd['accuracy']:.1f}% | "
                f"{cd['naive_aurc']:.5f} | **{cd['care_aurc']:.5f}** | **{cd['rel_aurc_reduction_pct']:+.2f}%** | "
                f"{cd['naive_auroc']} -> {cd['care_auroc']} |"
            )

    p2_md = out_dir / "pillar2" / "PILLAR2_32K_REPORT.md"
    if p2_md.exists():
        md_lines.extend(["", "## Pillar 2: Native 32k Equal-Budget Intervention Falsification", ""])
        for ln in p2_md.read_text(encoding="utf-8").splitlines():
            if ln.startswith("# "):
                continue
            md_lines.append(ln)
        for pm, pmd in (p2_sum.get("per_model") or {}).items():
            ov = pmd.get("overall") or {}
            gl = ov.get("good_route_lost_count") or {}
            md_lines.append(
                f"- `{pm}` overall (`n={ov.get('n', 0)}`): `NCG/1k` A={ov.get('ncg_1k_a')} / B={ov.get('ncg_1k_b')} / C={ov.get('ncg_1k_c')}; "
                f"`good_route_lost` (out of {gl.get('n_had_good', 0)} with initial correct route): A={gl.get('A')} / B={gl.get('B')} / C={gl.get('C')}."
            )

    md_lines.extend(["", "## Pillar 3: CARE-Scale Dynamic Compute Allocation", ""])
    for panel_lbl, sc_map in pareto_panels.items():
        md_lines.extend([f"### {panel_lbl}", "| Policy | Accuracy | Mean Tokens |", "| :--- | :---: | :---: |"])
        for pname, pd in sc_map.items():
            md_lines.append(f"| `{pname}` | {100*pd['accuracy']:.1f}% | {pd['mean_tokens']:,.0f} |")
        md_lines.append("")

    for flow_lbl, fobj in flow_tables.items():
        if not fobj.get("quintiles"):
            continue
        md_lines.extend([
            f"### Q1-Q5 Budget Flow (% of Total Tokens) — `{flow_lbl}`",
            "| Quintile | n | Mean Risk | Entropy-Dynamic % (Acc) | Naive-EarlyStop % (Acc) | CARE-Fixed % (Acc) | CARE-Escalation % (Acc) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for q in fobj["quintiles"]:
            ps = q["policies"]
            md_lines.append(
                f"| {q['quintile']} | {q['n']} | {q['mean_init_risk']:.3f} | "
                f"{ps['Entropy-Dynamic']['budget_share_pct']:.1f}% ({100*ps['Entropy-Dynamic']['acc']:.0f}%) | "
                f"{ps['Naive-EarlyStop']['budget_share_pct']:.1f}% ({100*ps['Naive-EarlyStop']['acc']:.0f}%) | "
                f"{ps['CARE-Scale-Fixed']['budget_share_pct']:.1f}% ({100*ps['CARE-Scale-Fixed']['acc']:.0f}%) | "
                f"{ps['CARE-Scale-Escalation']['budget_share_pct']:.1f}% ({100*ps['CARE-Scale-Escalation']['acc']:.0f}%) |"
            )
        md_lines.append("")

    if partial_pools:
        md_lines.extend(["## Partial Live Pools (Preserved Checkpoints, <10 Complete Problems)", ""])
        for pm, pd in partial_pools.items():
            md_lines.append(f"- `{pm}`: {pd['n_traces']} traces across {pd['n_problems_total']} problems ({pd['n_problems_ge4']} with >=4 traces).")

    paper_obj = {"live": live_res, "partial_pools": partial_pools, "historical": hist_res, "pillar2": p2_sum}
    (out_dir / "CARE_PAPER_RESULTS.md").write_text("\n".join(md_lines), encoding="utf-8")
    (out_dir / "paper_tables.json").write_text(json.dumps(paper_obj, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[build-report] Wrote {out_dir / 'CARE_PAPER_RESULTS.md'} and figures in {fig_dir}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CARE + CARE-Scale isolated pipeline runner")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--model", default="all")
    parser.add_argument("--split", default="all370")
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--n-perms", type=int, default=100)
    parser.add_argument("--verifier", default="self")
    parser.add_argument("--label", default="")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in (
        "smoke",
        "collect",
        "score-cisc",
        "score-risc",
        "eval-offline",
        "eval-historical",
        "pillar2-run",
        "pillar2-report",
        "build-report",
    ):
        sub.add_parser(name)
    args = parser.parse_args(argv)
    dispatch = {
        "smoke": cmd_smoke,
        "collect": cmd_collect,
        "score-cisc": cmd_score_cisc,
        "score-risc": cmd_score_risc,
        "eval-offline": cmd_eval_offline,
        "eval-historical": cmd_eval_historical,
        "pillar2-run": cmd_pillar2_run,
        "pillar2-report": cmd_pillar2_report,
        "build-report": cmd_build_report,
    }
    dispatch[args.cmd](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
