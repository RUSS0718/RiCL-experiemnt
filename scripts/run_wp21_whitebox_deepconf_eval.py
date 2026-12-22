"""WP21 White-Box Open-Weight AIME 2024+2025 DeepConf-Online + b* Evaluation.

Evaluates real token-level top-20 logprob traces (e.g. ``Qwen/Qwen3-8B-FP8``,
60 problems x 32 traces = 1,920 traces, or future H=16/H=32 single/multi-year runs) across:
  1. Official ``formal_theory_wp21.evaluate_deepconf_offline_and_bstar`` grid;
  2. Full orthogonal composition of token-level DeepConf-Online pruning with
     Serial / L0-Static / L1b-History / b* / Naive-Fixed-B=8 across
     S_sparse(0.45), S_sparse(0.35), Exact_Stop(0.35), and VoteLock(exact);
  3. Strictly causal online white-box logprob confidence weights (``causal_geo_prob`` and
     cross-split / 2-fold problem-level OOF ``causal_oof_sigmoid``) vs binary weights,
     plus an explicitly tagged ``offline_fixed_weight_replay`` control
     (``offline_fixed_w16_minmax``).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from sharppar.parallel.adaptive_parallel_laws import compute_protocol_safe_static_schedule
from sharppar.parallel.baselines_p1 import _prefix_canons, grade_canonical_submission
from sharppar.parallel.external_parallel import (
    compute_votelock_max_safe_batch,
    compute_votelock_protocol_safe_static_schedule,
    evaluate_votelock_decision,
)
from sharppar.parallel.formal_theory_wp21 import (
    evaluate_deepconf_offline_and_bstar,
    simulate_speculative_fixed_batch,
)
from sharppar.parallel.policy_engine import (
    DecisionConfig,
    PolicySpec,
    PrefixState,
    build_prefix_state,
)
from sharppar.parallel.sharp_parallel import (
    compute_max_safe_batch_from_state,
    evaluate_certified_depth_decision,
)
from sharppar.parallel.wp21_p0_theory_hardening import (
    compute_level1b_history_reachable_batch,
    compute_votelock_history_reachable_l1b_batch,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_DIR = REPO_ROOT / "results" / "pact_wp21" / "whitebox_aime" / "qwen3_8b_fp8"
SPARSE_C: tuple[int, ...] = (2, 4, 6, 12, 18, 24, 32)
DENSE_D: tuple[int, ...] = tuple(range(2, 33))
L4_KV_CONCURRENCY_REF = 5.71

STRICTLY_CAUSAL_WEIGHT_MODES: tuple[str, ...] = (
    "binary",
    "causal_geo_prob",
    "causal_oof_sigmoid",
)
OFFLINE_REPLAY_WEIGHT_MODES: tuple[str, ...] = ("offline_fixed_w16_minmax",)


def _rf(val: float | None, ndigits: int = 4) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, ndigits)


def _require_finite(val: Any, name: str) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite value for {name}: {val!r}")
    return f


def _stable_sigmoid_open_unit(z: float) -> float:
    """Numerically stable sigmoid mapped strictly into (0, 1)."""
    zf = _require_finite(z, "sigmoid_logit")
    if zf >= 0.0:
        ez = math.exp(-zf)
        s = 1.0 / (1.0 + ez)
    else:
        ez = math.exp(zf)
        s = ez / (1.0 + ez)
    return float(min(1.0 - 1e-12, max(1e-12, s)))


def get_weight_evaluation_regime(weight_mode: str) -> str:
    """Classify a weight mode into strictly causal online vs offline fixed-weight replay."""
    if weight_mode in STRICTLY_CAUSAL_WEIGHT_MODES:
        return "strictly_causal_online"
    if weight_mode in OFFLINE_REPLAY_WEIGHT_MODES:
        return "offline_fixed_weight_replay"
    raise ValueError(
        f"Unsupported weight_mode={weight_mode!r}; expected one of "
        f"{STRICTLY_CAUSAL_WEIGHT_MODES + OFFLINE_REPLAY_WEIGHT_MODES}"
    )


def build_horizon_schedules(horizon: int) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Build (sparse_checkpoints, dense_depths, warmup_sizes) compatible with H=16, H=32, or custom H."""
    h = int(horizon)
    if h < 2:
        raise ValueError(f"Horizon must be >= 2, got {horizon}")
    if h == 32:
        return SPARSE_C, DENSE_D, (8, 16)
    if h == 16:
        return (2, 4, 6, 8, 12, 16), tuple(range(2, 17)), (4, 8)
    sparse_pts = tuple(sorted({d for d in (2, 4, 6, 8, 12, 16, 18, 24, 32) if d < h} | {h}))
    dense_pts = tuple(range(2, h + 1))
    warms = tuple(w for w in (4, 8, 16) if w < h)
    if not warms:
        warms = (max(1, h // 2),)
    return sparse_pts, dense_pts, warms


def _write_tsv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "" if row.get(k) is None else row.get(k) for k in fieldnames})


def _aggregate_chunk_wall_s(recs: Sequence[Mapping[str, Any]]) -> float:
    """Sum distinct consecutive chunk wall times recorded in ``prob_wall_s``.

    Single-call runs repeat the same ``prob_wall_s`` across all slots (returns that
    value once); multi-wave / chunked runs (e.g., Wave H=16 + Wave H=32) record
    each ``llm.generate`` chunk's wall time across its contiguous slots, so summing
    consecutive distinct runs recovers the exact total wall time for ``recs``.
    """
    total = 0.0
    prev: float | None = None
    for r in recs:
        val = float(r.get("prob_wall_s", 0.0))
        if prev is None or val != prev:
            total += val
            prev = val
    return total


def load_whitebox_problems(
    traces_path: Path,
    *,
    horizon: int | None = None,
) -> list[dict[str, Any]]:
    """Load white-box JSONL traces grouped by problem_index and ordered by slot_idx.

    When ``horizon`` is ``None``, automatically detects the trace count per problem (e.g. 16 or 32).
    """
    by_pid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with traces_path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            by_pid[str(rec["problem_id"])].append(rec)

    if not by_pid:
        raise ValueError(f"No traces found in {traces_path}")

    counts = {len(recs) for recs in by_pid.values()}
    if horizon is None:
        detected_h = min(counts)
        if detected_h < 2:
            raise ValueError(f"Detected trace count per problem={detected_h} < 2 in {traces_path}")
        target_h = int(detected_h)
    else:
        target_h = int(horizon)
        if target_h < 2:
            raise ValueError(f"horizon must be >= 2, got {horizon}")

    problems: list[dict[str, Any]] = []
    for pid, recs in by_pid.items():
        recs_sorted = sorted(recs, key=lambda r: int(r["slot_idx"]))
        if len(recs_sorted) < target_h:
            raise ValueError(
                f"Expected at least {target_h} traces for {pid}, found {len(recs_sorted)}"
            )
        recs_use = recs_sorted[:target_h]
        traces: list[dict[str, Any]] = []
        for r in recs_use:
            is_trunc = str(r.get("finish_reason", "")) == "length"
            out_tok = int(r.get("output_tokens", 0))
            prompt_tok = int(r.get("prompt_tokens", 0))
            traces.append(
                {
                    "problem_id": pid,
                    "orig_id": str(r.get("orig_id", "")),
                    "source": str(r.get("source", "")),
                    "model": str(r.get("model", "")),
                    "problem_index": int(r["problem_index"]),
                    "slot_idx": int(r["slot_idx"]),
                    "side": "A",
                    "gold_answer": str(r.get("gold_answer", "")),
                    "extracted_answer": r.get("extracted_answer"),
                    "correct": bool(r.get("correct", False)),
                    "finish_reason": str(r.get("finish_reason", "")),
                    "is_length_truncated": is_trunc,
                    "is_failed_slot": False,
                    "skip_prm": False,
                    "prompt_tokens": prompt_tok,
                    "output_tokens": out_tok,
                    "total_tokens": prompt_tok + out_tok,
                    "prob_wall_s": float(r.get("prob_wall_s", 0.0)),
                    "trace_avg_conf": float(r.get("trace_avg_conf", 0.0)),
                    "tail_conf_2048": float(r.get("tail_conf_2048", 0.0)),
                    "lowest_group_conf_w2048": float(r.get("lowest_group_conf_w2048", 0.0)),
                    "lowest_group_conf_w512": float(r.get("lowest_group_conf_w512", 0.0)),
                    "lowest_group_conf_w128": float(r.get("lowest_group_conf_w128", 0.0)),
                    "bottom10_group_conf_w2048": float(r.get("bottom10_group_conf_w2048", 0.0)),
                    "top1_logprob_mean": float(r.get("top1_logprob_mean", 0.0)),
                    "curve_stride_tokens": int(r.get("curve_stride_tokens", 64)),
                    "conf_min_curve_w2048_s64": [float(x) for x in r.get("conf_min_curve_w2048_s64", [])],
                    "conf_min_curve_w512_s64": [float(x) for x in r.get("conf_min_curve_w512_s64", [])],
                }
            )
        problems.append(
            {
                "problem_id": pid,
                "problem_index": int(recs_use[0]["problem_index"]),
                "source": str(recs_use[0]["source"]),
                "model": str(recs_use[0].get("model", "")),
                "gold_answer": str(recs_use[0]["gold_answer"]),
                "prob_wall_s": _aggregate_chunk_wall_s(recs_use),
                "horizon": target_h,
                "traces": traces,
            }
        )
    problems.sort(key=lambda p: (int(p["problem_index"]), str(p["problem_id"])))
    return problems


def build_evaluation_splits(
    problems: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, list[Mapping[str, Any]]], str]:
    """Build split mapping gracefully supporting both combined (AIME24+25) and single-year runs."""
    sources = sorted({str(p.get("source", "") or "unknown") for p in problems})
    splits: dict[str, list[Mapping[str, Any]]] = {}

    def _source_tag(src: str) -> str:
        if src == "aime2024":
            return "AIME24"
        if src == "aime2025":
            return "AIME25"
        return src.upper()

    if len(sources) == 1:
        only_src = sources[0]
        key = f"{_source_tag(only_src)}_{len(problems)}"
        splits[key] = list(problems)
        return splits, key

    for src in sources:
        sub = [p for p in problems if str(p.get("source", "") or "unknown") == src]
        splits[f"{_source_tag(src)}_{len(sub)}"] = sub

    if sources == ["aime2024", "aime2025"]:
        combined_key = f"AIME24_25_{len(problems)}"
    else:
        combined_key = f"COMBINED_{len(problems)}"
    splits[combined_key] = list(problems)
    return splits, combined_key


def compute_causal_oof_conf_stats(
    problems: Sequence[Mapping[str, Any]],
    *,
    conf_key: str = "lowest_group_conf_w2048",
) -> dict[str, dict[str, Any]]:
    """Compute strictly out-of-fold / cross-split unlabeled (mu_ref, sigma_ref) per problem_id.

    Rules:
      - Multi-source (e.g. ``aime2024`` + ``aime2025``): leave-one-source-out cross-split stats.
        AIME24 problems use ONLY AIME25 traces; AIME25 problems use ONLY AIME24 traces.
      - Single-source (e.g. ``aime2024`` only): unlabeled 2-fold problem-level OOF split by
        sorted problem position parity (fold 0 uses fold 1, fold 1 uses fold 0).
      - Never uses any trace from the target problem itself (zero self/future leakage).
    """
    n = len(problems)
    if n < 2:
        raise ValueError(f"Need at least 2 problems for strict OOF reference statistics, got {n}")

    ordered = sorted(problems, key=lambda p: (int(p.get("problem_index", 0)), str(p["problem_id"])))
    sources = sorted({str(p.get("source", "") or "unknown") for p in ordered})
    stats_by_pid: dict[str, dict[str, Any]] = {}

    if len(sources) >= 2:
        for src in sources:
            ref_probs = [p for p in ordered if str(p.get("source", "") or "unknown") != src]
            ref_vals = [
                _require_finite(t[conf_key], f"{p['problem_id']}[{t.get('slot_idx')}].{conf_key}")
                for p in ref_probs
                for t in p["traces"]
            ]
            if not ref_vals:
                raise ValueError(f"Empty cross-split reference pool for source={src!r}")
            arr = np.asarray(ref_vals, dtype=np.float64)
            mu_ref = float(np.mean(arr))
            sigma_ref = max(1e-6, float(np.std(arr, ddof=0)))
            ref_label = "+".join(sorted(s for s in sources if s != src))
            for p in ordered:
                if str(p.get("source", "") or "unknown") == src:
                    stats_by_pid[str(p["problem_id"])] = {
                        "mu_ref": mu_ref,
                        "sigma_ref": sigma_ref,
                        "oof_scheme": "cross_split_leave_one_source_out",
                        "target_group": src,
                        "ref_group": ref_label,
                        "n_ref_problems": len(ref_probs),
                        "n_ref_traces": len(ref_vals),
                    }
    else:
        folds: dict[int, list[Mapping[str, Any]]] = {0: [], 1: []}
        for pos, p in enumerate(ordered):
            folds[pos % 2].append(p)
        for fold_id in (0, 1):
            other_id = 1 - fold_id
            ref_probs = folds[other_id]
            ref_vals = [
                _require_finite(t[conf_key], f"{p['problem_id']}[{t.get('slot_idx')}].{conf_key}")
                for p in ref_probs
                for t in p["traces"]
            ]
            if not ref_vals:
                raise ValueError(f"Empty 2-fold OOF reference pool for fold={fold_id}")
            arr = np.asarray(ref_vals, dtype=np.float64)
            mu_ref = float(np.mean(arr))
            sigma_ref = max(1e-6, float(np.std(arr, ddof=0)))
            for p in folds[fold_id]:
                stats_by_pid[str(p["problem_id"])] = {
                    "mu_ref": mu_ref,
                    "sigma_ref": sigma_ref,
                    "oof_scheme": "unlabeled_2fold_problem_oof",
                    "target_group": f"{sources[0]}_fold{fold_id}",
                    "ref_group": f"{sources[0]}_fold{other_id}",
                    "n_ref_problems": len(ref_probs),
                    "n_ref_traces": len(ref_vals),
                }

    return stats_by_pid


def _compute_dataset_diagnostics(
    problems: Sequence[Mapping[str, Any]],
    *,
    horizon: int,
) -> dict[str, Any]:
    n = len(problems)
    pass1 = 0
    all_tr = [t for p in problems for t in p["traces"]]
    trunc_rate = sum(1 for t in all_tr if t["is_length_truncated"]) / max(1, len(all_tr))
    valid_rate = sum(
        1 for t in all_tr if (not t["is_length_truncated"]) and (t["extracted_answer"] is not None)
    ) / max(1, len(all_tr))
    tot_out = sum(int(t["output_tokens"]) for t in all_tr)
    tot_wall = sum(float(p["prob_wall_s"]) for p in problems)
    agg_tok_s = tot_out / max(1e-9, tot_wall)
    stream_tok_s = agg_tok_s / L4_KV_CONCURRENCY_REF

    trace_corr_n = 0
    maj_corr = 0
    maj_acc = 0
    for p in problems:
        pid = str(p["problem_id"])
        ref = str(p.get("gold_answer", "") or "") or None
        traces_p = p["traces"]
        canons = _prefix_canons(traces_p, cluster_mode="v2_online", angle_mode="strict")
        counts: dict[str, int] = defaultdict(int)
        grade_cache: dict[str, bool] = {}

        def _is_canon_correct(
            ans: str | None,
            *,
            _pid: str = pid,
            _ref: str | None = ref,
            _traces: Sequence[Mapping[str, Any]] = traces_p,
            _canons: Sequence[str | None] = canons,
            _cache: dict[str, bool] = grade_cache,
        ) -> bool:
            if ans is None:
                return False
            if ans not in _cache:
                _cache[ans] = bool(
                    grade_canonical_submission(
                        _pid,
                        ans,
                        _ref,
                        _traces,
                        _canons,
                        cluster_mode="v2_online",
                        angle_mode="strict",
                        needs_audit_policy="keep_orig",
                    )
                )
            return _cache[ans]

        for idx_t, (tr, c) in enumerate(zip(traces_p, canons, strict=True)):
            if c is not None and not tr["is_length_truncated"]:
                counts[c] += 1
                is_ok = _is_canon_correct(c)
                if is_ok:
                    trace_corr_n += 1
                if idx_t == 0 and is_ok:
                    pass1 += 1
        if counts:
            maj_acc += 1
            win = max(counts, key=lambda a: counts[a])
            if _is_canon_correct(win):
                maj_corr += 1
    avg_trace_acc = trace_corr_n / max(1, len(all_tr))

    return {
        "horizon": int(horizon),
        "n_problems": n,
        "n_traces": len(all_tr),
        "pass1_slot0_pct": _rf(100.0 * pass1 / max(1, n), 3),
        "mean_trace_acc_pct": _rf(100.0 * avg_trace_acc, 3),
        f"maj{horizon}_coverage_pct": _rf(100.0 * maj_acc / max(1, n), 3),
        f"maj{horizon}_accuracy_pct": _rf(100.0 * maj_corr / max(1, n), 3),
        f"maj{horizon}_selective_risk_pct": _rf(100.0 * (maj_acc - maj_corr) / maj_acc, 3) if maj_acc > 0 else None,
        "length_truncation_pct": _rf(100.0 * trunc_rate, 3),
        "valid_untruncated_pct": _rf(100.0 * valid_rate, 3),
        "total_output_tokens": tot_out,
        "mean_output_tokens_per_trace": _rf(tot_out / max(1, len(all_tr)), 1),
        "total_l4_wall_s": _rf(tot_wall, 2),
        "mean_l4_prob_wall_s": _rf(tot_wall / max(1, n), 2),
        "l4_aggregate_tok_per_s": _rf(agg_tok_s, 2),
        "l4_est_single_stream_tok_per_s": _rf(stream_tok_s, 2),
    }


def _build_deepconf_online_stream(
    traces: Sequence[Mapping[str, Any]],
    *,
    conf_key: str,
    curve_key: str,
    warmup_n: int,
    eta_keep: float,
    stream_tok_s: float,
    weight_mode: str = "binary",
    oof_mu: float | None = None,
    oof_sigma: float | None = None,
    oof_conf_key: str = "lowest_group_conf_w2048",
    allow_offline_replay: bool = False,
) -> tuple[list[dict[str, Any]], list[float], list[int], list[float], int, int]:
    """Apply real token-level DeepConf-Online pruning (eta_keep<1.0) and compute trace weights.

    Strictly causal online weight modes (zero cross-trace lookahead, exact prefix invariance):
      - ``binary``: 1.0 for valid kept traces, 0.0 otherwise.
      - ``causal_geo_prob``: ``min(1.0, max(1e-6, exp(top1_logprob_mean_i)))`` per trace.
      - ``causal_oof_sigmoid``: ``sigmoid((lowest_group_conf_w2048_i - oof_mu) / oof_sigma)``
        using strictly out-of-fold / cross-split ``(oof_mu, oof_sigma)``.

    Explicitly tagged offline fixed-weight replay control (requires ``allow_offline_replay=True``):
      - ``offline_fixed_w16_minmax``: fixed min/max normalization over ``cs[:n_warm]`` into ``[0.1, 1.0]``.
    """
    regime = get_weight_evaluation_regime(weight_mode)
    if regime == "offline_fixed_weight_replay" and not allow_offline_replay:
        raise ValueError(
            f"weight_mode={weight_mode!r} is an offline fixed-weight replay control and "
            "requires allow_offline_replay=True; use causal_geo_prob or causal_oof_sigmoid online."
        )
    if weight_mode == "causal_oof_sigmoid":
        if oof_mu is None or oof_sigma is None:
            raise ValueError("causal_oof_sigmoid requires finite out-of-fold oof_mu and oof_sigma")
        mu_f = _require_finite(oof_mu, "oof_mu")
        sig_f = _require_finite(oof_sigma, "oof_sigma")
        if sig_f <= 0.0:
            raise ValueError(f"oof_sigma must be > 0, got {oof_sigma!r}")
    else:
        mu_f = 0.0
        sig_f = 1.0

    h = len(traces)
    n_warm = min(h, int(warmup_n))
    canons = _prefix_canons(list(traces), cluster_mode="v2_online", angle_mode="strict")

    # DeepConf-Online pruning threshold s_onl is used ONLY for idx >= n_warm (strictly causal).
    s_onl: float | None = None
    if eta_keep < 1.0 and h > n_warm:
        warm_cs = [_require_finite(traces[j][conf_key], f"trace[{j}].{conf_key}") for j in range(n_warm)]
        s_onl = float(np.quantile(np.asarray(warm_cs, dtype=np.float64), 1.0 - float(eta_keep)))

    # Offline fixed-weight replay range (only computed when explicitly requested).
    warm_lo = 0.0
    warm_span = 1.0
    if weight_mode == "offline_fixed_w16_minmax":
        warm_cs_off = [_require_finite(traces[j][conf_key], f"trace[{j}].{conf_key}") for j in range(n_warm)]
        warm_lo = float(np.min(warm_cs_off)) if warm_cs_off else 0.0
        warm_hi = float(np.max(warm_cs_off)) if warm_cs_off else 1.0
        warm_span = max(1e-6, warm_hi - warm_lo)

    mod_traces: list[dict[str, Any]] = []
    mod_weights: list[float] = []
    eff_tokens: list[int] = []
    eff_lat_s: list[float] = []
    n_pruned = 0
    n_eval = 0

    for idx, tr in enumerate(traces):
        tr_copy = dict(tr)
        raw_out = int(tr["output_tokens"])
        stride = int(tr.get("curve_stride_tokens", 64))
        kept = True
        used_tok = raw_out

        if s_onl is not None and idx >= n_warm:
            n_eval += 1
            curve = tr[curve_key]
            for c_idx in range(1, len(curve)):
                if float(curve[c_idx]) < s_onl:
                    kept = False
                    used_tok = min(raw_out, (c_idx + 1) * stride)
                    break
            if not kept:
                n_pruned += 1
                tr_copy["is_length_truncated"] = True
                tr_copy["extracted_answer"] = None

        valid = kept and (canons[idx] is not None) and (not bool(tr["is_length_truncated"]))
        if not valid:
            w_val = 0.0
        elif weight_mode == "binary":
            w_val = 1.0
        elif weight_mode == "causal_geo_prob":
            lp = _require_finite(tr["top1_logprob_mean"], f"trace[{idx}].top1_logprob_mean")
            raw_p = 1.0 if lp >= 0.0 else math.exp(lp)
            w_val = float(min(1.0, max(1e-6, raw_p)))
        elif weight_mode == "causal_oof_sigmoid":
            c_oof = _require_finite(tr[oof_conf_key], f"trace[{idx}].{oof_conf_key}")
            w_val = _stable_sigmoid_open_unit((c_oof - mu_f) / sig_f)
        elif weight_mode == "offline_fixed_w16_minmax":
            c_cur = _require_finite(tr[conf_key], f"trace[{idx}].{conf_key}")
            z = (c_cur - warm_lo) / warm_span
            w_val = float(min(1.0, max(0.1, 0.1 + 0.9 * max(0.0, min(1.0, z)))))
        else:
            raise ValueError(f"Unknown weight_mode {weight_mode!r}")

        tr_copy["effective_output_tokens"] = int(used_tok)
        tr_copy["effective_lat_s"] = float(used_tok) / max(1e-6, stream_tok_s)
        mod_traces.append(tr_copy)
        mod_weights.append(w_val)
        eff_tokens.append(int(used_tok))
        eff_lat_s.append(float(used_tok) / max(1e-6, stream_tok_s))

    return mod_traces, mod_weights, eff_tokens, eff_lat_s, n_pruned, n_eval


def _eval_decision_general(
    st: PrefixState,
    *,
    policy_kind: str,
    policy: PolicySpec | None,
    cfg: DecisionConfig | None,
    d_cps: tuple[int, ...],
) -> dict[str, Any]:
    if policy_kind == "VoteLock":
        return evaluate_votelock_decision(st, checkable_depths=d_cps, exact_tie_aware=True)
    if policy is None or cfg is None:
        raise ValueError("policy and cfg are required for PACT policies")
    return evaluate_certified_depth_decision(st, policy, cfg, checkable_depths=d_cps, exact_tie_aware=False)


def _simulate_orthogonal_policy(
    problems: Sequence[Mapping[str, Any]],
    *,
    horizon: int,
    split_name: str,
    stream_label: str,
    conf_key: str,
    curve_key: str,
    warmup_n: int,
    eta_keep: float,
    policy_label: str,
    policy_kind: str,
    policy: PolicySpec | None,
    cfg: DecisionConfig | None,
    d_cps: tuple[int, ...],
    b_cap: int,
    stream_tok_s: float,
    weight_mode: str = "binary",
    oof_stats_by_pid: Mapping[str, Mapping[str, Any]] | None = None,
    allow_offline_replay: bool = False,
) -> dict[str, Any]:
    """Compare Serial, L0-Static, L1b-History, b*, and Naive-Fixed-B=8 on exact token-level stream."""
    h = int(horizon)
    n = len(problems)
    eval_regime = get_weight_evaluation_regime(weight_mode)
    if eval_regime == "offline_fixed_weight_replay" and not allow_offline_replay:
        raise ValueError(f"Offline weight_mode={weight_mode!r} requires allow_offline_replay=True")

    if policy_kind == "VoteLock":
        l0_sched = compute_votelock_protocol_safe_static_schedule(
            h, checkable_depths=d_cps, max_batch_size=b_cap, exact_tie_aware=True
        )["schedule"]
    else:
        if policy is None or cfg is None:
            raise ValueError("policy and cfg are required for PACT policies")
        l0_sched = compute_protocol_safe_static_schedule(
            h, policy, cfg, checkable_depths=d_cps, max_batch_size=b_cap, slot2_distinct_family=False
        )["schedule"]

    tot_full_h_tok = 0
    tot_dc_only_tok = 0
    tot_pruned = 0
    tot_eval = 0

    acc_n = 0
    corr_n = 0

    metrics: dict[str, dict[str, Any]] = {
        nm: {"rounds": [], "calls": [], "extra_calls": [], "tokens": [], "wait_s": [], "overshoots": 0, "mismatches": 0}
        for nm in ("serial", "l0_static", "l1b_hist", "bstar", "fixed_b8")
    }

    for p in problems:
        raw_traces = p["traces"][:h]
        tot_full_h_tok += sum(int(t["output_tokens"]) for t in raw_traces)
        oof_mu: float | None = None
        oof_sigma: float | None = None
        if weight_mode == "causal_oof_sigmoid":
            if oof_stats_by_pid is None or str(p["problem_id"]) not in oof_stats_by_pid:
                raise ValueError(f"Missing OOF reference stats for problem_id={p['problem_id']!r}")
            st_oof = oof_stats_by_pid[str(p["problem_id"])]
            oof_mu = float(st_oof["mu_ref"])
            oof_sigma = float(st_oof["sigma_ref"])

        mod_traces, mod_weights, eff_tok, eff_lat, n_pr, n_ev = _build_deepconf_online_stream(
            raw_traces,
            conf_key=conf_key,
            curve_key=curve_key,
            warmup_n=warmup_n,
            eta_keep=eta_keep,
            stream_tok_s=stream_tok_s,
            weight_mode=weight_mode,
            oof_mu=oof_mu,
            oof_sigma=oof_sigma,
            allow_offline_replay=allow_offline_replay,
        )
        tot_pruned += n_pr
        tot_eval += n_ev
        tot_dc_only_tok += sum(eff_tok)

        canons_mod = _prefix_canons(mod_traces, cluster_mode="v2_online", angle_mode="strict")
        pid_cur = str(p["problem_id"])
        ref_cur = str(p.get("gold_answer", "") or "") or None

        states: dict[int, PrefixState] = {
            d: build_prefix_state(mod_traces[:d], mod_weights[:d], horizon=h, k=d, cluster_mode="v2_online", angle_mode="strict")
            for d in range(1, h + 1)
        }

        # 1. Serial oracle
        k_ser = h
        ser_dec: dict[str, Any] | None = None
        for d in d_cps:
            dec = _eval_decision_general(states[d], policy_kind=policy_kind, policy=policy, cfg=cfg, d_cps=d_cps)
            if dec["action"] != "continue" or d == h:
                k_ser = d
                ser_dec = dec
                break
        if ser_dec is None:
            raise AssertionError("Serial oracle failed to terminate")
        if ser_dec["action"] == "accept":
            acc_n += 1
            if grade_canonical_submission(
                pid_cur,
                ser_dec["canonical_answer"],
                ref_cur,
                mod_traces[:k_ser],
                canons_mod[:k_ser],
                cluster_mode="v2_online",
                angle_mode="strict",
                needs_audit_policy="keep_orig",
            ):
                corr_n += 1

        metrics["serial"]["rounds"].append(k_ser)
        metrics["serial"]["calls"].append(k_ser)
        metrics["serial"]["extra_calls"].append(0)
        metrics["serial"]["tokens"].append(sum(eff_tok[:k_ser]))
        metrics["serial"]["wait_s"].append(sum(eff_lat[:k_ser]))

        # 2. Naive Speculative Fixed-B=8
        fb = simulate_speculative_fixed_batch(k_ser, h, b_cap, eff_lat)
        k_fb = int(fb["calls_dispatched"])
        metrics["fixed_b8"]["rounds"].append(int(fb["n_rounds"]))
        metrics["fixed_b8"]["calls"].append(k_fb)
        metrics["fixed_b8"]["extra_calls"].append(int(fb["extra_calls"]))
        metrics["fixed_b8"]["tokens"].append(sum(eff_tok[:k_fb]))
        metrics["fixed_b8"]["wait_s"].append(float(fb["batch_wait_s"]))
        if bool(fb["overshoot_violated"]):
            metrics["fixed_b8"]["overshoots"] += 1

        def _run_batch_sched(
            name: str,
            batch_fn: Callable[[int, PrefixState | None, int], int],
            *,
            st_map: Mapping[int, PrefixState] = states,
            lat_arr: Sequence[float] = eff_lat,
            tok_arr: Sequence[int] = eff_tok,
            k_target: int = k_ser,
            dec_target: Mapping[str, Any] = ser_dec,
        ) -> None:
            k_cur = 0
            r_idx = 0
            w_sum = 0.0
            par_dec: dict[str, Any] | None = None
            while k_cur < h:
                st_cur = None if k_cur == 0 else st_map[k_cur]
                b = max(1, min(b_cap, h - k_cur, int(batch_fn(k_cur, st_cur, r_idx))))
                r_idx += 1
                w_sum += max(lat_arr[k_cur : k_cur + b])
                stopped = False
                for d in range(k_cur + 1, k_cur + b + 1):
                    if d in d_cps:
                        dec_d = _eval_decision_general(
                            st_map[d], policy_kind=policy_kind, policy=policy, cfg=cfg, d_cps=d_cps
                        )
                        if dec_d["action"] != "continue" or d == h:
                            par_dec = dec_d
                            stopped = True
                            break
                k_cur += b
                if stopped:
                    break
            if par_dec is None:
                raise AssertionError(f"Batch scheduler {name} failed to terminate")
            extra = k_cur - k_target
            if extra != 0:
                metrics[name]["overshoots"] += 1
            if (
                par_dec["action"] != dec_target["action"]
                or par_dec["canonical_answer"] != dec_target["canonical_answer"]
            ):
                metrics[name]["mismatches"] += 1
            metrics[name]["rounds"].append(r_idx)
            metrics[name]["calls"].append(k_cur)
            metrics[name]["extra_calls"].append(extra)
            metrics[name]["tokens"].append(sum(tok_arr[:k_cur]))
            metrics[name]["wait_s"].append(w_sum)

        # 3. L0 Static Safe
        _run_batch_sched("l0_static", lambda _k, _st, r_idx: l0_sched[r_idx] if r_idx < len(l0_sched) else 1)

        # 4. L1b History-Reachable & 5. b*
        if policy_kind == "VoteLock":
            _run_batch_sched(
                "l1b_hist",
                lambda k_c, st_c, _r: compute_votelock_history_reachable_l1b_batch(
                    k_c,
                    0.0 if st_c is None else float(st_c.w1),
                    h,
                    checkable_depths=d_cps,
                    max_batch_size=b_cap,
                    mode="exact_tie_aware",
                )["b_safe"],
            )
            _run_batch_sched(
                "bstar",
                lambda _k, st_c, _r: compute_votelock_max_safe_batch(
                    st_c, h, checkable_depths=d_cps, max_batch_size=b_cap, exact_tie_aware=True
                )["b_star"],
            )
        else:
            if policy is None or cfg is None:
                raise ValueError("policy and cfg are required for PACT policies")
            _run_batch_sched(
                "l1b_hist",
                lambda k_c, st_c, _r: compute_level1b_history_reachable_batch(
                    k_c,
                    0.0 if st_c is None else float(st_c.w1),
                    h,
                    policy,
                    cfg,
                    checkable_depths=d_cps,
                    max_batch_size=b_cap,
                    slot2_distinct_family=False,
                    exact_tie_aware=False,
                )["b_safe"],
            )
            _run_batch_sched(
                "bstar",
                lambda _k, st_c, _r: compute_max_safe_batch_from_state(
                    st_c,
                    h,
                    policy,
                    cfg,
                    checkable_depths=d_cps,
                    max_batch_size=b_cap,
                    slot2_distinct_family=False,
                    exact_tie_aware=False,
                )["b_star"],
            )

    for nm in ("l0_static", "l1b_hist", "bstar"):
        if metrics[nm]["overshoots"] != 0 or metrics[nm]["mismatches"] != 0:
            raise AssertionError(
                f"Zero-overshoot/equivalence invariant violated on {split_name}|{stream_label}|{weight_mode}|{policy_label}|{nm}: "
                f"ov={metrics[nm]['overshoots']}, mism={metrics[nm]['mismatches']}"
            )

    ser_tok = sum(metrics["serial"]["tokens"])
    fb_tok = sum(metrics["fixed_b8"]["tokens"])
    bs_tok = sum(metrics["bstar"]["tokens"])
    if bs_tok != ser_tok:
        raise AssertionError(f"Token equivalence broken: bstar={bs_tok} != serial={ser_tok}")

    sel_risk = _rf(100.0 * (acc_n - corr_n) / acc_n, 3) if acc_n > 0 else None
    r_ser = float(np.mean(metrics["serial"]["rounds"]))
    r_l0 = float(np.mean(metrics["l0_static"]["rounds"]))
    r_l1b = float(np.mean(metrics["l1b_hist"]["rounds"]))
    r_bs = float(np.mean(metrics["bstar"]["rounds"]))
    r_fb = float(np.mean(metrics["fixed_b8"]["rounds"]))
    w_ser = float(np.mean(metrics["serial"]["wait_s"]))
    w_l0 = float(np.mean(metrics["l0_static"]["wait_s"]))
    w_l1b = float(np.mean(metrics["l1b_hist"]["wait_s"]))
    w_bs = float(np.mean(metrics["bstar"]["wait_s"]))
    w_fb = float(np.mean(metrics["fixed_b8"]["wait_s"]))

    return {
        "split": split_name,
        "horizon": h,
        "stream": stream_label,
        "evaluation_regime": eval_regime,
        "weight_mode": weight_mode,
        "policy": policy_label,
        "n_problems": n,
        "warmup_n": warmup_n,
        "eta_keep": eta_keep,
        "prune_rate_pct": _rf(100.0 * tot_pruned / max(1, tot_eval), 2) if tot_eval > 0 else 0.0,
        "cov_pct": _rf(100.0 * acc_n / max(1, n), 3),
        "acc_pct": _rf(100.0 * corr_n / max(1, n), 3),
        "selective_risk_pct": sel_risk,
        "mean_calls_serial_bstar": _rf(float(np.mean(metrics["bstar"]["calls"])), 4),
        "mean_calls_fixed_b8": _rf(float(np.mean(metrics["fixed_b8"]["calls"])), 4),
        "fixed_b8_overshoot_prob_rate": _rf(metrics["fixed_b8"]["overshoots"] / max(1, n), 4),
        "fixed_b8_extra_tok_waste_pct": _rf(100.0 * (fb_tok - bs_tok) / max(1, bs_tok), 3),
        "rounds_serial": _rf(r_ser, 4),
        "rounds_l0_static": _rf(r_l0, 4),
        "rounds_l1b_hist": _rf(r_l1b, 4),
        "rounds_bstar": _rf(r_bs, 4),
        "rounds_fixed_b8": _rf(r_fb, 4),
        "delta_r_l0_minus_bstar": _rf(r_l0 - r_bs, 4),
        "delta_r_l1b_minus_bstar": _rf(r_l1b - r_bs, 4),
        "wait_serial_s": _rf(w_ser, 2),
        "wait_l0_static_s": _rf(w_l0, 2),
        "wait_l1b_hist_s": _rf(w_l1b, 2),
        "wait_bstar_s": _rf(w_bs, 2),
        "wait_fixed_b8_s": _rf(w_fb, 2),
        "delta_w_l0_minus_bstar_s": _rf(w_l0 - w_bs, 2),
        "speedup_bstar_vs_serial_x": _rf(w_ser / max(1e-9, w_bs), 3),
        f"tokens_full{h}_M": _rf(tot_full_h_tok / 1e6, 4),
        f"tokens_dc_only_{h}_M": _rf(tot_dc_only_tok / 1e6, 4),
        "tokens_fixed_b8_M": _rf(fb_tok / 1e6, 4),
        "tokens_bstar_M": _rf(bs_tok / 1e6, 4),
        f"tok_saved_vs_full{h}_pct": _rf(100.0 * (tot_full_h_tok - bs_tok) / max(1, tot_full_h_tok), 2),
        "tok_saved_by_dc_only_pct": _rf(100.0 * (tot_full_h_tok - tot_dc_only_tok) / max(1, tot_full_h_tok), 2),
        "bstar_overshoots": metrics["bstar"]["overshoots"],
        "bstar_mismatches": metrics["bstar"]["mismatches"],
    }


def _summarize_oof_groups(oof_stats_by_pid: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for st in oof_stats_by_pid.values():
        tg = str(st["target_group"])
        if tg not in grouped:
            grouped[tg] = {
                "oof_scheme": str(st["oof_scheme"]),
                "ref_group": str(st["ref_group"]),
                "mu_ref": _rf(float(st["mu_ref"]), 6),
                "sigma_ref": _rf(float(st["sigma_ref"]), 6),
                "n_ref_problems": int(st["n_ref_problems"]),
                "n_ref_traces": int(st["n_ref_traces"]),
            }
    return dict(sorted(grouped.items()))


def run_evaluation(run_dir: Path, *, horizon: int | None = None) -> dict[str, Any]:
    """Execute full white-box DeepConf-Online + b* + causal weighted evaluation on ``run_dir``."""
    t0 = time.perf_counter()
    traces_path = run_dir / "traces.jsonl"
    problems = load_whitebox_problems(traces_path, horizon=horizon)
    h = int(problems[0]["horizon"])
    model_name = str(problems[0].get("model") or "Qwen/Qwen3-8B-FP8")
    sparse_c, dense_d, warmup_ns = build_horizon_schedules(h)
    primary_warm = warmup_ns[-1]

    splits, combined_key = build_evaluation_splits(problems)
    diagnostics = {k: _compute_dataset_diagnostics(v, horizon=h) for k, v in splits.items()}
    stream_tok_s = float(diagnostics[combined_key]["l4_est_single_stream_tok_per_s"])
    oof_stats_by_pid = compute_causal_oof_conf_stats(problems, conf_key="lowest_group_conf_w2048")
    oof_group_summary = _summarize_oof_groups(oof_stats_by_pid)

    diag_parts = [
        f"{k} maj{h}={diagnostics[k][f'maj{h}_accuracy_pct']}%"
        for k in splits
    ]
    print(
        f"[WhiteBox] Loaded {len(problems)} problems (H={h}, {len(problems) * h} traces, model={model_name}), "
        f"{', '.join(diag_parts)}, est_stream_tok_s={stream_tok_s}"
    )

    # ------------------------------------------------------------------
    # Part 1: Official evaluate_deepconf_offline_and_bstar grid
    # ------------------------------------------------------------------
    official_rows: list[dict[str, Any]] = []

    def _lat_fn_raw(tr: Mapping[str, Any]) -> float:
        return float(tr.get("output_tokens", 0)) / max(1e-6, stream_tok_s)

    for split_name, split_probs in splits.items():
        paths = [p["traces"] for p in split_probs]
        pids = [p["problem_id"] for p in split_probs]
        refs = [p["gold_answer"] for p in split_probs]
        for conf_tag, conf_key, curve_key in (
            ("w2048", "lowest_group_conf_w2048", "conf_min_curve_w2048_s64"),
            ("w512", "lowest_group_conf_w512", "conf_min_curve_w512_s64"),
        ):
            conf_list = [[float(t[conf_key]) for t in p["traces"]] for p in split_probs]
            conf_curves = [[t[curve_key] for t in p["traces"]] for p in split_probs]
            for warmup_n in warmup_ns:
                for eta_keep in (0.90, 0.50, 0.10):
                    for tau in (0.45, 0.35):
                        res = evaluate_deepconf_offline_and_bstar(
                            paths,
                            conf_list,
                            horizon=h,
                            keep_ratio=eta_keep,
                            tau=tau,
                            shrink_m=1.0,
                            checkable_depths=sparse_c,
                            max_batch_size=8,
                            conf_curves=conf_curves,
                            warmup_n=warmup_n,
                            eta_keep=eta_keep,
                            pids=pids,
                            refs=refs,
                            latency_fn=_lat_fn_raw,
                        )
                        onl = res["online_plus_bstar"]
                        off = res["offline"]
                        if int(onl["extra_calls_total"]) != 0 or int(onl["decision_mismatches"]) != 0:
                            raise AssertionError(f"Official DeepConf+b* failed invariant: {res}")
                        official_rows.append(
                            {
                                "split": split_name,
                                "horizon": h,
                                "conf_metric": conf_tag,
                                "warmup_n": warmup_n,
                                "keep_eta": eta_keep,
                                "tau": tau,
                                "n_problems": res["n_problems"],
                                "offline_cov_pct": off["coverage_pct"],
                                "offline_acc_pct": off["accuracy_pct"],
                                "offline_risk_pct": off["selective_risk_pct"],
                                "online_prune_rate_pct": onl["prune_rate_pct"],
                                "online_cov_pct": onl["coverage_pct"],
                                "online_acc_pct": onl["accuracy_pct"],
                                "online_risk_pct": onl["selective_risk_pct"],
                                "online_mean_rounds": onl["mean_rounds"],
                                "online_mean_calls": onl["mean_calls"],
                                "online_mean_wait_s": onl["mean_wait_s"],
                                "extra_calls_total": onl["extra_calls_total"],
                                "decision_mismatches": onl["decision_mismatches"],
                            }
                        )

    print(f"[WhiteBox] Part 1 official grid done: {len(official_rows)} cells, 0 extra calls, 0 mismatches")

    # ------------------------------------------------------------------
    # Part 2: Full Orthogonal DeepConf-Online + Schedulers Matrix (B=8)
    # ------------------------------------------------------------------
    ortho_rows: list[dict[str, Any]] = []
    policy_specs: list[tuple[str, str, PolicySpec | None, DecisionConfig | None, tuple[int, ...]]] = [
        ("S_sparse(0.45)", "PACT", PolicySpec("S", sparse_c, h, het_tier1_agree=False, shrink_m=1.0), DecisionConfig(tau=0.45), sparse_c),
        ("S_sparse(0.35)", "PACT", PolicySpec("S", sparse_c, h, het_tier1_agree=False, shrink_m=1.0), DecisionConfig(tau=0.35), sparse_c),
        ("Exact_Stop(0.35)", "PACT", PolicySpec("Exact_Stop", dense_d, h, het_tier1_agree=False, shrink_m=1.0), DecisionConfig(tau=0.35), dense_d),
        ("VoteLock(exact)", "VoteLock", None, None, dense_d),
    ]
    stream_configs: list[tuple[str, str, str, int, float]] = [
        ("Unpruned_Raw", "lowest_group_conf_w2048", "conf_min_curve_w2048_s64", primary_warm, 1.0),
    ]
    for wn in warmup_ns:
        for eta, eta_tag in ((0.90, "eta90"), (0.50, "eta50"), (0.10, "eta10")):
            stream_configs.append(
                (f"DeepConf_w2048_w{wn}_{eta_tag}", "lowest_group_conf_w2048", "conf_min_curve_w2048_s64", wn, eta)
            )
    stream_configs.append(
        (f"DeepConf_w512_w{primary_warm}_eta50", "lowest_group_conf_w512", "conf_min_curve_w512_s64", primary_warm, 0.50)
    )

    for split_name, split_probs in splits.items():
        for stream_label, ckey, cvkey, wn, eta in stream_configs:
            for pol_label, pol_kind, pol_spec, pol_cfg, d_cps in policy_specs:
                row = _simulate_orthogonal_policy(
                    split_probs,
                    horizon=h,
                    split_name=split_name,
                    stream_label=stream_label,
                    conf_key=ckey,
                    curve_key=cvkey,
                    warmup_n=wn,
                    eta_keep=eta,
                    policy_label=pol_label,
                    policy_kind=pol_kind,
                    policy=pol_spec,
                    cfg=pol_cfg,
                    d_cps=d_cps,
                    b_cap=8,
                    stream_tok_s=stream_tok_s,
                    weight_mode="binary",
                )
                ortho_rows.append(row)

    print(f"[WhiteBox] Part 2 orthogonal scheduler matrix done: {len(ortho_rows)} cells, 0 overshoots, 0 mismatches")

    # ------------------------------------------------------------------
    # Part 3: Strictly Causal Online Logprob Weights vs Binary + Offline Replay Control
    # ------------------------------------------------------------------
    weighted_rows: list[dict[str, Any]] = []
    weight_specs: tuple[tuple[str, bool], ...] = (
        ("binary", False),
        ("causal_geo_prob", False),
        ("causal_oof_sigmoid", False),
        ("offline_fixed_w16_minmax", True),
    )
    part3_streams: tuple[tuple[str, str, str, int, float], ...] = (
        ("Unpruned_Raw", "lowest_group_conf_w2048", "conf_min_curve_w2048_s64", primary_warm, 1.0),
        (
            f"DeepConf_w2048_w{primary_warm}_eta50",
            "lowest_group_conf_w2048",
            "conf_min_curve_w2048_s64",
            primary_warm,
            0.50,
        ),
    )
    for split_name, split_probs in splits.items():
        for weight_mode, allow_off in weight_specs:
            for stream_label, ckey, cvkey, wn, eta in part3_streams:
                for pol_label, pol_kind, pol_spec, pol_cfg, d_cps in policy_specs:
                    row = _simulate_orthogonal_policy(
                        split_probs,
                        horizon=h,
                        split_name=split_name,
                        stream_label=stream_label,
                        conf_key=ckey,
                        curve_key=cvkey,
                        warmup_n=wn,
                        eta_keep=eta,
                        policy_label=pol_label,
                        policy_kind=pol_kind,
                        policy=pol_spec,
                        cfg=pol_cfg,
                        d_cps=d_cps,
                        b_cap=8,
                        stream_tok_s=stream_tok_s,
                        weight_mode=weight_mode,
                        oof_stats_by_pid=oof_stats_by_pid,
                        allow_offline_replay=allow_off,
                    )
                    weighted_rows.append(row)

    causal_w_rows = [r for r in weighted_rows if r["evaluation_regime"] == "strictly_causal_online"]
    offline_w_rows = [r for r in weighted_rows if r["evaluation_regime"] == "offline_fixed_weight_replay"]
    print(
        f"[WhiteBox] Part 3 logprob-weighted comparison done: {len(weighted_rows)} cells "
        f"(strictly_causal_online={len(causal_w_rows)}, offline_fixed_weight_replay={len(offline_w_rows)}), "
        "0 overshoots, 0 mismatches"
    )

    _write_tsv(run_dir / "whitebox_deepconf_official_grid.tsv", official_rows)
    _write_tsv(run_dir / "whitebox_deepconf_orthogonal_schedulers.tsv", ortho_rows)
    _write_tsv(run_dir / "whitebox_logprob_weighted_pact.tsv", weighted_rows)

    headline_comb_ortho = [r for r in ortho_rows if r["split"] == combined_key]
    headline_comb_weighted = [r for r in weighted_rows if r["split"] == combined_key]
    headline_comb_weighted_causal = [
        r for r in headline_comb_weighted if r["evaluation_regime"] == "strictly_causal_online"
    ]
    headline_comb_weighted_offline = [
        r for r in headline_comb_weighted if r["evaluation_regime"] == "offline_fixed_weight_replay"
    ]
    headline_comb_official = [
        r
        for r in official_rows
        if r["split"] == combined_key and r["conf_metric"] == "w2048" and r["warmup_n"] == primary_warm
    ]

    summary: dict[str, Any] = {
        "schema_version": "wp21_whitebox_deepconf_eval_v2",
        "generated_utc": datetime.now(UTC).isoformat(),
        "model": model_name,
        "horizon": h,
        "combined_split": combined_key,
        "elapsed_s": _rf(time.perf_counter() - t0, 2),
        "weight_regime_contract": {
            "strictly_causal_online": list(STRICTLY_CAUSAL_WEIGHT_MODES),
            "offline_fixed_weight_replay": list(OFFLINE_REPLAY_WEIGHT_MODES),
            "causal_oof_reference_stats": oof_group_summary,
        },
        "diagnostics": diagnostics,
        "invariants": {
            "official_grid_cells": len(official_rows),
            "official_grid_total_extra_calls": sum(int(r["extra_calls_total"]) for r in official_rows),
            "official_grid_total_mismatches": sum(int(r["decision_mismatches"]) for r in official_rows),
            "orthogonal_matrix_cells": len(ortho_rows),
            "orthogonal_matrix_total_bstar_overshoots": sum(int(r["bstar_overshoots"]) for r in ortho_rows),
            "orthogonal_matrix_total_bstar_mismatches": sum(int(r["bstar_mismatches"]) for r in ortho_rows),
            "weighted_matrix_cells": len(weighted_rows),
            "weighted_strictly_causal_online_cells": len(causal_w_rows),
            "weighted_offline_fixed_replay_cells": len(offline_w_rows),
            "weighted_matrix_total_bstar_overshoots": sum(int(r["bstar_overshoots"]) for r in weighted_rows),
            "weighted_matrix_total_bstar_mismatches": sum(int(r["bstar_mismatches"]) for r in weighted_rows),
        },
        "headline_combined_orthogonal": headline_comb_ortho,
        "headline_combined_weighted_strictly_causal": headline_comb_weighted_causal,
        "headline_combined_weighted_offline_replay": headline_comb_weighted_offline,
        "headline_combined_official_w2048": headline_comb_official,
    }
    if combined_key == "AIME24_25_60":
        summary["headline_aime24_25_60_orthogonal"] = headline_comb_ortho
        summary["headline_aime24_25_60_weighted"] = headline_comb_weighted
        summary["headline_aime24_25_60_official_w2048_w16"] = headline_comb_official

    (run_dir / "wp21_whitebox_deepconf_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    print(f"[WhiteBox] ALL DONE in {summary['elapsed_s']}s -> {run_dir}")
    return summary


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="WP21 white-box DeepConf-Online + b* + strictly causal logprob-weight evaluation."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=DEFAULT_RUN_DIR,
        help="Directory containing traces.jsonl and target output TSV/JSON files.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="Trace horizon per problem (default: auto-detect from traces.jsonl, e.g. 16 or 32).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    run_evaluation(args.run_dir, horizon=args.horizon)


if __name__ == "__main__":
    main()
