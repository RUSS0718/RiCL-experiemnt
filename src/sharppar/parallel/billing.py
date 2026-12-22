"""Unified USD billing reconciliation, truncation separation, and retry bounds (P0.5)."""

from __future__ import annotations

import collections
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Any

import numpy as np

from .certification import _require_finite_real, _require_strict_int


@dataclass(frozen=True)
class TraceBillingBreakdown:
    """Per-trace token and USD breakdown separating generation, retries, and PRM."""

    in_tokens: int
    out_tokens: int
    reasoning_tokens: int
    completion_tokens: int
    recorded_retry_waste_in: int
    recorded_retry_waste_out: int
    recorded_retry_waste_total: int
    unallocated_retry_waste_tokens: int
    total_attempts: int
    failed_attempts: int
    drop_retries: int
    has_unrecorded_retry_waste: bool
    double_count_risk_flag: bool
    gen_truncated: bool
    prm_truncated: bool | None
    gen_usd: float
    prm_s: float
    prm_usd: float
    in_flight_concurrent_usd: float
    total_usd: float


def _is_gen_truncated(trace: Mapping[str, Any]) -> bool:
    fr = str(trace.get("finish_reason") or "").strip().lower()
    return bool(trace.get("is_length_truncated") or fr in ("length", "reasoning_capped"))


def reconcile_trace_billing(
    trace: Mapping[str, Any],
    model_key: str,
    cost_table: Mapping[str, Any],
    *,
    prm_lat_ms: float | None = None,
    prm_truncated: bool | None = None,
    concurrent_in_flight: bool = False,
) -> TraceBillingBreakdown:
    """Reconcile USD billing for one trace without double-counting ``reasoning_tokens``.

    Explicitly tracks:
      - ``in_tokens = prompt_tokens + retry_waste_prompt_tokens``
      - ``out_tokens = output_tokens + retry_waste_output_tokens`` (``output_tokens`` already
        includes ``reasoning_tokens + completion_tokens``)
      - ``gen_truncated`` vs ``prm_truncated`` separation
      - ``has_unrecorded_retry_waste`` when retry attempts occurred with zero or unallocated waste tokens
      - ``in_flight_concurrent_usd`` when an already-dispatched trace was not consumed by policy
    """
    models_table = cost_table["models_per_1m_tokens"]
    if model_key not in models_table:
        raise KeyError(f"Unknown model_key {model_key!r} in cost_table")
    rates = models_table[model_key]
    in_rate = _require_finite_real(rates["input"], f"{model_key}.input")
    out_rate = _require_finite_real(rates["output"], f"{model_key}.output")
    gpu_rate_s = _require_finite_real(cost_table["prm_gpu_usd_per_second"], "prm_gpu_usd_per_second")

    tel = trace.get("telemetry") or {}
    prompt_tok = max(0, int(trace.get("prompt_tokens") or 0))
    output_tok = max(0, int(trace.get("output_tokens") or 0))
    reasoning_tok = max(0, int(trace.get("reasoning_tokens") or 0))
    completion_tok = max(0, int(trace.get("completion_tokens") or 0))
    total_tok = max(0, int(trace.get("total_tokens") or 0))

    waste_in = max(0, int(tel.get("retry_waste_prompt_tokens") or 0))
    waste_out = max(0, int(tel.get("retry_waste_output_tokens") or 0))
    waste_tot = max(waste_in + waste_out, int(tel.get("retry_waste_total_tokens") or 0))
    unallocated_waste = max(0, waste_tot - (waste_in + waste_out))

    total_attempts = max(1, int(tel.get("total_attempts") or 1))
    failed_attempts = max(0, int(tel.get("failed_attempts") or 0))
    drop_retries = max(0, int(tel.get("drop_retries") or 0))

    in_tok = prompt_tok + waste_in
    out_tok = output_tok + waste_out

    has_output_split = (completion_tok > 0 or reasoning_tok > 0) or (
        "completion_tokens" in trace and "reasoning_tokens" in trace and output_tok > 0
    )
    double_count_risk = (
        (output_tok < reasoning_tok)
        or ((prompt_tok > 0 or output_tok > 0) and (prompt_tok + output_tok != total_tok))
        or (has_output_split and (reasoning_tok + completion_tok != output_tok))
    )
    retried = total_attempts > 1 or failed_attempts > 0 or drop_retries > 0
    has_unrecorded_retry_waste = bool(retried and ((waste_in + waste_out) == 0 or unallocated_waste > 0))

    gen_usd = (float(in_tok) * in_rate + float(out_tok) * out_rate) / 1_000_000.0
    prm_s = (float(prm_lat_ms) / 1000.0) if (prm_lat_ms is not None and float(prm_lat_ms) > 0.0) else 0.0
    prm_usd = prm_s * gpu_rate_s
    total_usd = gen_usd + prm_usd
    in_flight_usd = total_usd if concurrent_in_flight else 0.0

    return TraceBillingBreakdown(
        in_tokens=in_tok,
        out_tokens=out_tok,
        reasoning_tokens=reasoning_tok,
        completion_tokens=completion_tok,
        recorded_retry_waste_in=waste_in,
        recorded_retry_waste_out=waste_out,
        recorded_retry_waste_total=waste_tot,
        unallocated_retry_waste_tokens=unallocated_waste,
        total_attempts=total_attempts,
        failed_attempts=failed_attempts,
        drop_retries=drop_retries,
        has_unrecorded_retry_waste=has_unrecorded_retry_waste,
        double_count_risk_flag=bool(double_count_risk),
        gen_truncated=_is_gen_truncated(trace),
        prm_truncated=prm_truncated,
        gen_usd=gen_usd,
        prm_s=prm_s,
        prm_usd=prm_usd,
        in_flight_concurrent_usd=in_flight_usd,
        total_usd=total_usd,
    )


def compute_missing_retry_bounds(
    traces: Sequence[Mapping[str, Any]],
    cost_table: Mapping[str, Any],
    prm_lat_map: Mapping[str, float] | None,
    model_key_fn: Callable[[Mapping[str, Any]], str],
    *,
    prm_trunc_map: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    """Compute lower/mid/upper USD sensitivity bounds when retry waste tokens are recorded as zero.

    - ``recorded_lower``: uses recorded token + retry waste counts as-is.
    - ``median_retry_mid``: for traces with ``has_unrecorded_retry_waste=True``, imputes
      ``n_extra_attempts * median_gen_usd(model)`` from clean traces of the same model.
    - ``conservative_upper``: imputes ``n_extra_attempts * p90_gen_usd(model)``.
    """
    lat_map = prm_lat_map or {}
    trunc_map = prm_trunc_map or {}

    breakdowns: list[tuple[str, str, TraceBillingBreakdown]] = []
    clean_gen_by_model: dict[str, list[float]] = collections.defaultdict(list)
    all_gen_by_model: dict[str, list[float]] = collections.defaultdict(list)

    for tr in traces:
        tk = str(tr["trace_key"])
        mkey = model_key_fn(tr)
        lat_ms = lat_map.get(tk)
        prm_trunc = trunc_map.get(tk) if tk in trunc_map else None
        bd = reconcile_trace_billing(
            tr,
            mkey,
            cost_table,
            prm_lat_ms=lat_ms,
            prm_truncated=prm_trunc,
        )
        breakdowns.append((tk, mkey, bd))
        all_gen_by_model[mkey].append(bd.gen_usd)
        if not bd.has_unrecorded_retry_waste and bd.gen_usd > 0.0:
            clean_gen_by_model[mkey].append(bd.gen_usd)

    model_stats: dict[str, dict[str, float]] = {}
    for mkey, vals in all_gen_by_model.items():
        ref_vals = clean_gen_by_model[mkey] if clean_gen_by_model[mkey] else vals
        arr = np.asarray(ref_vals, dtype=np.float64)
        model_stats[mkey] = {
            "median_gen_usd": float(np.median(arr)) if arr.size else 0.0,
            "p90_gen_usd": float(np.percentile(arr, 90)) if arr.size else 0.0,
            "n_ref": int(arr.size),
        }

    lower_map: dict[str, float] = {}
    mid_map: dict[str, float] = {}
    upper_map: dict[str, float] = {}

    n_attempts_gt1 = 0
    n_failed_gt0 = 0
    n_drop_gt0 = 0
    n_unrecorded = 0
    n_double_count_risk = 0
    n_gen_trunc = 0
    n_prm_trunc = 0
    extra_attempts_unrecorded = 0

    for tk, mkey, bd in breakdowns:
        if bd.total_attempts > 1:
            n_attempts_gt1 += 1
        if bd.failed_attempts > 0:
            n_failed_gt0 += 1
        if bd.drop_retries > 0:
            n_drop_gt0 += 1
        if bd.double_count_risk_flag:
            n_double_count_risk += 1
        if bd.gen_truncated:
            n_gen_trunc += 1
        if bd.prm_truncated:
            n_prm_trunc += 1

        lower_map[tk] = bd.total_usd
        if bd.has_unrecorded_retry_waste:
            n_unrecorded += 1
            extra_n = max(1, bd.failed_attempts, bd.drop_retries, bd.total_attempts - 1)
            extra_attempts_unrecorded += extra_n
            ms = model_stats[mkey]
            mid_map[tk] = bd.total_usd + float(extra_n) * ms["median_gen_usd"]
            upper_map[tk] = bd.total_usd + float(extra_n) * ms["p90_gen_usd"]
        else:
            mid_map[tk] = bd.total_usd
            upper_map[tk] = bd.total_usd

    tot_lower = float(sum(lower_map.values()))
    tot_mid = float(sum(mid_map.values()))
    tot_upper = float(sum(upper_map.values()))

    return {
        "counts": {
            "n_traces": len(breakdowns),
            "n_attempts_gt1": n_attempts_gt1,
            "n_failed_gt0": n_failed_gt0,
            "n_drop_retries_gt0": n_drop_gt0,
            "n_unrecorded_retry_waste": n_unrecorded,
            "extra_attempts_unrecorded": extra_attempts_unrecorded,
            "n_double_count_risk": n_double_count_risk,
            "n_gen_truncated": n_gen_trunc,
            "n_prm_truncated": n_prm_trunc,
        },
        "model_reference_gen_usd": model_stats,
        "totals_usd": {
            "recorded_lower": round(tot_lower, 6),
            "median_retry_mid": round(tot_mid, 6),
            "conservative_upper": round(tot_upper, 6),
            "delta_mid_minus_lower": round(tot_mid - tot_lower, 6),
            "delta_upper_minus_lower": round(tot_upper - tot_lower, 6),
        },
        "cost_maps": {
            "recorded_lower": lower_map,
            "median_retry_mid": mid_map,
            "conservative_upper": upper_map,
        },
    }


def compute_arm_partitioned_retry_sensitivity(
    traces: Sequence[Mapping[str, Any]],
    arm_a_keys: AbstractSet[str],
    arm_b_keys: AbstractSet[str],
    cost_table: Mapping[str, Any],
    prm_lat_map: Mapping[str, float] | None,
    model_key_fn: Callable[[Mapping[str, Any]], str],
    *,
    prm_trunc_map: Mapping[str, bool] | None = None,
    max_output_tokens: int = 24576,
) -> dict[str, Any]:
    """Partition unrecorded retry traces by arm usage and bound conditional ``rho = Cost(A)/Cost(B)``.

    Splits ``has_unrecorded_retry_waste`` traces into four mutually exclusive buckets:
      - ``PK``: consumed by both Arm A and Arm B (must take identical missing price in both arms)
      - ``P_only``: consumed only by Arm A
      - ``K_only``: consumed only by Arm B
      - ``neither``: consumed by neither arm

    Reports conditional ``[min_rho, max_rho]`` under:
      1. ``p90_per_model_cap``: each missing retry attempt bounded in ``[0, p90_gen_usd(model)]``.
      2. ``protocol_max_output_stress``: extreme stress test bounding each missing attempt at
         same ``prompt_tokens`` plus ``max_output_tokens`` (NOT a realistic cost or statistical CI).
    """
    max_out = _require_strict_int(max_output_tokens, "max_output_tokens", min_value=1)
    bounds = compute_missing_retry_bounds(
        traces,
        cost_table,
        prm_lat_map,
        model_key_fn,
        prm_trunc_map=prm_trunc_map,
    )
    base_map = bounds["cost_maps"]["recorded_lower"]
    p90_map = bounds["cost_maps"]["conservative_upper"]
    models_table = cost_table["models_per_1m_tokens"]

    p0 = float(sum(base_map[tk] for tk in arm_a_keys))
    k0 = float(sum(base_map[tk] for tk in arm_b_keys))
    if k0 <= 0.0:
        raise ValueError(f"Arm B recorded cost must be > 0, got {k0}")
    recorded_rho = p0 / k0

    buckets: dict[str, dict[str, float | int]] = {
        name: {"n_traces": 0, "extra_attempts": 0, "p90_delta_usd": 0.0, "cap_delta_usd": 0.0}
        for name in ("PK", "P_only", "K_only", "neither")
    }
    lat_map = prm_lat_map or {}
    trunc_map = prm_trunc_map or {}

    for tr in traces:
        tk = str(tr["trace_key"])
        mkey = model_key_fn(tr)
        bd = reconcile_trace_billing(
            tr,
            mkey,
            cost_table,
            prm_lat_ms=lat_map.get(tk),
            prm_truncated=trunc_map.get(tk) if tk in trunc_map else None,
        )
        if not bd.has_unrecorded_retry_waste:
            continue
        extra_n = max(1, bd.failed_attempts, bd.drop_retries, bd.total_attempts - 1)
        rates = models_table[mkey]
        in_rate = float(rates["input"])
        out_rate = float(rates["output"])
        prompt_tok = max(0, int(tr.get("prompt_tokens") or 0))
        cap_delta = float(extra_n) * (float(prompt_tok) * in_rate + float(max_out) * out_rate) / 1_000_000.0
        p90_delta = float(p90_map[tk] - base_map[tk])

        in_a = tk in arm_a_keys
        in_b = tk in arm_b_keys
        bname = "PK" if (in_a and in_b) else ("P_only" if in_a else ("K_only" if in_b else "neither"))
        bkt = buckets[bname]
        bkt["n_traces"] = int(bkt["n_traces"]) + 1
        bkt["extra_attempts"] = int(bkt["extra_attempts"]) + extra_n
        bkt["p90_delta_usd"] = float(bkt["p90_delta_usd"]) + p90_delta
        bkt["cap_delta_usd"] = float(bkt["cap_delta_usd"]) + cap_delta

    formatted_buckets = {
        name: {
            "n_traces": int(vals["n_traces"]),
            "extra_attempts": int(vals["extra_attempts"]),
            "p90_delta_usd": round(float(vals["p90_delta_usd"]), 6),
            "cap_delta_usd": round(float(vals["cap_delta_usd"]), 6),
        }
        for name, vals in buckets.items()
    }

    scenarios: dict[str, Any] = {}
    for sname, dkey, is_stress, note in (
        (
            "p90_per_model_cap",
            "p90_delta_usd",
            False,
            "Conditional range allowing each unrecorded retry attempt to vary in [0, per-model P90 gen USD], keeping shared PK trace prices identical across both arms.",
        ),
        (
            "protocol_max_output_stress",
            "cap_delta_usd",
            True,
            f"Extreme stress test bounding each unrecorded retry attempt at same prompt_tokens + max_output_tokens={max_out}. NOT a realistic cost estimate or statistical CI.",
        ),
    ):
        q = float(buckets["PK"][dkey])
        d_p = float(buckets["P_only"][dkey])
        d_k = float(buckets["K_only"][dkey])
        min_rho = min((p0 + x) / (k0 + x + d_k) for x in (0.0, q))
        max_rho = max((p0 + x + d_p) / (k0 + x) for x in (0.0, q))
        scenarios[sname] = {
            "min_rho": round(min_rho, 6),
            "max_rho": round(max_rho, 6),
            "crosses_090": bool(min_rho <= 0.90 + 1e-12),
            "is_extreme_stress_test": is_stress,
            "note": note,
        }

    return {
        "recorded_arm_a_usd": round(p0, 6),
        "recorded_arm_b_usd": round(k0, 6),
        "recorded_rho": round(recorded_rho, 6),
        "max_output_tokens": max_out,
        "buckets": formatted_buckets,
        "conditional_scenarios": scenarios,
    }
