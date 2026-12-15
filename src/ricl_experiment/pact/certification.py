"""Typed, data-independent PACT certification utilities and zero-leakage split helpers."""

from __future__ import annotations

import hashlib
import json
import math
import numbers
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta as beta_dist

LTT_DELTA: float = 0.10

HULL_CROSS_TOL = 1e-12
HULL_COST_TOL = 1e-9
ABSTAIN_ANCHOR: tuple[str, float, float] = ("ABSTAIN_0", 0.0, 0.0)


def _require_strict_int(value: Any, name: str, *, min_value: int) -> int:
    """Validate an integer (excluding booleans) and enforce ``>= min_value``."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    out = int(value)
    if out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}")
    return out


def _require_finite_real(value: Any, name: str) -> float:
    """Validate a finite real number (excluding booleans, strings, and complex numbers)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _require_strict_bool(value: Any, name: str) -> bool:
    """Validate a strict boolean flag (``bool`` or ``np.bool_``)."""
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} elements must be booleans, got {type(value).__name__}")
    return bool(value)


def build_fixed40_grid(
    horizon: int,
    shrinkage_m: float = 1.0,
    n_points: int = 40,
) -> list[float]:
    """Construct the strictly data-independent Fixed40 LTT candidate threshold grid.

    Uses ``U_max = horizon / (horizon + shrinkage_m)`` and evaluates
    ``round((0.05 + 0.945 * j / (n_points - 1)) * U_max, 6)`` for ``j = 0..n_points-1``.
    Requires ``horizon >= 1``, finite ``shrinkage_m >= 0.0``, and ``n_points >= 2``.
    """
    h = _require_strict_int(horizon, "horizon", min_value=1)
    m = _require_finite_real(shrinkage_m, "shrinkage_m")
    if m < 0.0:
        raise ValueError(f"shrinkage_m must be >= 0.0, got {m}")
    n = _require_strict_int(n_points, "n_points", min_value=2)

    u_max = float(h) / (float(h) + m)
    denom = float(n - 1)
    return [round((0.05 + 0.945 * (j / denom)) * u_max, 6) for j in range(n)]


def compute_monotone_upper_concave_hull(
    points: Sequence[tuple[str, float, float]],
    *,
    include_zero_abstain: bool = True,
) -> list[tuple[str, float, float]]:
    """Compute the monotone non-decreasing upper concave frontier over ``(name, cost, coverage)``.

    Enforces finite coordinates, optional ``("ABSTAIN_0", 0.0, 0.0)`` anchor, free-disposal
    monotone non-decreasing filtering (retaining the higher-coverage vertex when two points
    fall within ``1e-9`` cost tolerance), and upper-concave popping whenever
    ``cross = (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1) >= -1e-12``.
    """
    if isinstance(points, (str, bytes, Mapping)) or not isinstance(points, Sequence):
        raise TypeError("points must be a sequence of (name, cost, coverage) 3-tuples")
    if not isinstance(include_zero_abstain, (bool, np.bool_)):
        raise TypeError("include_zero_abstain must be a boolean")

    validated: list[tuple[str, float, float]] = []
    for idx, item in enumerate(points):
        if isinstance(item, (str, bytes, Mapping)) or not isinstance(item, Sequence) or len(item) != 3:
            raise TypeError(f"points[{idx}] must be a (name, cost, coverage) 3-tuple")
        nm, cost_raw, cov_raw = item
        if not isinstance(nm, str) or not nm:
            raise TypeError(f"points[{idx}][0] name must be a non-empty str")
        cost = _require_finite_real(cost_raw, f"points[{idx}].cost")
        cov = _require_finite_real(cov_raw, f"points[{idx}].coverage")
        validated.append((nm, cost, cov))

    if include_zero_abstain and not any(
        abs(c) < HULL_COST_TOL and abs(v) < HULL_COST_TOL for _, c, v in validated
    ):
        validated.append(ABSTAIN_ANCHOR)

    if not validated:
        return []

    ordered = sorted(validated, key=lambda x: (x[1], -x[2]))

    mono: list[tuple[str, float, float]] = []
    best_v = -math.inf
    for nm, c_val, v_val in ordered:
        if mono and abs(c_val - mono[-1][1]) < HULL_COST_TOL:
            if v_val > mono[-1][2] + HULL_CROSS_TOL:
                mono[-1] = (nm, c_val, v_val)
                best_v = max(best_v, v_val)
            continue
        if not mono or v_val > best_v + HULL_CROSS_TOL:
            mono.append((nm, c_val, v_val))
            best_v = max(best_v, v_val)

    hull: list[tuple[str, float, float]] = []
    for pt in mono:
        while len(hull) >= 2:
            _, x1, y1 = hull[-2]
            _, x2, y2 = hull[-1]
            _, x3, y3 = pt
            cross = (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)
            if cross >= -HULL_CROSS_TOL:
                hull.pop()
            else:
                break
        hull.append(pt)
    return hull


def summarize_selective_risk(
    accepted: Sequence[bool],
    correct: Sequence[bool],
) -> dict[str, Any]:
    """Compute PACT selective-risk summary metrics.

    When ``n_accepted == 0``, ``selective_risk`` is strictly ``None`` (never ``0.0``).
    ``c100`` is reported in percentage points: ``100.0 * n_correct_accepted / n_total``.
    """
    if isinstance(accepted, (str, bytes, Mapping)) or not isinstance(accepted, Sequence):
        raise TypeError("accepted must be a sequence of booleans")
    if isinstance(correct, (str, bytes, Mapping)) or not isinstance(correct, Sequence):
        raise TypeError("correct must be a sequence of booleans")
    if len(accepted) != len(correct):
        raise ValueError(f"Length mismatch: accepted ({len(accepted)}) != correct ({len(correct)})")

    acc_flags = [_require_strict_bool(v, "accepted") for v in accepted]
    corr_flags = [_require_strict_bool(v, "correct") for v in correct]

    n_total = len(acc_flags)
    n_accepted = sum(1 for a in acc_flags if a)
    n_correct_accepted = sum(1 for a, c in zip(acc_flags, corr_flags, strict=True) if a and c)
    n_errors = n_accepted - n_correct_accepted

    coverage = (float(n_accepted) / float(n_total)) if n_total > 0 else 0.0
    c100 = (100.0 * float(n_correct_accepted) / float(n_total)) if n_total > 0 else 0.0
    selective_risk: float | None = (
        (float(n_errors) / float(n_accepted)) if n_accepted > 0 else None
    )

    return {
        "n_total": n_total,
        "n_accepted": n_accepted,
        "n_errors": n_errors,
        "coverage": coverage,
        "c100": c100,
        "selective_risk": selective_risk,
    }


def group_disjoint_split(
    records: Sequence[Mapping[str, Any]],
    *,
    cal_frac: float = 0.5,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically partition ``records`` into ``(cal_records, eval_records)`` by ``question_group_id``.

    Enforces strict zero-leakage grouping: every record must provide a non-empty string
    ``question_group_id`` (normalized via ``.strip()``), at least two distinct groups must exist,
    and no group ID can appear in both returned splits.
    """
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mapping records")
    frac = _require_finite_real(cal_frac, "cal_frac")
    if not (0.0 < frac < 1.0):
        raise ValueError(f"cal_frac must be strictly in (0, 1), got {frac}")
    seed_int = _require_strict_int(seed, "seed", min_value=-(2**63))

    if not records:
        raise ValueError("records must be non-empty")

    norm_gids: list[str] = []
    unique_groups: set[str] = set()
    for idx, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise TypeError(f"records[{idx}] must be a mapping, got {type(rec).__name__}")
        raw_gid = rec.get("question_group_id")
        if not isinstance(raw_gid, str) or not raw_gid.strip():
            raise ValueError(f"records[{idx}] missing non-empty string 'question_group_id'")
        gid = raw_gid.strip()
        norm_gids.append(gid)
        unique_groups.add(gid)

    if len(unique_groups) < 2:
        raise ValueError(
            f"group_disjoint_split requires at least 2 distinct question_group_id values, got {len(unique_groups)}"
        )

    ordered_groups = sorted(
        unique_groups,
        key=lambda g: (hashlib.sha256(f"{seed_int}|{g}".encode()).hexdigest(), g),
    )
    n_cal_groups = max(1, min(len(ordered_groups) - 1, round(len(ordered_groups) * frac)))
    cal_group_set = set(ordered_groups[:n_cal_groups])

    cal_records: list[dict[str, Any]] = []
    eval_records: list[dict[str, Any]] = []
    for rec, gid in zip(records, norm_gids, strict=True):
        target = cal_records if gid in cal_group_set else eval_records
        target.append(dict(rec))

    return cal_records, eval_records


@lru_cache(maxsize=65536)
def clopper_pearson_upper(errors: int, n_trials: int, alpha_key: float) -> float:
    """Exact one-sided Clopper-Pearson upper confidence bound for ``errors / n_trials``."""
    if n_trials <= 0 or errors >= n_trials:
        return 1.0
    if errors < 0:
        raise ValueError(f"errors must be >= 0, got {errors}")
    return float(beta_dist.ppf(1.0 - float(alpha_key), errors + 1, n_trials - errors))


def calibrate_ltt_arm_p0(
    acc_cal: np.ndarray,
    corr_cal: np.ndarray,
    tok_cal: np.ndarray,
    acc_eval: np.ndarray,
    corr_eval: np.ndarray,
    tok_eval: np.ndarray,
    alphas: Sequence[float],
    *,
    n_hypotheses: int,
    delta: float = LTT_DELTA,
    budget_cap: float | None = None,
    free_uncertified: bool = True,
    risk_mode: str = "selective",
) -> dict[float, dict[str, Any]]:
    """Run LTT Bonferroni certification on ``(T, N_cal)`` and evaluate strictly on ``(T, N_eval)``.

    ``risk_mode="selective"`` bounds conditional selective risk ``P(Wrong | Accept)`` via
    ``errors / n_accepted``. ``risk_mode="marginal"`` bounds marginal miscoverage error
    ``P(Accept & Wrong)`` via ``errors / n_cal_total`` and must NEVER be mixed with
    conditional selective-risk tables.
    """
    if risk_mode not in ("selective", "marginal"):
        raise ValueError(f"Unsupported risk_mode={risk_mode!r}; expected 'selective' or 'marginal'")

    acc_c = np.asarray(acc_cal, dtype=bool)
    corr_c = np.asarray(corr_cal, dtype=bool)
    tok_c = np.asarray(tok_cal, dtype=np.float64)
    acc_e = np.asarray(acc_eval, dtype=bool)
    corr_e = np.asarray(corr_eval, dtype=bool)
    tok_e = np.asarray(tok_eval, dtype=np.float64)

    apt = round(max(1e-9, float(delta) / max(1, int(n_hypotheses))), 12)
    na_cal = np.sum(acc_c, axis=1)
    ne_cal = np.sum(acc_c & (~corr_c), axis=1)
    n_cal_total = int(acc_c.shape[1])
    cal_cost = np.mean(tok_c, axis=1)

    if risk_mode == "selective":
        ucb_cal = np.asarray(
            [clopper_pearson_upper(int(ne), int(na), apt) if na > 0 else 1.0 for ne, na in zip(ne_cal, na_cal, strict=True)],
            dtype=np.float64,
        )
    else:
        ucb_cal = np.asarray(
            [clopper_pearson_upper(int(ne), n_cal_total, apt) if na > 0 else 1.0 for ne, na in zip(ne_cal, na_cal, strict=True)],
            dtype=np.float64,
        )

    n_eval = int(acc_e.shape[1])
    out: dict[float, dict[str, Any]] = {}
    for alpha in alphas:
        mask = (na_cal > 0) & (ucb_cal <= float(alpha))
        if budget_cap is not None:
            mask &= cal_cost <= float(budget_cap)
        valid = np.flatnonzero(mask)
        if len(valid) == 0:
            ev_acc = np.zeros(n_eval, dtype=bool)
            ev_corr = np.zeros(n_eval, dtype=bool)
            ev_tok = np.zeros(n_eval, dtype=np.float64) if free_uncertified else tok_e[-1].copy()
            out[float(alpha)] = {
                "certified": False,
                "chosen_idx": -1,
                "cal_ucb": None,
                "cal_n_acc": 0,
                "risk_mode": risk_mode,
                "ev_acc": ev_acc,
                "ev_corr": ev_corr,
                "ev_tok": ev_tok,
                "n_acc": 0,
                "n_err": 0,
                "coverage": 0.0,
                "correct_per_100": 0.0,
                "conditional_risk": None,
                "marginal_error_rate": 0.0,
                "mean_tok": float(np.mean(ev_tok)),
            }
        else:
            best = max(valid.tolist(), key=lambda i: (int(na_cal[i]), -float(cal_cost[i]), -i))
            ev_acc = acc_e[best]
            ev_corr = corr_e[best]
            ev_tok = tok_e[best]
            n_acc = int(np.sum(ev_acc))
            n_err = int(np.sum(ev_acc & (~ev_corr)))
            n_corr = n_acc - n_err
            out[float(alpha)] = {
                "certified": True,
                "chosen_idx": int(best),
                "cal_ucb": float(ucb_cal[best]),
                "cal_n_acc": int(na_cal[best]),
                "risk_mode": risk_mode,
                "ev_acc": ev_acc,
                "ev_corr": ev_corr,
                "ev_tok": ev_tok,
                "n_acc": n_acc,
                "n_err": n_err,
                "coverage": float(n_acc / max(1, n_eval)),
                "correct_per_100": float(100.0 * n_corr / max(1, n_eval)),
                "conditional_risk": float(n_err / n_acc) if n_acc > 0 else None,
                "marginal_error_rate": float(n_err / max(1, n_eval)),
                "mean_tok": float(np.mean(ev_tok)),
            }
    return out


def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_provenance_manifest(
    *,
    code_paths: Sequence[str | Path],
    input_paths: Mapping[str, str | Path] | Sequence[str | Path] = (),
    config: Mapping[str, Any] | None = None,
    seeds: Mapping[str, int] | Sequence[int] | int | None = None,
) -> dict[str, Any]:
    """Build deterministic SHA-256 provenance manifest over code, inputs, config, and seeds."""
    code_hashes: dict[str, str] = {}
    for raw_p in code_paths:
        p = Path(raw_p)
        code_hashes[str(p).replace("\\", "/")] = _sha256_path(p) if p.is_file() else "MISSING"

    input_hashes: dict[str, str] = {}
    if isinstance(input_paths, Mapping):
        items = list(input_paths.items())
    else:
        items = [(str(Path(p)).replace("\\", "/"), p) for p in input_paths]
    for lbl, raw_p in items:
        p = Path(raw_p)
        input_hashes[str(lbl)] = _sha256_path(p) if p.is_file() else "MISSING"

    cfg_canon = json.dumps(dict(config or {}), sort_keys=True, ensure_ascii=False, default=str)
    seeds_canon = json.dumps(seeds, sort_keys=True, default=str)
    return {
        "code_sha256": code_hashes,
        "input_sha256": input_hashes,
        "config": dict(config or {}),
        "config_sha256": hashlib.sha256(cfg_canon.encode("utf-8")).hexdigest(),
        "seeds": seeds,
        "seeds_sha256": hashlib.sha256(seeds_canon.encode("utf-8")).hexdigest(),
    }
