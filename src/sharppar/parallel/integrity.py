"""Strict input integrity verification and dual-mode path assembly for PACT (P0.1)."""

from __future__ import annotations

import collections
import json
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .certification import _require_strict_int
from .support import _validate_unit_weight

VALID_ASSEMBLY_MODES: tuple[str, ...] = ("strict", "lenient_frozen")
_TRUNC_FINISH_REASONS: frozenset[str] = frozenset({"length", "reasoning_capped"})


@dataclass(frozen=True)
class IntegrityViolation:
    """Structured integrity failure record emitted during trace path assembly."""

    code: str
    problem_id: str | None
    trace_key: str | None
    detail: str


class IntegrityError(ValueError):
    """Raised in ``strict`` mode when trace inputs violate P0.1 integrity invariants."""

    def __init__(self, violations: Sequence[IntegrityViolation]) -> None:
        self.violations: tuple[IntegrityViolation, ...] = tuple(violations)
        counts = collections.Counter(v.code for v in self.violations)
        preview = "; ".join(f"[{v.code}] pid={v.problem_id} tk={v.trace_key}: {v.detail}" for v in self.violations[:5])
        summary = ", ".join(f"{k}={n}" for k, n in sorted(counts.items()))
        super().__init__(f"Input integrity failed ({len(self.violations)} violations: {summary}). First: {preview}")


@dataclass(frozen=True)
class AssembledBundle:
    """Validated and assembled problem paths with split indices and conservation ledger."""

    paths: list[list[dict[str, Any]]]
    pids: list[str]
    gids: list[str]
    splits: list[str | None]
    sources: list[str]
    cal_pos: list[int]
    eval_pos: list[int]
    mode: str
    failure_ledger: list[dict[str, Any]]
    stats: dict[str, Any]


def _is_trace_truncated_row(trace: Mapping[str, Any]) -> bool:
    fr = str(trace.get("finish_reason") or "").strip().lower()
    return bool(trace.get("is_length_truncated") or fr in _TRUNC_FINISH_REASONS)


def _trace_needs_score(trace: Mapping[str, Any]) -> bool:
    if trace.get("is_failed_slot") or trace.get("skip_prm") or _is_trace_truncated_row(trace):
        return False
    ext = trace.get("extracted_answer")
    return ext is not None and bool(str(ext).strip())


def _extract_family_tag(trace: Mapping[str, Any]) -> str:
    for key in ("side", "cohort", "model"):
        val = trace.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _resolve_trace_key(
    trace: Mapping[str, Any],
    score_key_fn: Callable[[Mapping[str, Any]], str] | None,
) -> str | None:
    if score_key_fn is not None:
        key = score_key_fn(trace)
        return key.strip() if isinstance(key, str) and key.strip() else None
    raw = trace.get("trace_key")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def _make_failed_slot(pid: str, gid: str, fam: str, sample_idx: int) -> dict[str, Any]:
    return {
        "problem_id": pid,
        "question_group_id": gid,
        "trace_key": f"__FAILED_SLOT__|{fam}|{pid}|{sample_idx}",
        "side": fam,
        "sample_idx": sample_idx,
        "extracted_answer": None,
        "correct": False,
        "is_length_truncated": False,
        "skip_prm": True,
        "is_failed_slot": True,
        "total_tokens": 0,
        "prompt_tokens": 0,
        "output_tokens": 0,
        "ep1_prob": 0.0,
    }


def load_raw_score_rows(
    score_rows: Sequence[Mapping[str, Any]],
    *,
    score_field: str = "ep1_prob",
    key_field: str = "trace_key",
    skip_field: str = "skipped",
) -> tuple[dict[str, Any], set[str], list[IntegrityViolation]]:
    """Validate raw verifier score records before any clipping, fallback, or assembly.

    Never applies ``clip01`` and never backfills missing scores with ``0.5``.
    Returns ``(raw_score_map, skipped_score_keys, violations)``.
    """
    raw_score_map: dict[str, Any] = {}
    skipped_keys: set[str] = set()
    violations: list[IntegrityViolation] = []

    for idx, row in enumerate(score_rows):
        if not isinstance(row, Mapping):
            violations.append(
                IntegrityViolation("INVALID_SCORE_ROW", None, None, f"score_rows[{idx}] must be a mapping")
            )
            continue
        raw_key = row.get(key_field)
        if not isinstance(raw_key, str) or not raw_key.strip():
            violations.append(
                IntegrityViolation("MISSING_SCORE_KEY", None, None, f"score_rows[{idx}] missing non-empty {key_field!r}")
            )
            continue
        tk = raw_key.strip()
        if tk in raw_score_map or tk in skipped_keys:
            violations.append(
                IntegrityViolation("DUPLICATE_SCORE_KEY", None, tk, f"Duplicate score key {tk!r} in raw score rows")
            )
            continue
        if bool(row.get(skip_field)):
            skipped_keys.add(tk)
            continue
        if score_field not in row or row[score_field] is None:
            violations.append(
                IntegrityViolation(
                    "MISSING_SCORE_FIELD",
                    None,
                    tk,
                    f"Non-skipped score row missing {score_field!r}",
                )
            )
            continue
        raw_val = row[score_field]
        try:
            clean_val = _validate_unit_weight(raw_val, idx)
        except (TypeError, ValueError) as exc:
            violations.append(IntegrityViolation("INVALID_SCORE", None, tk, str(exc)))
            continue
        raw_score_map[tk] = clean_val

    return raw_score_map, skipped_keys, violations


def load_raw_score_jsonl(
    path: Path,
    *,
    score_field: str = "ep1_prob",
    key_field: str = "trace_key",
    skip_field: str = "skipped",
) -> tuple[dict[str, Any], set[str], list[IntegrityViolation]]:
    """Read raw verifier score JSONL and validate via :func:`load_raw_score_rows`."""
    rows: list[Mapping[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            rows.append(json.loads(stripped))
    return load_raw_score_rows(
        rows,
        score_field=score_field,
        key_field=key_field,
        skip_field=skip_field,
    )


def assemble_trace_paths(
    prob_rows: Sequence[Mapping[str, Any]],
    trace_rows: Sequence[Mapping[str, Any]],
    score_map: Mapping[str, Any],
    *,
    k_max: int = 8,
    mode: str = "strict",
    het_interleave: bool = True,
    expected_families: tuple[str, ...] | None = None,
    require_splits: bool = False,
    score_key_fn: Callable[[Mapping[str, Any]], str] | None = None,
    allow_extra_score_keys: bool = False,
    allow_unknown_problem_traces: bool = False,
    require_physical_order: bool = False,
    pre_violations: Sequence[IntegrityViolation] = (),
    skipped_score_keys: AbstractSet[str] = frozenset(),
) -> AssembledBundle:
    """Strictly validate and assemble trace paths without silent clamping or problem dropping.

    Modes:
      - ``strict`` (default for all new experiments): rejects missing problems/GIDs, split GID
        leakage, trace GID/split conflicts, unknown-problem traces, duplicate ``trace_key``,
        duplicate expected families, missing/extra/unpaired slots, extra score keys, missing
        scores for scoreable traces, and non-finite/out-of-range scores.
      - ``lenient_frozen``: preserves all input problems and denominator ``K``, inserting explicit
        zero-support failed-slot placeholders and recording every fault in ``failure_ledger``.
    """
    if mode not in VALID_ASSEMBLY_MODES:
        raise ValueError(f"Unknown assembly mode {mode!r}; expected one of {VALID_ASSEMBLY_MODES}")
    k_limit = _require_strict_int(k_max, "k_max", min_value=1)
    if het_interleave and k_limit % 2 != 0:
        raise ValueError(f"het_interleave=True requires even k_max, got {k_limit}")
    if not prob_rows:
        raise ValueError("prob_rows must be non-empty")

    violations: list[IntegrityViolation] = []
    failure_ledger: list[dict[str, Any]] = []
    faulty_pids: set[str] = set()
    pre_violation_tks: set[str] = set()

    def _record_violation(v: IntegrityViolation, *, mark_pid: str | None = None) -> None:
        violations.append(v)
        failure_ledger.append(
            {
                "code": v.code,
                "problem_id": v.problem_id,
                "trace_key": v.trace_key,
                "detail": v.detail,
            }
        )
        if mark_pid is not None:
            faulty_pids.add(mark_pid)
        elif v.problem_id is not None:
            faulty_pids.add(v.problem_id)

    for pv in pre_violations:
        _record_violation(pv)
        if pv.trace_key is not None:
            pre_violation_tks.add(pv.trace_key)

    seen_pids: set[str] = set()
    prob_entries: list[tuple[str, str, str | None, str, dict[str, str | None]]] = []
    prob_gid_map: dict[str, str] = {}
    prob_split_fields_map: dict[str, dict[str, str | None]] = {}
    split_gids: dict[str, set[str]] = collections.defaultdict(set)

    for idx, pr in enumerate(prob_rows):
        raw_pid = pr.get("problem_id")
        pid = raw_pid.strip() if isinstance(raw_pid, str) and raw_pid.strip() else f"__ROW_{idx}__"
        if not isinstance(raw_pid, str) or not raw_pid.strip():
            _record_violation(
                IntegrityViolation("MISSING_PROBLEM_ID", pid, None, f"prob_rows[{idx}] missing problem_id"),
                mark_pid=pid,
            )
        elif pid in seen_pids:
            _record_violation(
                IntegrityViolation("DUPLICATE_PROBLEM_ID", pid, None, f"Duplicate problem_id {pid!r}"),
                mark_pid=pid,
            )
        seen_pids.add(pid)

        raw_gid = pr.get("question_group_id")
        gid = raw_gid.strip() if isinstance(raw_gid, str) and raw_gid.strip() else ""
        if not gid:
            _record_violation(
                IntegrityViolation("MISSING_GID", pid, None, "Missing non-empty question_group_id"),
                mark_pid=pid,
            )
            gid = f"__MISSING_GID__|{pid}"

        raw_s2 = pr.get("stage2_split")
        raw_sp = pr.get("split")
        split_fields = {
            "stage2_split": str(raw_s2).strip() if raw_s2 is not None and str(raw_s2).strip() else None,
            "split": str(raw_sp).strip() if raw_sp is not None and str(raw_sp).strip() else None,
        }
        split_val = split_fields["stage2_split"] if split_fields["stage2_split"] is not None else split_fields["split"]
        if require_splits and split_val not in ("cal", "eval"):
            _record_violation(
                IntegrityViolation("INVALID_SPLIT", pid, None, f"Expected split in ('cal', 'eval'), got {split_val!r}"),
                mark_pid=pid,
            )
        if split_val in ("cal", "eval"):
            split_gids[split_val].add(gid)

        src = str(pr.get("source_pool") or pr.get("source") or "unknown")
        prob_gid_map[pid] = gid
        prob_split_fields_map[pid] = split_fields
        prob_entries.append((pid, gid, split_val, src, split_fields))

    leaked_gids = split_gids["cal"] & split_gids["eval"]
    for lgid in sorted(leaked_gids):
        _record_violation(
            IntegrityViolation("SPLIT_GID_LEAKAGE", None, None, f"question_group_id {lgid!r} appears in both cal and eval")
        )

    # Validate expected_families configuration explicitly (never silently accept duplicate ("A", "A")).
    fam_pair: tuple[str, ...] = ()
    if expected_families is not None:
        cleaned_fams = tuple(str(f).strip() for f in expected_families)
        if any(not f for f in cleaned_fams):
            _record_violation(
                IntegrityViolation("INVALID_EXPECTED_FAMILIES", None, None, f"Empty family in {expected_families!r}")
            )
        elif len(set(cleaned_fams)) != len(cleaned_fams):
            _record_violation(
                IntegrityViolation(
                    "DUPLICATE_EXPECTED_FAMILY",
                    None,
                    None,
                    f"expected_families must contain distinct families, got {expected_families!r}",
                )
            )
        elif het_interleave and len(cleaned_fams) != 2:
            _record_violation(
                IntegrityViolation(
                    "INVALID_EXPECTED_FAMILIES",
                    None,
                    None,
                    f"het_interleave=True requires 2 distinct expected_families, got {expected_families!r}",
                )
            )
        elif not het_interleave and len(cleaned_fams) != 1:
            _record_violation(
                IntegrityViolation(
                    "INVALID_EXPECTED_FAMILIES",
                    None,
                    None,
                    f"het_interleave=False requires 1 expected_family, got {expected_families!r}",
                )
            )
        else:
            fam_pair = cleaned_fams

    # Index traces and check global trace_key uniqueness, GID/split consistency, and unknown problem_id.
    by_pid: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    seen_tks: dict[str, str] = {}
    observed_fams: set[str] = set()
    tk_to_pid: dict[str, str] = {}

    for idx, tr in enumerate(trace_rows):
        raw_tpid = tr.get("problem_id")
        tpid = raw_tpid.strip() if isinstance(raw_tpid, str) and raw_tpid.strip() else ""
        if not tpid:
            _record_violation(
                IntegrityViolation("MISSING_TRACE_PROBLEM_ID", None, None, f"trace_rows[{idx}] missing problem_id")
            )
            continue

        tk = _resolve_trace_key(tr, score_key_fn)
        if tk is None:
            _record_violation(
                IntegrityViolation("MISSING_TRACE_KEY", tpid, None, f"trace_rows[{idx}] missing non-empty trace_key"),
                mark_pid=tpid if tpid in seen_pids else None,
            )
        elif tk in seen_tks:
            first_pid = seen_tks[tk]
            _record_violation(
                IntegrityViolation("DUPLICATE_TRACE_KEY", tpid, tk, f"Duplicate trace_key {tk!r}"),
                mark_pid=tpid if tpid in seen_pids else None,
            )
            if first_pid in seen_pids:
                faulty_pids.add(first_pid)
        else:
            seen_tks[tk] = tpid

        if tpid not in seen_pids:
            if not allow_unknown_problem_traces:
                _record_violation(
                    IntegrityViolation(
                        "UNKNOWN_PROBLEM_TRACE",
                        tpid,
                        tk,
                        f"Trace references problem_id {tpid!r} absent from prob_rows",
                    )
                )
            continue

        if tk is not None:
            tk_to_pid[tk] = tpid
            if tk in pre_violation_tks:
                faulty_pids.add(tpid)

        # Trace-level GID conflict check
        raw_tgid = tr.get("question_group_id")
        if isinstance(raw_tgid, str) and raw_tgid.strip():
            tgid = raw_tgid.strip()
            if tgid != prob_gid_map[tpid]:
                _record_violation(
                    IntegrityViolation(
                        "TRACE_GID_CONFLICT",
                        tpid,
                        tk,
                        f"Trace GID {tgid!r} != manifest GID {prob_gid_map[tpid]!r}",
                    ),
                    mark_pid=tpid,
                )

        # Trace-level same-field split conflict check (safe across Stage 2 split/stage2_split schema)
        p_sfields = prob_split_fields_map[tpid]
        for sfield in ("stage2_split", "split"):
            raw_ts = tr.get(sfield)
            ts_val = str(raw_ts).strip() if raw_ts is not None and str(raw_ts).strip() else None
            ps_val = p_sfields[sfield]
            if ps_val is not None and ts_val is not None and ts_val != ps_val:
                _record_violation(
                    IntegrityViolation(
                        "TRACE_SPLIT_CONFLICT",
                        tpid,
                        tk,
                        f"Trace {sfield}={ts_val!r} != manifest {sfield}={ps_val!r}",
                    ),
                    mark_pid=tpid,
                )

        fam = _extract_family_tag(tr)
        if not fam:
            _record_violation(
                IntegrityViolation("MISSING_FAMILY", tpid, tk, "Missing side/cohort/model family tag"),
                mark_pid=tpid,
            )
        else:
            observed_fams.add(fam)

        raw_si = tr.get("sample_idx")
        if isinstance(raw_si, bool) or not isinstance(raw_si, int) or raw_si < 0:
            _record_violation(
                IntegrityViolation("INVALID_SAMPLE_IDX", tpid, tk, f"Invalid sample_idx {raw_si!r}"),
                mark_pid=tpid,
            )
        by_pid[tpid].append(tr)

    if expected_families is None:
        sorted_obs = tuple(sorted(observed_fams))
        if het_interleave:
            fam_pair = sorted_obs if len(sorted_obs) == 2 else ()
            if len(sorted_obs) > 2:
                _record_violation(
                    IntegrityViolation(
                        "AMBIGUOUS_FAMILIES",
                        None,
                        None,
                        f"het_interleave=True expected 2 families across traces, got {sorted_obs}",
                    )
                )
        else:
            fam_pair = sorted_obs[:1] if len(sorted_obs) == 1 else ()
            if len(sorted_obs) > 1:
                _record_violation(
                    IntegrityViolation(
                        "AMBIGUOUS_FAMILIES",
                        None,
                        None,
                        f"het_interleave=False expected 1 family across traces, got {sorted_obs}",
                    )
                )

    paths: list[list[dict[str, Any]]] = []
    pids_out: list[str] = []
    gids_out: list[str] = []
    splits_out: list[str | None] = []
    sources_out: list[str] = []
    cal_pos: list[int] = []
    eval_pos: list[int] = []
    n_complete = 0
    n_incomplete = 0
    n_physically_unordered_groups = 0
    seen_trace_keys_for_probs: set[str] = set()

    k_per_fam = (k_limit // 2) if het_interleave else k_limit
    expected_idxs = set(range(k_per_fam))

    for prob_idx, (pid, gid, split_val, src, _) in enumerate(prob_entries):
        raw_trs = by_pid.get(pid, [])
        prob_has_fault = pid in faulty_pids
        slots_by_key: dict[tuple[str, int], dict[str, Any]] = {}

        if not fam_pair:
            prob_fams = tuple(sorted({_extract_family_tag(t) for t in raw_trs if _extract_family_tag(t)}))
            if (het_interleave and len(prob_fams) == 2) or (not het_interleave and len(prob_fams) == 1):
                active_fams = prob_fams
            else:
                active_fams = prob_fams[: (2 if het_interleave else 1)]
                _record_violation(
                    IntegrityViolation(
                        "FAMILY_COUNT_MISMATCH",
                        pid,
                        None,
                        f"Expected {'2' if het_interleave else '1'} families, observed {prob_fams}",
                    ),
                    mark_pid=pid,
                )
                prob_has_fault = True
        else:
            active_fams = fam_pair

        seen_slots_for_prob: set[tuple[str, int]] = set()
        fam_idx_seen: dict[str, set[int]] = collections.defaultdict(set)
        fam_physical_seq: dict[str, list[int]] = collections.defaultdict(list)
        physical_pair_seq: list[tuple[str, int]] = []

        for tr in raw_trs:
            tk = _resolve_trace_key(tr, score_key_fn)
            if tk is not None:
                seen_trace_keys_for_probs.add(tk)
            fam = _extract_family_tag(tr)
            si = tr.get("sample_idx")
            if isinstance(si, bool) or not isinstance(si, int) or si < 0:
                prob_has_fault = True
                continue
            if active_fams and fam not in active_fams:
                _record_violation(
                    IntegrityViolation("UNEXPECTED_FAMILY", pid, tk, f"Family {fam!r} not in expected {active_fams}"),
                    mark_pid=pid,
                )
                prob_has_fault = True
                continue
            slot = (fam, si)
            if slot in seen_slots_for_prob:
                _record_violation(
                    IntegrityViolation("DUPLICATE_SAMPLE_IDX", pid, tk, f"Duplicate (family, sample_idx)={slot}"),
                    mark_pid=pid,
                )
                prob_has_fault = True
                continue
            if si >= k_per_fam:
                _record_violation(
                    IntegrityViolation(
                        "UNPAIRED_OR_EXTRA_TRACES",
                        pid,
                        tk,
                        f"sample_idx={si} exceeds expected per-family quota {k_per_fam}",
                    ),
                    mark_pid=pid,
                )
                prob_has_fault = True
                continue
            seen_slots_for_prob.add(slot)
            fam_idx_seen[fam].add(si)
            fam_physical_seq[fam].append(si)
            physical_pair_seq.append(slot)

            row = dict(tr)
            if tk is not None:
                row["trace_key"] = tk
            if _trace_needs_score(row):
                if tk is not None and tk in pre_violation_tks:
                    prob_has_fault = True
                    row["ep1_prob"] = 0.0
                    row["skip_prm"] = True
                    row["is_invalid_score"] = True
                elif tk is not None and tk in skipped_score_keys:
                    _record_violation(
                        IntegrityViolation(
                            "SCORE_SKIPPED_ON_VALID_TRACE",
                            pid,
                            tk,
                            "Score file marked skipped=True for non-truncated non-skip_prm trace",
                        ),
                        mark_pid=pid,
                    )
                    prob_has_fault = True
                    row["ep1_prob"] = 0.0
                    row["skip_prm"] = True
                    row["is_missing_score"] = True
                elif tk is None or tk not in score_map:
                    _record_violation(
                        IntegrityViolation("MISSING_SCORE", pid, tk, "Scoreable trace missing from score_map"),
                        mark_pid=pid,
                    )
                    prob_has_fault = True
                    row["ep1_prob"] = 0.0
                    row["skip_prm"] = True
                    row["is_missing_score"] = True
                else:
                    try:
                        row["ep1_prob"] = _validate_unit_weight(score_map[tk], 0)
                    except (TypeError, ValueError) as exc:
                        _record_violation(
                            IntegrityViolation("INVALID_SCORE", pid, tk, str(exc)),
                            mark_pid=pid,
                        )
                        prob_has_fault = True
                        row["ep1_prob"] = 0.0
                        row["skip_prm"] = True
                        row["is_invalid_score"] = True
            else:
                row["ep1_prob"] = 0.0
            slots_by_key[slot] = row

        # Check completeness per expected family and physical order tracking.
        if active_fams:
            for fam in active_fams:
                missing = sorted(expected_idxs - fam_idx_seen[fam])
                for si in missing:
                    _record_violation(
                        IntegrityViolation("MISSING_SLOT", pid, None, f"Missing slot ({fam}, sample_idx={si})"),
                        mark_pid=pid,
                    )
                    prob_has_fault = True
                if not missing and fam_physical_seq[fam] != list(range(k_per_fam)):
                    n_physically_unordered_groups += 1

        # Assemble canonical logical interleaved sequence [A0, B0, A1, B1, ...] or homogeneous [0..k_max-1].
        seq: list[dict[str, Any]] = []
        render_fams = active_fams
        if het_interleave and len(render_fams) == 1:
            render_fams = (render_fams[0], "__MISSING_FAM_B__")
        elif het_interleave and not render_fams:
            render_fams = ("__MISSING_FAM_A__", "__MISSING_FAM_B__")
        elif (not het_interleave) and not render_fams:
            render_fams = ("__MISSING_FAM__",)

        expected_logical_slots: list[tuple[str, int]] = []
        for si in range(k_per_fam):
            for fam in render_fams:
                slot = (fam, si)
                expected_logical_slots.append(slot)
                if slot in slots_by_key:
                    seq.append(slots_by_key[slot])
                else:
                    seq.append(_make_failed_slot(pid, gid, fam, si))

        if require_physical_order and physical_pair_seq != expected_logical_slots:
            _record_violation(
                IntegrityViolation(
                    "OUT_OF_ORDER_PHYSICAL_ROWS",
                    pid,
                    None,
                    "Physical trace row order differs from canonical logical order",
                ),
                mark_pid=pid,
            )
            prob_has_fault = True

        if prob_has_fault:
            n_incomplete += 1
        else:
            n_complete += 1

        paths.append(seq)
        pids_out.append(pid)
        gids_out.append(gid)
        splits_out.append(split_val)
        sources_out.append(src)
        if split_val == "cal":
            cal_pos.append(prob_idx)
        elif split_val == "eval":
            eval_pos.append(prob_idx)

    # Extra score keys check (including skipped_score_keys)
    all_score_keys = set(score_map.keys()) | set(skipped_score_keys)
    extra_score_keys = sorted(all_score_keys - seen_trace_keys_for_probs)
    if extra_score_keys and not allow_extra_score_keys:
        for etk in extra_score_keys:
            _record_violation(
                IntegrityViolation(
                    "EXTRA_SCORE_KEY",
                    tk_to_pid.get(etk),
                    etk,
                    f"Score key {etk!r} has no matching trace in assembled problems",
                )
            )

    if mode == "strict" and violations:
        raise IntegrityError(violations)

    stats = {
        "n_input_problems": len(prob_rows),
        "n_assembled_problems": len(paths),
        "n_complete": n_complete,
        "n_incomplete_retained": n_incomplete,
        "n_violations": len(violations),
        "violation_counts": dict(collections.Counter(v.code for v in violations)),
        "k_max": k_limit,
        "het_interleave": het_interleave,
        "families": list(fam_pair),
        "n_physically_unordered_groups": n_physically_unordered_groups,
        "extra_score_keys_count": len(extra_score_keys),
        "extra_score_keys_allowed": bool(allow_extra_score_keys),
        "extra_score_keys_sample": extra_score_keys[:20],
    }
    return AssembledBundle(
        paths=paths,
        pids=pids_out,
        gids=gids_out,
        splits=splits_out,
        sources=sources_out,
        cal_pos=cal_pos,
        eval_pos=eval_pos,
        mode=mode,
        failure_ledger=failure_ledger,
        stats=stats,
    )
