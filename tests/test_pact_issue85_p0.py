"""Offline regression and boundary tests for Issue #85 P0.1-P0.5 invariants."""

from __future__ import annotations

import csv
import itertools
import math
import random
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.pact import (
    VALID_POLICY_NAMES,
    DecisionConfig,
    IntegrityError,
    PolicySpec,
    aggregate_prefix_clusters_causal,
    assemble_trace_paths,
    audit_cluster_label_conflicts,
    build_fixed40_grid,
    build_prefix_state,
    compute_arm_partitioned_retry_sensitivity,
    compute_missing_retry_bounds,
    compute_monotone_upper_concave_hull,
    decide,
    load_raw_score_rows,
    reconcile_trace_billing,
    replay_path_offline,
    simulate_stream_online,
    summarize_selective_risk,
)
from scripts.apply_wp18_issue85_p03_adjudication import validate_and_load_adjudicated_csv


def _mk_prob(pid: str, gid: str | None = None, *, split: str | None = None, src: str = "omni_short") -> dict:
    row = {
        "problem_id": pid,
        "question_group_id": gid if gid is not None else f"gid:{pid}",
        "source_pool": src,
    }
    if split is not None:
        row["stage2_split"] = split
    return row


def _mk_trace(
    pid: str,
    side: str,
    sample_idx: int,
    ans: str | None,
    *,
    correct: bool = False,
    trunc: bool = False,
    finish_reason: str = "stop",
    skip_prm: bool = False,
    tok: int = 100,
    tk: str | None = None,
) -> dict:
    return {
        "problem_id": pid,
        "question_group_id": f"gid:{pid}",
        "side": side,
        "sample_idx": sample_idx,
        "trace_key": tk if tk is not None else f"{side}|{pid}|{sample_idx}",
        "extracted_answer": ans,
        "correct": correct,
        "is_length_truncated": trunc,
        "finish_reason": finish_reason,
        "skip_prm": skip_prm,
        "total_tokens": tok,
        "prompt_tokens": 20,
        "reasoning_tokens": max(0, tok - 40),
        "completion_tokens": 20,
        "output_tokens": max(0, tok - 20),
        "telemetry": {
            "total_attempts": 1,
            "failed_attempts": 0,
            "drop_retries": 0,
            "retry_waste_prompt_tokens": 0,
            "retry_waste_output_tokens": 0,
            "retry_waste_total_tokens": 0,
        },
    }


def _mk_k8_traces(pid: str, answers: list[str | None], *, correct_ans: str = "42") -> list[dict]:
    out = []
    for i, ans in enumerate(answers):
        side = "A" if i % 2 == 0 else "B"
        si = i // 2
        out.append(_mk_trace(pid, side, si, ans, correct=(ans == correct_ans)))
    return out


# ---------------------------------------------------------------------------
# P0.1 Input Integrity Tests
# ---------------------------------------------------------------------------


def test_p01_minimal_repro_k8_k7_empty_score_map() -> None:
    """Issue #85 repro: K8 + K7 problems with empty score_map must block in strict and retain both in lenient."""
    probs = [_mk_prob("p_k8"), _mk_prob("p_k7")]
    trs = _mk_k8_traces("p_k8", ["42"] * 8) + _mk_k8_traces("p_k7", ["42"] * 8)[:7]

    with pytest.raises(IntegrityError) as exc_info:
        assemble_trace_paths(probs, trs, {}, k_max=8, mode="strict", het_interleave=True)
    codes = {v.code for v in exc_info.value.violations}
    assert "MISSING_SLOT" in codes
    assert "MISSING_SCORE" in codes

    lenient = assemble_trace_paths(probs, trs, {}, k_max=8, mode="lenient_frozen", het_interleave=True)
    assert lenient.stats["n_input_problems"] == 2
    assert lenient.stats["n_assembled_problems"] == 2
    assert lenient.stats["n_complete"] == 0
    assert lenient.stats["n_incomplete_retained"] == 2
    assert lenient.pids == ["p_k8", "p_k7"]
    # Never silently backfill 0.5
    assert all(tr["ep1_prob"] == 0.0 and tr["skip_prm"] is True for path in lenient.paths for tr in path)
    assert lenient.paths[1][-1]["is_failed_slot"] is True
    assert len(lenient.failure_ledger) == 16  # 15 missing scores + 1 missing slot


def test_p01_fault_injection_matrix() -> None:
    """Reject duplicate keys, bad indices, unpaired extras, split leakage, and non-finite scores."""
    probs = [_mk_prob("p1", "g1", split="cal"), _mk_prob("p2", "g1", split="eval")]
    base_trs = _mk_k8_traces("p1", ["1"] * 8) + _mk_k8_traces("p2", ["1"] * 8)
    valid_scores = {t["trace_key"]: 0.8 for t in base_trs}

    # 1. Cross-split GID leakage
    with pytest.raises(IntegrityError) as ei_leak:
        assemble_trace_paths(probs, base_trs, valid_scores, require_splits=True)
    assert any(v.code == "SPLIT_GID_LEAKAGE" for v in ei_leak.value.violations)

    # 2. Duplicate trace_key
    probs_ok = [_mk_prob("p1", "gid:p1", split="cal"), _mk_prob("p2", "gid:p2", split="eval")]
    dup_trs = _mk_k8_traces("p1", ["1"] * 8) + _mk_k8_traces("p2", ["1"] * 8)
    dup_trs[-1]["trace_key"] = dup_trs[0]["trace_key"]
    with pytest.raises(IntegrityError) as ei_dup:
        assemble_trace_paths(probs_ok, dup_trs, valid_scores, require_splits=True)
    assert any(v.code == "DUPLICATE_TRACE_KEY" for v in ei_dup.value.violations)

    # 3. Unpaired extra sample_idx >= k_per_fam
    extra_trs = list(base_trs) + [_mk_trace("p1", "A", 4, "1", tk="A|p1|4")]
    with pytest.raises(IntegrityError) as ei_ext:
        assemble_trace_paths(probs_ok, extra_trs, {**valid_scores, "A|p1|4": 0.9})
    assert any(v.code == "UNPAIRED_OR_EXTRA_TRACES" for v in ei_ext.value.violations)

    # 4. Non-finite / out-of-range / bool score values
    for bad_score in (float("nan"), float("inf"), -0.01, 1.01, True):
        bad_map = dict(valid_scores)
        bad_map["A|p1|0"] = bad_score
        with pytest.raises(IntegrityError) as ei_sc:
            assemble_trace_paths(probs_ok, base_trs, bad_map)
        assert any(v.code == "INVALID_SCORE" for v in ei_sc.value.violations)

    # 5. Truncated / skip_prm traces preserve denominator K without needing score_map entry
    trunc_trs = _mk_k8_traces("p1", ["1"] * 8) + _mk_k8_traces("p2", ["1"] * 8)
    trunc_trs[1]["is_length_truncated"] = True
    trunc_trs[2]["skip_prm"] = True
    partial_scores = {t["trace_key"]: 0.7 for t in trunc_trs if t["trace_key"] not in ("B|p1|0", "A|p1|1")}
    bun = assemble_trace_paths(probs_ok, trunc_trs, partial_scores, require_splits=True)
    assert bun.stats["n_complete"] == 2
    assert len(bun.paths[0]) == 8
    assert bun.paths[0][1]["ep1_prob"] == 0.0 and bun.paths[0][2]["ep1_prob"] == 0.0


def test_p01_raw_score_and_independent_audit_fault_injections() -> None:
    """Cover every P0.1 strict-bypass fault injection identified in the independent audit."""
    probs = [_mk_prob("p1", "gid:p1", split="cal"), _mk_prob("p2", "gid:p2", split="eval")]
    base_trs = _mk_k8_traces("p1", ["1"] * 8) + _mk_k8_traces("p2", ["1"] * 8)

    # 1. Raw score missing ep1_prob (never 0.5 backfill) & raw out-of-range 1.25 (never clip01)
    raw_missing = [{"trace_key": t["trace_key"]} if i == 0 else {"trace_key": t["trace_key"], "ep1_prob": 0.8} for i, t in enumerate(base_trs)]
    s_miss, sk_miss, v_miss = load_raw_score_rows(raw_missing)
    assert any(v.code == "MISSING_SCORE_FIELD" for v in v_miss)
    with pytest.raises(IntegrityError) as ei_miss:
        assemble_trace_paths(probs, base_trs, s_miss, pre_violations=v_miss, skipped_score_keys=sk_miss)
    assert any(v.code == "MISSING_SCORE_FIELD" for v in ei_miss.value.violations)

    raw_clip = [{"trace_key": t["trace_key"], "ep1_prob": 1.25 if i == 0 else 0.8} for i, t in enumerate(base_trs)]
    s_clip, sk_clip, v_clip = load_raw_score_rows(raw_clip)
    assert any(v.code == "INVALID_SCORE" for v in v_clip)
    with pytest.raises(IntegrityError) as ei_clip:
        assemble_trace_paths(probs, base_trs, s_clip, pre_violations=v_clip, skipped_score_keys=sk_clip)
    assert any(v.code == "INVALID_SCORE" for v in ei_clip.value.violations)

    raw_dup_sc = [{"trace_key": t["trace_key"], "ep1_prob": 0.8} for t in base_trs] + [
        {"trace_key": base_trs[0]["trace_key"], "ep1_prob": 0.7}
    ]
    _, _, v_dupsc = load_raw_score_rows(raw_dup_sc)
    assert any(v.code == "DUPLICATE_SCORE_KEY" for v in v_dupsc)

    # skipped=True is permitted only when trace itself is skipped/truncated; forbidden on valid traces
    raw_skip_flag = [
        {"trace_key": t["trace_key"], "skipped": True} if i == 0 else {"trace_key": t["trace_key"], "ep1_prob": 0.8}
        for i, t in enumerate(base_trs)
    ]
    s_sk, sk_sk, v_sk = load_raw_score_rows(raw_skip_flag)
    assert not v_sk and base_trs[0]["trace_key"] in sk_sk
    with pytest.raises(IntegrityError) as ei_sk:
        assemble_trace_paths(probs, base_trs, s_sk, skipped_score_keys=sk_sk)
    assert any(v.code == "SCORE_SKIPPED_ON_VALID_TRACE" for v in ei_sk.value.violations)
    trunc_trs_ok = [dict(t) for t in base_trs]
    trunc_trs_ok[0]["is_length_truncated"] = True
    bun_sk_ok = assemble_trace_paths(probs, trunc_trs_ok, s_sk, skipped_score_keys=sk_sk)
    assert bun_sk_ok.stats["n_complete"] == 2 and bun_sk_ok.paths[0][0]["ep1_prob"] == 0.0

    valid_scores = {t["trace_key"]: 0.8 for t in base_trs}

    # 2. TRACE_GID_CONFLICT
    gid_bad_trs = [dict(t) for t in base_trs]
    gid_bad_trs[0]["question_group_id"] = "g_conflict"
    with pytest.raises(IntegrityError) as ei_gid:
        assemble_trace_paths(probs, gid_bad_trs, valid_scores)
    assert any(v.code == "TRACE_GID_CONFLICT" for v in ei_gid.value.violations)

    # 3. Same-field TRACE_SPLIT_CONFLICT vs Stage 2 cross-field compatibility
    p_same = [_mk_prob("p1", "gid:p1"), _mk_prob("p2", "gid:p2")]
    p_same[0]["split"] = "cal"
    p_same[1]["split"] = "eval"
    t_split_bad = [dict(t) for t in base_trs]
    for i, t in enumerate(t_split_bad):
        t["split"] = "eval" if i == 0 else ("cal" if t["problem_id"] == "p1" else "eval")
    with pytest.raises(IntegrityError) as ei_sp:
        assemble_trace_paths(p_same, t_split_bad, valid_scores, require_splits=True)
    assert any(v.code == "TRACE_SPLIT_CONFLICT" for v in ei_sp.value.violations)

    # Stage 2 cross-field: prob.stage2_split in {cal, eval}, trace.split is cohort name
    t_stage2_compat = [dict(t, split="Math_Omni_Disjoint") for t in base_trs]
    bun_s2 = assemble_trace_paths(probs, t_stage2_compat, valid_scores, require_splits=True)
    assert bun_s2.stats["n_complete"] == 2

    # 4. UNKNOWN_PROBLEM_TRACE
    unk_trs = list(base_trs) + [_mk_trace("p_unknown", "A", 0, "42")]
    with pytest.raises(IntegrityError) as ei_unk:
        assemble_trace_paths(probs, unk_trs, {**valid_scores, "A|p_unknown|0": 0.8})
    assert any(v.code == "UNKNOWN_PROBLEM_TRACE" for v in ei_unk.value.violations)

    # 5. EXTRA_SCORE_KEY (blocked by default, allowed + recorded when opt-in)
    with pytest.raises(IntegrityError) as ei_extra:
        assemble_trace_paths(probs, base_trs, {**valid_scores, "stale|extra|0": 0.5})
    assert any(v.code == "EXTRA_SCORE_KEY" for v in ei_extra.value.violations)
    bun_extra = assemble_trace_paths(probs, base_trs, {**valid_scores, "stale|extra|0": 0.5}, allow_extra_score_keys=True)
    assert bun_extra.stats["extra_score_keys_count"] == 1
    assert bun_extra.stats["extra_score_keys_allowed"] is True

    # 6. Duplicate expected_families=('A', 'A')
    with pytest.raises(IntegrityError) as ei_fam:
        assemble_trace_paths(probs, base_trs, valid_scores, expected_families=("A", "A"))
    assert any(v.code == "DUPLICATE_EXPECTED_FAMILY" for v in ei_fam.value.violations)

    # 7. Duplicate trace_key in lenient_frozen decrements n_complete & populates failure_ledger
    dup_lenient_trs = [dict(t) for t in base_trs]
    dup_lenient_trs[1]["trace_key"] = dup_lenient_trs[0]["trace_key"]
    lenient_dup = assemble_trace_paths(probs, dup_lenient_trs, valid_scores, mode="lenient_frozen")
    assert lenient_dup.stats["n_complete"] < 2
    assert any(v["code"] == "DUPLICATE_TRACE_KEY" for v in lenient_dup.failure_ledger)

    # 8. Asynchronous physical row order tolerated by default & flagged when strict-ordered
    p1_only = [_mk_prob("p1", "gid:p1")]
    p1_trs = _mk_k8_traces("p1", ["1"] * 8)
    p1_scores = {t["trace_key"]: 0.8 for t in p1_trs}
    reversed_trs = list(reversed(p1_trs))
    bun_async = assemble_trace_paths(p1_only, reversed_trs, p1_scores, k_max=8, mode="strict", het_interleave=True)
    assert bun_async.stats["n_physically_unordered_groups"] == 2
    assert [t["trace_key"] for t in bun_async.paths[0]] == [t["trace_key"] for t in p1_trs]
    with pytest.raises(IntegrityError) as ei_ord:
        assemble_trace_paths(p1_only, reversed_trs, p1_scores, k_max=8, mode="strict", het_interleave=True, require_physical_order=True)
    assert any(v.code == "OUT_OF_ORDER_PHYSICAL_ROWS" for v in ei_ord.value.violations)


# ---------------------------------------------------------------------------
# P0.2 Unified Causal Engine & OR-Merge Elimination Tests
# ---------------------------------------------------------------------------


def test_p02_or_merge_eliminated_and_conflict_audited() -> None:
    """Issue #85 repro: causal aggregation ignores truth labels; offline audit flags mixed clusters."""
    traces = [
        _mk_trace("m1", "A", 0, "42", correct=False),
        _mk_trace("m1", "B", 0, "42", correct=True),
    ]
    agg = aggregate_prefix_clusters_causal(traces, ["42", "42"], [0.95, 0.01], denom=2)
    assert "majority_correct" not in agg
    assert agg["leader"] == "42"
    assert agg["w1"] == pytest.approx(0.96)
    assert agg["support"] == pytest.approx(0.48)

    audit = audit_cluster_label_conflicts(traces, ["42", "42"])
    assert audit["n_conflicted_clusters"] == 1
    assert audit["conflicted_clusters"][0]["n_true"] == 1
    assert audit["conflicted_clusters"][0]["n_false"] == 1


def test_p02_offline_online_parity_suffix_and_label_invariance() -> None:
    """Offline replay and online simulation must agree bit-for-bit and ignore labels/suffixes."""
    rng = random.Random(20261215)
    ans_choices = ["42", r"\frac{84}{2}", "17", "99", None]

    for horizon, cps in ((8, (2, 4, 8)), (8, (2, 4, 6, 8))):
        for idx in range(30):
            seq = _mk_k8_traces(f"p{idx}", [rng.choice(ans_choices) for _ in range(horizon)])
            for t in seq:
                if rng.random() < 0.15:
                    t["is_length_truncated"] = True
                t["reference_answer"] = "42"
            ws = [0.0 if t["is_length_truncated"] else round(rng.random(), 4) for t in seq]

            # Suffix + ground-truth poison copy (same prefix up to k=2; mutated k>=2 and flipped truth labels)
            seq_mut = []
            ws_mut = list(ws)
            for j, t in enumerate(seq):
                tc = dict(t)
                tc["correct"] = not bool(tc["correct"])
                tc["reference_answer"] = "POISON_REF"
                if j >= 2:
                    tc["extracted_answer"] = "777"
                    tc["is_length_truncated"] = False
                    ws_mut[j] = 0.99
                seq_mut.append(tc)

            for pname in VALID_POLICY_NAMES:
                pol = PolicySpec(pname, cps, horizon, het_tier1_agree=True, shrink_m=1.0)
                cfg = DecisionConfig(tau=0.432137)
                for cmode in ("v2_online", "legacy"):
                    off = replay_path_offline(seq, ws, pol, cfg, cluster_mode=cmode)
                    w_map = {t["trace_key"]: w for t, w in zip(seq, ws, strict=True)}
                    onl = simulate_stream_online(
                        (t for t in seq),
                        lambda tr, _m=w_map: _m[tr["trace_key"]],
                        pol,
                        cfg,
                        cluster_mode=cmode,
                    )
                    assert off == onl

                    # Prefix decision at k=2 must be strictly invariant to truth labels and suffix
                    st_orig = build_prefix_state(seq[:2], ws[:2], horizon=horizon, cluster_mode=cmode)
                    st_mut = build_prefix_state(seq_mut[:2], ws_mut[:2], horizon=horizon, cluster_mode=cmode)
                    assert decide(st_orig, pol, cfg) == decide(st_mut, pol, cfg)


def test_p02_k2_heterogeneity_requires_distinct_nonempty_families() -> None:
    """Same-family or missing-family K=2 agreement must never trigger heterogeneous early accept."""
    pol_het = PolicySpec("P", (2, 4), 4, het_tier1_agree=True, shrink_m=1.0)
    pol_hom = PolicySpec("P", (2, 4), 4, het_tier1_agree=False, shrink_m=1.0)
    cfg = DecisionConfig(tau=0.5)

    # 1. Explicit duplicate family ('A', 'A')
    same_fam = [_mk_trace("p1", "A", 0, "42"), _mk_trace("p1", "A", 1, "42")]
    st_same = build_prefix_state(same_fam, [0.9, 0.9], horizon=4)
    assert st_same.family_tags == ("A", "A")
    assert st_same.k2_both_valid is True
    assert st_same.k2_same_answer is True
    assert st_same.k2_distinct_families is False
    assert st_same.k2_het_agree is False
    assert decide(st_same, pol_het, cfg).action == "continue"
    assert decide(st_same, pol_hom, cfg).action == "accept"

    # 2. Missing family identity must NOT synthesize ('slot0', 'slot1')
    no_fam = [
        {k: v for k, v in _mk_trace("p1", "A", 0, "42").items() if k != "side"},
        {k: v for k, v in _mk_trace("p1", "B", 0, "42").items() if k != "side"},
    ]
    st_missing = build_prefix_state(no_fam, [0.9, 0.9], horizon=4)
    assert st_missing.family_tags == ("", "")
    assert st_missing.k2_distinct_families is False
    assert st_missing.k2_het_agree is False
    assert decide(st_missing, pol_het, cfg).action == "continue"

    # 3. Genuine distinct families ('A', 'B')
    diff_fam = [_mk_trace("p1", "A", 0, "42"), _mk_trace("p1", "B", 0, "42")]
    st_het = build_prefix_state(diff_fam, [0.9, 0.9], horizon=4)
    assert st_het.family_tags == ("A", "B")
    assert st_het.k2_distinct_families is True
    assert st_het.k2_het_agree is True
    assert decide(st_het, pol_het, cfg).action == "accept"


# ---------------------------------------------------------------------------
# P0.4 Certification & Exhaustive Stopping Boundary Tests
# ---------------------------------------------------------------------------


def test_p04_shared_certification_empty_risk_and_boundary_cases() -> None:
    """Verify Fixed40 grid, empty-acceptance risk=None, tie-break, unseen cand, and threshold equality."""
    g8 = build_fixed40_grid(8, 1.0)
    g6 = build_fixed40_grid(6, 1.0)
    assert len(g8) == 40 and len(g6) == 40
    assert g8[-1] < 8.0 / 9.0

    empty_sum = summarize_selective_risk([False, False], [True, False])
    assert empty_sum["n_accepted"] == 0
    assert empty_sum["selective_risk"] is None

    hull = compute_monotone_upper_concave_hull([("A", 10.0, 0.0), ("B", 20.0, 0.5)], include_zero_abstain=True)
    assert hull[0] == ("ABSTAIN_0", 0.0, 0.0)

    # 1. Exact threshold equality w1/(k+m)==tau and w1/(k+m+1)==tau
    pol_p = PolicySpec("P", (2, 4), 4, het_tier1_agree=True, shrink_m=1.0)
    pol_s = PolicySpec("S", (2, 4), 4, het_tier1_agree=True, shrink_m=1.0)
    eq_seq = _mk_k8_traces("eq", ["42", "42", "99", "99"])[:4]
    st_eq = build_prefix_state(eq_seq[:2], [0.75, 0.75], horizon=4)  # w1=1.5, w2=0
    assert decide(st_eq, pol_p, DecisionConfig(tau=1.5 / 3.0)).exit_reason == "early_accept"
    assert decide(st_eq, pol_s, DecisionConfig(tau=1.5 / 4.0)).exit_reason == "early_accept"  # w1-w2=1.5 > 1 & 1.5/4 == tau

    # 2. Exact_Stop unseen candidate & tie-breaking boundaries
    pol_ex = PolicySpec("Exact_Stop", (2, 4), 4, het_tier1_agree=True, shrink_m=1.0)
    # w1=2.0 >= remaining=2 -> unseen cand at most 2.0, loses tie to earlier leader
    st_unseen_ok = build_prefix_state(eq_seq[:2], [1.0, 1.0], horizon=4)
    assert decide(st_unseen_ok, pol_ex, DecisionConfig(tau=2.0 / 5.0)).exit_reason == "early_accept"
    # w1=1.99 < remaining=2 -> unseen cand can overtake -> must continue
    st_unseen_risk = build_prefix_state(eq_seq[:2], [1.0, 0.99], horizon=4)
    assert decide(st_unseen_risk, pol_ex, DecisionConfig(tau=0.3)).action == "continue"

    # Earlier opponent vs later opponent tie: A=0.5, B=1.5 at k=3, H=4 (remaining=1)
    ab_seq = [_mk_trace("t", "A", 0, "A"), _mk_trace("t", "B", 0, "B"), _mk_trace("t", "A", 1, "B"), _mk_trace("t", "B", 1, "A")]
    pol_ex34 = PolicySpec("Exact_Stop", (3, 4), 4, het_tier1_agree=False, shrink_m=1.0)
    st_earlier_tie = build_prefix_state(ab_seq[:3], [0.5, 1.0, 0.5], horizon=4)  # A=0.5, B=1.5
    assert decide(st_earlier_tie, pol_ex34, DecisionConfig(tau=0.25)).action == "continue"

    # IEEE-754 float boundary: 0.7+0.7+0.7 (=2.0999999999999996) vs 0.1+1.0+1.0 (=2.1)
    fp_seq = _mk_k8_traces("fp", ["A", "A", "A", "B", "B", "B"])[:6]
    pol_ex46 = PolicySpec("Exact_Stop", (4, 6), 6, het_tier1_agree=True, shrink_m=1.0)
    out_fp = replay_path_offline(fp_seq, [0.7, 0.7, 0.7, 0.1, 1.0, 1.0], pol_ex46, DecisionConfig(tau=0.25))
    assert out_fp.canonical_answer == "B" and out_fp.k_used == 6


def test_p04_issue85_overlap_counterexample_and_500_path_sweep() -> None:
    """Verify Issue #85 overlap counterexample (0.65,0.65,0..0, tau=0.432137) and 500-path zero mismatch."""
    # Issue #85 explicit overlap counterexample
    seq_ce = _mk_k8_traces("ce", ["42", "42", None, None, None, None, None, None])
    ws_ce = [0.65, 0.65, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    cps8 = (2, 4, 6, 8)
    cfg_ce = DecisionConfig(tau=0.432137)

    out_p = replay_path_offline(seq_ce, ws_ce, PolicySpec("P", cps8, 8), cfg_ce)
    out_p_norej = replay_path_offline(seq_ce, ws_ce, PolicySpec("P_no_early_reject", cps8, 8), cfg_ce)
    out_rej = replay_path_offline(seq_ce, ws_ce, PolicySpec("Reject_Only", cps8, 8), cfg_ce)
    out_s = replay_path_offline(seq_ce, ws_ce, PolicySpec("S", cps8, 8), cfg_ce)

    assert out_p_norej.k_used == 2 and out_p_norej.accepted is True
    assert out_rej.k_used == 6 and out_rej.exit_reason == "early_reject"
    # Union savings = 6 (not 6 + 2 = 8)
    assert out_p.k_used == 2 and out_p.accepted is True
    # S cannot satisfy 1.30/(2+1+1)=0.325 >= 0.432137 at k=2, so it continues and early-rejects at k=6
    assert out_s.k_used == 6 and out_s.accepted is False and out_s.exit_reason == "early_reject"
    assert int(out_s.accepted) <= int(out_p.accepted)

    # 500+ synthetic adversarial/random paths across Fixed40 grids for H in {2,4,6,8}
    rng = random.Random(8504)
    for horizon, cps in ((8, (2, 4, 6, 8)), (6, (2, 4, 6)), (4, (2, 4)), (2, (1, 2))):
        taus = build_fixed40_grid(horizon, 1.0)
        n_paths = 160 if horizon in (8, 6) else 90
        pol_full = PolicySpec("Full", cps, horizon)
        pol_ex = PolicySpec("Exact_Stop", cps, horizon)
        pol_p = PolicySpec("P", cps, horizon)
        pol_pnr = PolicySpec("P_no_early_reject", cps, horizon)
        pol_s = PolicySpec("S", cps, horizon)

        seen_exit_reasons_ex: set[str] = set()
        seen_exit_reasons_s: set[str] = set()
        for p_idx in range(n_paths):
            if p_idx < 15:
                # High-consensus paths exercising early_accept on Exact_Stop and S
                ans_seq = ["42"] * horizon
                w_seq = [1.0 if j < horizon - 1 else rng.choice([0.0, 1.0]) for j in range(horizon)]
            else:
                ans_seq = [rng.choice(["42", "99", "7", None]) for _ in range(horizon)]
                w_seq = [
                    0.0 if a is None else round(rng.choice([0.0, 0.5, 0.9, 1.0, rng.random()]), 6)
                    for a in ans_seq
                ]
            seq = _mk_k8_traces(f"s_{horizon}_{p_idx}", ans_seq)[:horizon]
            for tau in taus[::4]:  # 10 grid points per path -> 5,000 (path, tau) pairs
                cfg = DecisionConfig(tau=tau)
                o_full = replay_path_offline(seq, w_seq, pol_full, cfg)
                o_ex = replay_path_offline(seq, w_seq, pol_ex, cfg)
                o_p = replay_path_offline(seq, w_seq, pol_p, cfg)
                o_pnr = replay_path_offline(seq, w_seq, pol_pnr, cfg)
                o_s = replay_path_offline(seq, w_seq, pol_s, cfg)

                seen_exit_reasons_ex.add(o_ex.exit_reason)
                seen_exit_reasons_s.add(o_s.exit_reason)
                assert (o_ex.accepted, o_ex.canonical_answer) == (o_full.accepted, o_full.canonical_answer)
                assert (o_ex.accepted and o_ex.canonical_answer == "42") == (
                    o_full.accepted and o_full.canonical_answer == "42"
                )
                assert (o_p.accepted, o_p.canonical_answer) == (o_pnr.accepted, o_pnr.canonical_answer)
                assert (o_p.accepted and o_p.canonical_answer == "42") == (
                    o_pnr.accepted and o_pnr.canonical_answer == "42"
                )
                assert int(o_s.accepted) <= int(o_p.accepted)
                assert o_s.k_used >= o_p.k_used
        assert {"early_accept", "early_reject", "terminal_accept", "terminal_abstain"}.issubset(seen_exit_reasons_ex)
        if horizon >= 4:
            assert {"early_accept", "early_reject", "terminal_accept", "terminal_abstain"}.issubset(seen_exit_reasons_s)


def test_p04_exhaustive_small_discrete_spaces() -> None:
    """Exhaustive Cartesian-product checks over discrete H=2 and H=4 trace spaces."""
    h2_choices = [("42", 0.0), ("42", 0.5), ("42", 1.0), ("99", 0.0), ("99", 0.5), ("99", 1.0), (None, 0.0)]
    h4_choices = [("42", 0.5), ("42", 1.0), ("99", 0.5), ("99", 1.0), (None, 0.0)]

    for horizon, cps, choices, tau_step in (
        (2, (1, 2), h2_choices, 4),
        (4, (2, 4), h4_choices, 7),
    ):
        taus = build_fixed40_grid(horizon, 1.0)[::tau_step]
        pol_full = PolicySpec("Full", cps, horizon)
        pol_ex = PolicySpec("Exact_Stop", cps, horizon)
        pol_p = PolicySpec("P", cps, horizon)
        pol_pnr = PolicySpec("P_no_early_reject", cps, horizon)
        pol_s = PolicySpec("S", cps, horizon)

        for idx, combo in enumerate(itertools.product(choices, repeat=horizon)):
            ans_seq = [a for a, _ in combo]
            w_seq = [w for _, w in combo]
            seq = _mk_k8_traces(f"exh_{horizon}_{idx}", ans_seq)[:horizon]
            for tau in taus:
                cfg = DecisionConfig(tau=tau)
                o_full = replay_path_offline(seq, w_seq, pol_full, cfg)
                o_ex = replay_path_offline(seq, w_seq, pol_ex, cfg)
                o_p = replay_path_offline(seq, w_seq, pol_p, cfg)
                o_pnr = replay_path_offline(seq, w_seq, pol_pnr, cfg)
                o_s = replay_path_offline(seq, w_seq, pol_s, cfg)

                res_full = (o_full.accepted, o_full.canonical_answer, o_full.accepted and o_full.canonical_answer == "42")
                res_ex = (o_ex.accepted, o_ex.canonical_answer, o_ex.accepted and o_ex.canonical_answer == "42")
                res_p = (o_p.accepted, o_p.canonical_answer, o_p.accepted and o_p.canonical_answer == "42")
                res_pnr = (o_pnr.accepted, o_pnr.canonical_answer, o_pnr.accepted and o_pnr.canonical_answer == "42")

                assert res_ex == res_full
                assert res_p == res_pnr
                assert int(o_s.accepted) <= int(o_p.accepted)
                assert o_s.k_used >= o_p.k_used


# ---------------------------------------------------------------------------
# P0.5 Billing Reconciliation & Retry Bounds Tests
# ---------------------------------------------------------------------------


def test_p05_billing_no_reasoning_double_count_and_retry_bounds() -> None:
    """Billing must not double-count reasoning_tokens and must bound missing retry waste cleanly."""
    cost_table = {
        "models_per_1m_tokens": {"GLM-5.3-Flash": {"input": 0.12, "output": 0.42}},
        "prm_gpu_usd_per_second": 0.80 / 3600.0,
    }
    tr_clean = _mk_trace("b1", "glm53", 0, "42", tok=1000)
    bd_clean = reconcile_trace_billing(tr_clean, "GLM-5.3-Flash", cost_table, prm_lat_ms=200.0, prm_truncated=False)
    assert not bd_clean.double_count_risk_flag
    assert not bd_clean.has_unrecorded_retry_waste
    assert bd_clean.in_tokens == 20 and bd_clean.out_tokens == 980  # NOT 980 + 960
    expected_gen = (20 * 0.12 + 980 * 0.42) / 1_000_000.0
    assert math.isclose(bd_clean.gen_usd, expected_gen, rel_tol=1e-12)
    assert bd_clean.gen_truncated is False and bd_clean.prm_truncated is False

    # Unrecorded retry trace
    tr_ret = _mk_trace("b1", "glm53", 1, "42", tok=1200)
    tr_ret["telemetry"] = {
        "total_attempts": 2,
        "failed_attempts": 1,
        "drop_retries": 1,
        "retry_waste_prompt_tokens": 0,
        "retry_waste_output_tokens": 0,
        "retry_waste_total_tokens": 0,
    }
    bd_ret = reconcile_trace_billing(tr_ret, "GLM-5.3-Flash", cost_table, concurrent_in_flight=True)
    assert bd_ret.has_unrecorded_retry_waste is True
    assert math.isclose(bd_ret.in_flight_concurrent_usd, bd_ret.total_usd, rel_tol=1e-12)

    bounds = compute_missing_retry_bounds(
        [tr_clean, tr_ret],
        cost_table,
        {tr_clean["trace_key"]: 200.0},
        lambda _: "GLM-5.3-Flash",
        prm_trunc_map={tr_clean["trace_key"]: True},
    )
    assert bounds["counts"]["n_unrecorded_retry_waste"] == 1
    assert bounds["counts"]["n_prm_truncated"] == 1
    tots = bounds["totals_usd"]
    assert tots["recorded_lower"] < tots["median_retry_mid"] <= tots["conservative_upper"]


def test_p05_billing_partial_token_split_and_arm_partitioned_retry() -> None:
    """Detect missing output token splits, unallocated retry totals, and verify 4-bucket conditional bounds."""
    cost_table = {
        "models_per_1m_tokens": {
            "GLM-5.3-Flash": {"input": 0.10, "output": 0.50},
            "MiniMax-M3.1-Flash": {"input": 0.20, "output": 1.00},
        },
        "prm_gpu_usd_per_second": 0.0,
    }

    # 1. Partial token split anomaly (output=100 != 0+90)
    tr_split_bad = _mk_trace("s1", "glm53", 0, "42", tok=120)
    tr_split_bad["prompt_tokens"] = 20
    tr_split_bad["output_tokens"] = 100
    tr_split_bad["reasoning_tokens"] = 0
    tr_split_bad["completion_tokens"] = 90
    bd_split = reconcile_trace_billing(tr_split_bad, "GLM-5.3-Flash", cost_table)
    assert bd_split.double_count_risk_flag is True

    # 2. Unallocated retry_waste_total_tokens > 0 with prompt=0 & output=0
    tr_unalloc = _mk_trace("s1", "glm53", 1, "42", tok=120)
    tr_unalloc["telemetry"] = {
        "total_attempts": 2,
        "failed_attempts": 1,
        "drop_retries": 0,
        "retry_waste_prompt_tokens": 0,
        "retry_waste_output_tokens": 0,
        "retry_waste_total_tokens": 200,
    }
    bd_unalloc = reconcile_trace_billing(tr_unalloc, "GLM-5.3-Flash", cost_table)
    assert bd_unalloc.unallocated_retry_waste_tokens == 200
    assert bd_unalloc.has_unrecorded_retry_waste is True

    # 3. 4-bucket conditional sensitivity analytic invariant check
    tr_pk = _mk_trace("a1", "glm53", 0, "42", tok=500, tk="pk")
    tr_p_only = _mk_trace("a1", "glm53", 1, "42", tok=500, tk="p_only")
    tr_k_only = _mk_trace("a1", "minimax", 0, "42", tok=500, tk="k_only")
    tr_neither = _mk_trace("a1", "minimax", 1, "42", tok=500, tk="neither")
    for tr in (tr_pk, tr_p_only, tr_k_only, tr_neither):
        tr["telemetry"] = {
            "total_attempts": 2,
            "failed_attempts": 1,
            "drop_retries": 0,
            "retry_waste_prompt_tokens": 0,
            "retry_waste_output_tokens": 0,
            "retry_waste_total_tokens": 0,
        }
    tr_base = _mk_trace("a1", "glm53", 2, "42", tok=500, tk="base")
    all_trs = [tr_pk, tr_p_only, tr_k_only, tr_neither, tr_base]
    m_fn = lambda tr: "GLM-5.3-Flash" if tr["side"] == "glm53" else "MiniMax-M3.1-Flash"
    res = compute_arm_partitioned_retry_sensitivity(
        all_trs,
        {"pk", "p_only", "base"},
        {"pk", "k_only", "base"},
        cost_table,
        {},
        m_fn,
        max_output_tokens=2000,
    )
    for bname in ("PK", "P_only", "K_only", "neither"):
        assert res["buckets"][bname]["n_traces"] == 1
        assert res["buckets"][bname]["extra_attempts"] == 1
    p0 = res["recorded_arm_a_usd"]
    k0 = res["recorded_arm_b_usd"]
    for sname, dkey in (("p90_per_model_cap", "p90_delta_usd"), ("protocol_max_output_stress", "cap_delta_usd")):
        q = res["buckets"]["PK"][dkey]
        dp = res["buckets"]["P_only"][dkey]
        dk = res["buckets"]["K_only"][dkey]
        exp_min = min((p0 + x) / (k0 + x + dk) for x in (0.0, q))
        exp_max = max((p0 + x + dp) / (k0 + x) for x in (0.0, q))
        assert math.isclose(res["conditional_scenarios"][sname]["min_rho"], exp_min, rel_tol=1e-5, abs_tol=1e-6)
        assert math.isclose(res["conditional_scenarios"][sname]["max_rho"], exp_max, rel_tol=1e-5, abs_tol=1e-6)

    res_larger_cap = compute_arm_partitioned_retry_sensitivity(
        all_trs,
        {"pk", "p_only", "base"},
        {"pk", "k_only", "base"},
        cost_table,
        {},
        m_fn,
        max_output_tokens=8000,
    )
    assert res_larger_cap["conditional_scenarios"]["p90_per_model_cap"] == res["conditional_scenarios"]["p90_per_model_cap"]
    assert res_larger_cap["buckets"]["P_only"]["cap_delta_usd"] > res["buckets"]["P_only"]["cap_delta_usd"]


def test_p03_adjudication_loader_validation(tmp_path: Path) -> None:
    """Validate CSV-to-pack matching, verdict presence, and bad-key consistency checks."""
    pack = [
        {
            "review_id": "BRV_0001",
            "problem": "P1",
            "reference_answer": "42",
            "candidate_items": [
                {"cand_id": "CAND_001", "extracted_answer": "42"},
                {"cand_id": "CAND_002", "extracted_answer": "43"},
            ],
        },
        {
            "review_id": "BRV_0002",
            "problem": "Missing chart",
            "reference_answer": "10",
            "candidate_items": [{"cand_id": "CAND_001", "extracted_answer": "N/A"}],
        },
    ]

    def _write_csv_file(name: str, rows: list[dict[str, str]]) -> Path:
        p = tmp_path / name
        cols = [
            "review_id",
            "cand_id",
            "problem",
            "reference_answer",
            "extracted_answer",
            "reviewer_a_verdict",
            "reviewer_b_verdict",
            "adjudicated_verdict",
            "adjudication_rule_id",
            "notes",
        ]
        with p.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
            w.writeheader()
            for r in rows:
                w.writerow({c: r.get(c, "") for c in cols})
        return p

    base_rows = [
        {
            "review_id": "BRV_0001",
            "cand_id": "CAND_001",
            "problem": "P1",
            "reference_answer": "42",
            "extracted_answer": "42",
            "reviewer_a_verdict": "CORRECT",
        },
        {
            "review_id": "BRV_0001",
            "cand_id": "CAND_002",
            "problem": "P1",
            "reference_answer": "42",
            "extracted_answer": "43",
            "reviewer_a_verdict": "INCORRECT",
        },
        {
            "review_id": "BRV_0002",
            "cand_id": "CAND_001",
            "problem": "Missing chart",
            "reference_answer": "10",
            "extracted_answer": "N/A",
            "reviewer_a_verdict": "BAD_KEY_OR_UNSOLVABLE",
        },
    ]
    valid_path = _write_csv_file("valid.csv", base_rows)
    loaded = validate_and_load_adjudicated_csv(valid_path, pack, single_reviewer_ok=True)
    assert [r["effective_verdict"] for r in loaded] == ["CORRECT", "INCORRECT", "BAD_KEY_OR_UNSOLVABLE"]

    # Missing verdict must raise
    missing_rows = [dict(r) for r in base_rows]
    missing_rows[1]["reviewer_a_verdict"] = ""
    with pytest.raises(ValueError, match="no verdict"):
        validate_and_load_adjudicated_csv(_write_csv_file("missing.csv", missing_rows), pack)

    # Mismatched extracted_answer must raise
    mismatch_rows = [dict(r) for r in base_rows]
    mismatch_rows[0]["extracted_answer"] = "999"
    with pytest.raises(ValueError, match="mismatch"):
        validate_and_load_adjudicated_csv(_write_csv_file("mismatch.csv", mismatch_rows), pack)

    # Mixing BAD_KEY_OR_UNSOLVABLE with CORRECT inside the same review_id must raise
    mixed_bad_rows = [dict(r) for r in base_rows]
    mixed_bad_rows[1]["reviewer_a_verdict"] = "BAD_KEY_OR_UNSOLVABLE"
    with pytest.raises(ValueError, match="Inconsistent verdicts"):
        validate_and_load_adjudicated_csv(_write_csv_file("mixed_bad.csv", mixed_bad_rows), pack)
