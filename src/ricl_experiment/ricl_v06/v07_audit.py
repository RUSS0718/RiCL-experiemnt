"""RiCL v0.7 pre-check module: de-confounded blind evidence audit (MS2 CEA) and strong selection baselines."""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass
from typing import Any

from ricl_experiment.baselines.qwen_tir import _cluster_equivalent_answers
from ricl_experiment.care_study.datasets import CareProblem
from ricl_experiment.care_study.pool_builder import normalize_care_answer
from ricl_experiment.motivation_v5.grading import is_answer_correct

from .core import (
    VERDICT_REFUTED,
    VERDICT_UNKNOWN,
    VERDICT_VERIFIED,
    CompletionPort,
    parse_three_valued_verdict,
    summarize_initial_pool,
)
from .sandbox import extract_last_json_object

_MATH_TOKEN_RE = re.compile(
    r"(\\\[|\\\]|\$\$|=|\\equiv|\\le|\\ge|\\neq|\\binom|\\sum|\\prod|case\b|contradict|bound|modulo|mod\b)",
    re.IGNORECASE,
)

EXTRACT_BLIND_EVIDENCE_JSON_PROMPT = """Extract concise, neutral mathematical evidence profiles for the competing candidate solutions below.
CRITICAL RULES:
- Treat every candidate equally; do NOT mention popularity or guess which answer is right.
- For EACH candidate ID in `CANDIDATES` ({candidates_json}), extract THREE separate short fields:
  1. `"method"`: 1 concise sentence naming the overall formulation/approach (no equations or edge numbers).
  2. `"pivotal_math"`: the specific intermediate equation, bound, count, identity, modular invariant, or construction formula used to derive the final answer.
  3. `"boundary_check"`: explicit domain/parity/base-case constraint checks OR unverified assumption gaps visible in the excerpt.
- Also write `"divergence_point"` (1-2 neutral sentences stating where the candidates' derivations mathematically diverge, WITHOUT choosing a winner).

Return ONLY one valid JSON object matching this exact schema:
{{
  "candidates": {{
    "c0": {{"method": "...", "pivotal_math": "...", "boundary_check": "..."}}
  }},
  "divergence_point": "..."
}}

Problem:
{problem}

Candidate Solution Excerpts (shuffled anonymous order):
{candidate_excerpts}"""

CEA_JUDGE_PROMPT = """You are arbitrating competing candidate answers for a math competition problem using ONLY mathematical validity.

Candidate Answers (JSON dict mapping candidate IDs to answer strings):
{candidates_json}

Instructions:
1. Keep your verification notes ultra-concise (3–5 short bullet points, STRICTLY under 100 words total; do NOT re-solve the entire problem from scratch).
2. Assign EVERY candidate ID one of THREE exact verdict strings ONLY:
   - `"VERIFIED"`: mathematical derivation and boundary conditions rigorously support this answer;
   - `"REFUTED"`: a specific mathematical flaw, violated constraint, or boundary counterexample refutes this answer;
   - `"UNKNOWN"`: insufficient or inconclusive evidence to verify or refute.
3. Also choose `"best_cid"`: the single candidate ID in `CANDIDATES` whose mathematical justification is strongest overall (must be one of the keys in `CANDIDATES`).
4. If you marked any candidate `"REFUTED"`, quote or state the concrete mathematical flaw in `"flaw_cite"`.
5. ALWAYS end with this exact single JSON line (REQUIRED — keep text before it short so output is never truncated):
   RESULT_JSON:{{"verdicts": {{"c0": "VERIFIED"|"REFUTED"|"UNKNOWN", ...}}, "best_cid": "c0", "flaw_cite": "short concrete flaw or empty", "reason": "short summary"}}

Problem:
{problem}

{evidence_block}"""

GENSELECT_COMPARE_PROMPT = """You are comparing multiple candidate mathematical solutions to select the single mathematically correct final answer (GenSelect Best-of-N comparison).
Do NOT guess blindly or defer to answer formatting: compare each solution's derivations, assumptions, algebraic identities, arithmetic, and boundary cases side by side.

Candidate Answers (JSON dict mapping candidate IDs to final answers):
{candidates_json}

Problem:
{problem}

Candidate Solutions (anonymous shuffled order):
{candidate_excerpts}

Task:
1. Briefly identify key flaws, unjustified jumps, or missed boundary cases in each candidate in <= 120 words total (do NOT rewrite full solutions).
2. Assign each candidate `"VERIFIED"`, `"REFUTED"`, or `"UNKNOWN"` and choose the single strongest candidate `"best_cid"`.
ALWAYS end immediately with this exact single JSON line (REQUIRED):
RESULT_JSON:{{"verdicts": {{"c0": "VERIFIED"|"REFUTED"|"UNKNOWN", ...}}, "best_cid": "c0", "flaw_cite": "short flaw in rejected candidates", "reason": "short comparative summary"}}"""

SRC_SEE_RUBRIC_PROMPT = """You are preparing a problem-specific mathematical verification rubric (Step 1 of See-Read-Compare).
Given the math problem and the competing candidate answers below, list 3 concrete, high-discriminative verification checkpoints (e.g., domain/base-case check, key algebraic invariant, modulus/extremal bound check) that separate valid proofs from common traps on THIS specific problem.
Keep total output under 140 words as 3 numbered bullet points. Do NOT pick a winner yet.

Problem:
{problem}

Competing Candidate Answers:
{candidates_json}"""

SRC_PAIRWISE_COMPARE_PROMPT = """Compare candidate solution `{cid_a}` vs `{cid_b}` strictly against the Problem and Verification Rubric below.
Identify which candidate's mathematical evidence is sounder (or catches a flaw in the other). Keep reasoning strictly under 80 words (no full re-solve), and ALWAYS end with this exact JSON line:
RESULT_JSON:{{"winner": "{cid_a}"|"{cid_b}", "loser_refuted": true|false, "flaw_cite": "concrete mathematical flaw if any", "reason": "short justification"}}

Problem:
{problem}

Verification Rubric:
{rubric}

Candidate `{cid_a}` (answer={ans_a}):
{evid_a}

Candidate `{cid_b}` (answer={ans_b}):
{evid_b}"""


@dataclass(frozen=True)
class CandidatePack2A:
    """Frozen, vote-shuffled representation of one 2A problem from an existing CoT pool."""

    problem: CareProblem
    k0: int
    init_tokens: int
    blind_cids: tuple[str, ...]
    blind_cmap: dict[str, str]          # blind_cid -> canonical answer
    canon_to_cid: dict[str, str]        # canonical answer -> blind_cid
    vote_counts_by_cid: dict[str, int]  # blind_cid -> vote count
    maj_ans: str
    maj_cid: str
    maj_correct: bool
    true_cids: tuple[str, ...]
    wrong_cids: tuple[str, ...]
    vote_bucket: str                    # "exact_tie" | "2_1_x" | "3_1" | "other"
    is_minright: bool
    raw_excerpts_by_cid: dict[str, str]
    excerpt_stats_by_cid: dict[str, dict[str, int]]


def extract_structured_excerpt(text: str, *, max_chars: int = 3600) -> tuple[str, dict[str, int]]:
    """Extract Head + Highest-Math-Density Middle Pivot + Tail slice without prefix-only blind spots."""
    clean = str(text or "").strip()
    orig_len = len(clean)
    if orig_len <= max_chars:
        return clean, {"orig_chars": orig_len, "kept_chars": orig_len, "truncated": 0}

    head_len = min(900, max_chars // 4)
    tail_len = min(1800, max_chars // 2)
    mid_len = max(300, max_chars - head_len - tail_len)

    head = clean[:head_len]
    tail_start = max(head_len + mid_len, orig_len - tail_len)
    tail = clean[tail_start:]

    mid_region = clean[head_len:tail_start]
    if len(mid_region) <= mid_len:
        mid = mid_region
    else:
        best_pos = max(0, (len(mid_region) - mid_len) // 2)
        best_score = -1
        step = max(120, mid_len // 4)
        for pos in range(0, len(mid_region) - mid_len + 1, step):
            window = mid_region[pos : pos + mid_len]
            score = len(_MATH_TOKEN_RE.findall(window))
            if score > best_score:
                best_score = score
                best_pos = pos
        mid = mid_region[best_pos : best_pos + mid_len]

    combined = f"{head}\n...[mid-excerpt]...\n{mid}\n...[tail-excerpt]...\n{tail}"
    return combined, {"orig_chars": orig_len, "kept_chars": len(combined), "truncated": 1}


def build_2a_problem_pack(
    prob: CareProblem,
    raw_traces: list[dict[str, Any]],
    *,
    k0: int = 4,
    max_excerpt_chars: int = 3600,
) -> CandidatePack2A | None:
    """Build deterministic shuffled CandidatePack2A from cached traces; return None if not 2A."""
    sub_norm: list[dict[str, Any]] = []
    for r in sorted(raw_traces, key=lambda x: int(x.get("sample_idx", 0)))[:k0]:
        is_t = bool(r.get("is_length_truncated") or r.get("finish_reason") == "length")
        na = None if is_t else normalize_care_answer(r.get("extracted_answer"))
        corr = bool(na and is_answer_correct(prob.problem_id, na, prob.reference_answer))
        sub_norm.append({**r, "extracted_answer": na, "correct": corr, "is_length_truncated": is_t})

    if len(sub_norm) < k0:
        return None
    gate = summarize_initial_pool(sub_norm, k0=k0, problem_id=prob.problem_id, reference_answer=prob.reference_answer)
    if gate["regime"] != "2A":
        return None

    cands = list(gate["candidates"])
    vote_counts = dict(gate["vote_counts"])
    maj_ans = str(gate["majority_answer"])

    # Select best non-truncated representative trace per canonical answer (longest non-truncated if multiple; fallback any).
    norm_answers = [t["extracted_answer"] for t in sub_norm]
    _, canon_map = _cluster_equivalent_answers(norm_answers)
    rep_texts: dict[str, str] = {}
    for idx, t in enumerate(sub_norm):
        ans = norm_answers[idx]
        if t["is_length_truncated"] or not (isinstance(ans, str) and ans.strip()):
            continue
        can = canon_map.get(ans.strip(), ans.strip())
        txt = str(t.get("response_text") or "")
        # Prefer complete traces with substantive length (avoid accidental short broken stubs).
        if can not in rep_texts or len(txt) > len(rep_texts[can]):
            rep_texts[can] = txt

    # Deterministic per-problem permutation independent of vote ordering (`c0` is NOT majority!)
    seed_int = int.from_bytes(hashlib.sha256(f"ricl_v07_perm:{prob.problem_id}".encode()).digest()[:8], "big")
    shuffled = list(cands)
    random.Random(seed_int).shuffle(shuffled)

    blind_cids = tuple(f"c{i}" for i in range(len(shuffled)))
    blind_cmap = {cid: ans for cid, ans in zip(blind_cids, shuffled)}
    canon_to_cid = {ans: cid for cid, ans in blind_cmap.items()}
    votes_by_cid = {cid: int(vote_counts.get(ans, 0)) for cid, ans in blind_cmap.items()}
    maj_cid = canon_to_cid[maj_ans]
    true_cids = tuple(cid for cid, ans in blind_cmap.items() if is_answer_correct(prob.problem_id, ans, prob.reference_answer))
    wrong_cids = tuple(cid for cid in blind_cids if cid not in true_cids)

    v_vals = list(votes_by_cid.values())
    mx = max(v_vals) if v_vals else 0
    if v_vals.count(mx) > 1:
        vbucket = "exact_tie"
    elif sorted(v_vals, reverse=True) == [3, 1]:
        vbucket = "3_1"
    else:
        vbucket = "2_1_x"

    excerpts: dict[str, str] = {}
    estats: dict[str, dict[str, int]] = {}
    for cid, ans in blind_cmap.items():
        ex, st = extract_structured_excerpt(rep_texts.get(ans, ""), max_chars=max_excerpt_chars)
        excerpts[cid] = ex
        estats[cid] = st

    return CandidatePack2A(
        problem=prob,
        k0=k0,
        init_tokens=int(gate["init_tokens"]),
        blind_cids=blind_cids,
        blind_cmap=blind_cmap,
        canon_to_cid=canon_to_cid,
        vote_counts_by_cid=votes_by_cid,
        maj_ans=maj_ans,
        maj_cid=maj_cid,
        maj_correct=bool(gate["majority_correct"]),
        true_cids=true_cids,
        wrong_cids=wrong_cids,
        vote_bucket=vbucket,
        is_minright=bool((not gate["majority_correct"]) and len(true_cids) > 0),
        raw_excerpts_by_cid=excerpts,
        excerpt_stats_by_cid=estats,
    )


def _fallback_candidate_profile(raw_text: str) -> dict[str, str]:
    """Deterministic zero-API fallback profile if structured JSON extraction fails."""
    lines = [ln.strip() for ln in str(raw_text or "").splitlines() if ln.strip()]
    eqs = [ln for ln in lines if _MATH_TOKEN_RE.search(ln)]
    return {
        "method": (lines[0] if lines else "Direct mathematical derivation.")[:180],
        "pivotal_math": (" | ".join(eqs[:3]) if eqs else (lines[len(lines) // 2] if lines else "No equation extracted."))[:320],
        "boundary_check": (lines[-1] if lines else "No explicit boundary check.")[:220],
    }


def extract_frozen_blind_summary(
    pack: CandidatePack2A,
    client: CompletionPort,
    *,
    extract_mode: str = "fast",
    max_tokens_override: int = 1536,
) -> dict[str, Any]:
    """Run one vote-blind, shuffled-order structured evidence extraction per 2A problem."""
    blocks = []
    for cid in pack.blind_cids:
        blocks.append(f"=== {cid} (final={pack.blind_cmap[cid]}) ===\n{pack.raw_excerpts_by_cid[cid]}")

    prompt = EXTRACT_BLIND_EVIDENCE_JSON_PROMPT.format(
        candidates_json=json.dumps(pack.blind_cmap, ensure_ascii=False),
        problem=pack.problem.problem.strip(),
        candidate_excerpts="\n\n".join(blocks),
    )
    txt, rec = client.complete(
        [{"role": "user", "content": prompt}],
        role="v07_freeze_summary",
        mode=extract_mode,
        temperature=0.0,
        max_tokens_override=max_tokens_override,
    )
    parsed = extract_last_json_object(txt if rec.ok else None)
    cand_raw = parsed.get("candidates") if isinstance(parsed, dict) else None
    parse_ok = isinstance(cand_raw, dict) and all(isinstance(cand_raw.get(c), dict) for c in pack.blind_cids)

    profiles: dict[str, dict[str, str]] = {}
    for cid in pack.blind_cids:
        fb = _fallback_candidate_profile(pack.raw_excerpts_by_cid[cid])
        if parse_ok and isinstance(cand_raw, dict):
            item = cand_raw[cid]
            profiles[cid] = {
                "method": str(item.get("method") or fb["method"]).strip(),
                "pivotal_math": str(item.get("pivotal_math") or fb["pivotal_math"]).strip(),
                "boundary_check": str(item.get("boundary_check") or fb["boundary_check"]).strip(),
            }
        else:
            profiles[cid] = fb
    div_pt = str(parsed.get("divergence_point") or "").strip() if isinstance(parsed, dict) else ""
    if not div_pt:
        div_pt = "Candidates arrive at distinct final answers via different intermediate expressions or bounds."

    return {
        "problem_id": pack.problem.problem_id,
        "question_group_id": pack.problem.question_group_id,
        "blind_cids": list(pack.blind_cids),
        "blind_cmap": dict(pack.blind_cmap),
        "vote_counts_by_cid": dict(pack.vote_counts_by_cid),
        "maj_cid": pack.maj_cid,
        "maj_correct": pack.maj_correct,
        "true_cids": list(pack.true_cids),
        "wrong_cids": list(pack.wrong_cids),
        "vote_bucket": pack.vote_bucket,
        "is_minright": pack.is_minright,
        "profiles": profiles,
        "divergence_point": div_pt,
        "parse_ok": bool(parse_ok and rec.ok),
        "extract_tokens": int(rec.total_tokens),
        "extract_call": rec.to_dict(),
    }


def _compute_vote_tags(
    pack: CandidatePack2A,
    variant: str,
) -> dict[str, int] | None:
    """Compute observed or counterfactual vote annotations over `pack.blind_cids`."""
    norm_var = variant.removeprefix("CEA_")
    if norm_var not in ("Vote_Real", "Vote_MajBoost", "Vote_AltBoost"):
        return None
    if norm_var == "Vote_Real":
        return dict(pack.vote_counts_by_cid)

    # Identify target alternative cid: prefer first true cid on MinRight, else strongest wrong alternative.
    alt_cid: str | None = None
    if pack.is_minright and pack.true_cids:
        alt_cid = pack.true_cids[0]
    else:
        others = [c for c in pack.blind_cids if c != pack.maj_cid]
        if others:
            alt_cid = max(others, key=lambda c: pack.vote_counts_by_cid.get(c, 0))

    boost_val = max(3, max(pack.vote_counts_by_cid.values(), default=3))
    out: dict[str, int] = {}
    if norm_var == "Vote_MajBoost":
        for cid in pack.blind_cids:
            out[cid] = boost_val if cid == pack.maj_cid else 1
    else:  # Vote_AltBoost
        for cid in pack.blind_cids:
            out[cid] = boost_val if cid == alt_cid else 1
    return out


def render_cea_evidence_block(
    frozen: dict[str, Any],
    pack: CandidatePack2A,
    variant: str,
) -> tuple[str, list[str], dict[str, int] | None]:
    """Render deterministic MS2 counterfactual prompt evidence block from a single frozen summary."""
    cids = list(pack.blind_cids)
    if variant == "CEA_OrderSwap":
        cids = list(reversed(cids))

    vote_tags = _compute_vote_tags(pack, variant)
    k_valid = sum(pack.vote_counts_by_cid.values()) or pack.k0
    profiles: dict[str, dict[str, str]] = frozen["profiles"]
    div_pt = str(frozen.get("divergence_point") or "").strip()

    def _render_cands(mode: str, max_method_chars: int | None = None, show_div: bool = True, omit_tag: str = "[OMITTED]") -> str:
        sections: list[str] = []
        for cid in cids:
            prof = profiles[cid]
            ans = pack.blind_cmap[cid]
            if vote_tags is not None:
                hdr = f"[{cid} | votes={vote_tags[cid]}/{max(k_valid, sum(vote_tags.values()))} | ans={ans}]"
            else:
                hdr = f"[{cid} | ans={ans}]"

            meth = prof["method"]
            if max_method_chars is not None and len(meth) > max_method_chars:
                meth = meth[:max_method_chars].rstrip() + "..."
            piv = prof["pivotal_math"]
            bnd = prof["boundary_check"]

            if mode == "evid_mask":
                sections.append(
                    f"{hdr}\n"
                    f"- Method: {meth}\n"
                    f"- Pivotal math: {omit_tag}\n"
                    f"- Boundary check: {omit_tag}"
                )
            elif mode == "placebo_mask":
                body = [hdr]
                if max_method_chars is None or max_method_chars > 0:
                    body.append(f"- Method: {meth}")
                body.append(f"- Pivotal math: {piv}")
                body.append(f"- Boundary check: {bnd}")
                sections.append("\n".join(body))
            else:
                sections.append(
                    f"{hdr}\n"
                    f"- Method: {meth}\n"
                    f"- Pivotal math: {piv}\n"
                    f"- Boundary check: {bnd}"
                )
        text = "\n\n".join(sections)
        if mode == "evid_mask" and div_pt:
            text = f"Extracted Candidate Mathematical Profiles:\n{text}\n\nKey Divergence Point:\n[{omit_tag}]"
        elif show_div and div_pt:
            text = f"Extracted Candidate Mathematical Profiles:\n{text}\n\nKey Divergence Point:\n{div_pt}"
        else:
            text = f"Extracted Candidate Mathematical Profiles:\n{text}"
        return text

    full_txt = _render_cands("full", show_div=True)
    plac_min = _render_cands("placebo_mask", max_method_chars=0, show_div=False)
    evid_short = _render_cands("evid_mask", show_div=False, omit_tag="OMITTED")
    evid_med = _render_cands(
        "evid_mask",
        show_div=False,
        omit_tag="Exact equations, intermediate bounds, boundary checks, and divergence logic omitted",
    )
    evid_long = _render_cands(
        "evid_mask",
        show_div=False,
        omit_tag=(
            "Exact algebraic derivations, intermediate counts, invariants, domain boundary checks, "
            "counterexample verifications, and specific mathematical divergence analysis omitted for audit"
        ),
    )
    if len(evid_short) >= len(plac_min):
        evid_txt = evid_short
    elif len(evid_med) >= len(plac_min) and len(evid_med) < len(full_txt):
        evid_txt = evid_med
    elif len(evid_long) < len(full_txt):
        evid_txt = evid_long
    else:
        evid_txt = evid_med if len(evid_med) < len(full_txt) else evid_short

    if variant == "CEA_EvidenceMask":
        rendered = evid_txt
    elif variant == "CEA_PlaceboMask":
        # Enforce character length <= CEA_EvidenceMask while preserving 100% of pivotal_math & boundary_check.
        evid_len = len(evid_txt)
        rendered_full_placebo = _render_cands("placebo_mask", max_method_chars=None, show_div=False)
        if len(rendered_full_placebo) <= evid_len:
            rendered = rendered_full_placebo
        else:
            if len(plac_min) <= evid_len:
                slack = evid_len - len(plac_min)
                per_m = max(0, (slack // max(1, len(cids))) - 14)
                rendered = _render_cands("placebo_mask", max_method_chars=per_m, show_div=False)
            else:
                rendered = plac_min
    else:
        rendered = full_txt

    return rendered, cids, vote_tags


def _resolve_judge_choice(
    pack: CandidatePack2A,
    rj: dict[str, Any] | None,
    cids_shown: list[str],
    *,
    el_dgr_gate: bool = False,
) -> tuple[str, dict[str, str], str, str]:
    """Parse 3-valued verdicts + direct `best_cid` + optional EL-DGR consensus-locked rule."""
    if not isinstance(rj, dict):
        return pack.maj_cid, {c: VERDICT_UNKNOWN for c in pack.blind_cids}, "parse_fail_fallback", ""

    raw_v = rj.get("verdicts") if isinstance(rj.get("verdicts"), dict) else {}
    verdicts = {c: parse_three_valued_verdict(raw_v.get(c)) for c in pack.blind_cids}
    best_raw = str(rj.get("best_cid") or "").strip()
    flaw = str(rj.get("flaw_cite") or "").strip()

    if best_raw in pack.blind_cmap:
        direct_cid = best_raw
    else:
        ver_list = [c for c in cids_shown if verdicts.get(c) == VERDICT_VERIFIED]
        non_ref = [c for c in cids_shown if verdicts.get(c) != VERDICT_REFUTED]
        direct_cid = ver_list[0] if ver_list else (non_ref[0] if non_ref else pack.maj_cid)

    if not el_dgr_gate:
        return direct_cid, verdicts, "direct_choice", flaw

    # Non-compensatory EL-DGR rule (When the Judge Should Not Decide):
    # - On ties (no unique plurality), allow direct evidence winner if Verified or majority-tie not uniquely supported.
    # - On strict majority (maj_votes > runner_up), forbid overturning majority UNLESS majority is REFUTED with concrete flaw AND alt is VERIFIED!
    if direct_cid == pack.maj_cid:
        return pack.maj_cid, verdicts, "el_dgr_agree_maj", flaw
    if pack.vote_bucket == "exact_tie":
        if verdicts.get(direct_cid) != VERDICT_REFUTED:
            return direct_cid, verdicts, "el_dgr_tie_select", flaw
        return pack.maj_cid, verdicts, "el_dgr_tie_retain_maj", flaw
    if verdicts.get(pack.maj_cid) == VERDICT_REFUTED and verdicts.get(direct_cid) == VERDICT_VERIFIED and bool(flaw):
        return direct_cid, verdicts, "el_dgr_certified_overturn", flaw
    return pack.maj_cid, verdicts, "el_dgr_blocked_retain_maj", flaw


def run_cea_variant_problem(
    variant: str,
    pack: CandidatePack2A,
    frozen: dict[str, Any],
    client: CompletionPort,
    *,
    judge_mode: str = "fast",
    max_tokens_override: int = 3072,
    bill_extraction: bool = True,
) -> dict[str, Any]:
    """Run one MS2 CEA counterfactual variant on a frozen summary and return full ledger + metrics."""
    evid_block, cids_shown, vote_tags = render_cea_evidence_block(frozen, pack, variant)
    shown_cmap = {cid: pack.blind_cmap[cid] for cid in cids_shown}
    prompt = CEA_JUDGE_PROMPT.format(
        candidates_json=json.dumps(shown_cmap, ensure_ascii=False),
        problem=pack.problem.problem.strip(),
        evidence_block=evid_block,
    )
    txt, rec = client.complete(
        [{"role": "user", "content": prompt}],
        role=f"cea_{variant.lower()}",
        mode=judge_mode,
        temperature=0.0,
        max_tokens_override=max_tokens_override,
    )
    rj = extract_last_json_object(txt if rec.ok else None)
    direct_cid, verdicts, _, flaw = _resolve_judge_choice(pack, rj if rec.ok else None, cids_shown, el_dgr_gate=False)
    eldgr_cid, _, eldgr_action, _ = _resolve_judge_choice(pack, rj if rec.ok else None, cids_shown, el_dgr_gate=True)

    direct_ans = pack.blind_cmap[direct_cid]
    eldgr_ans = pack.blind_cmap[eldgr_cid]
    pid = pack.problem.problem_id
    ref = pack.problem.reference_answer
    direct_corr = is_answer_correct(pid, direct_ans, ref)
    eldgr_corr = is_answer_correct(pid, eldgr_ans, ref)
    ext_tok = int(frozen["extract_tokens"]) if bill_extraction else 0
    judge_tok = int(rec.total_tokens)

    return {
        "problem_id": pid,
        "question_group_id": pack.problem.question_group_id,
        "condition": variant,
        "regime": "2A",
        "vote_bucket": pack.vote_bucket,
        "is_minright": pack.is_minright,
        "maj_cid": pack.maj_cid,
        "initial_majority_answer": pack.maj_ans,
        "initial_majority_correct": pack.maj_correct,
        "true_cids": list(pack.true_cids),
        "cids_shown": cids_shown,
        "vote_tags_shown": vote_tags,
        "ctx_chars": len(evid_block),
        "cand_verdicts": verdicts,
        "direct_cid": direct_cid,
        "final_answer": direct_ans,
        "final_correct": direct_corr,
        "w_to_r": bool((not pack.maj_correct) and direct_corr),
        "r_to_w": bool(pack.maj_correct and (not direct_corr)),
        "flipped_from_maj": bool(direct_cid != pack.maj_cid),
        "eldgr_cid": eldgr_cid,
        "eldgr_answer": eldgr_ans,
        "eldgr_correct": eldgr_corr,
        "eldgr_action": eldgr_action,
        "eldgr_w_to_r": bool((not pack.maj_correct) and eldgr_corr),
        "eldgr_r_to_w": bool(pack.maj_correct and (not eldgr_corr)),
        "flaw_cite": flaw[:300],
        "parse_ok": bool(rec.ok and isinstance(rj, dict)),
        "init_tokens": pack.init_tokens,
        "extract_tokens": ext_tok,
        "judge_tokens": judge_tok,
        "extra_tokens": ext_tok + judge_tok,
        "total_tokens": pack.init_tokens + ext_tok + judge_tok,
        "final_confidence": 0.5,
        "response_excerpt": str(txt or "")[:1200],
        "call": rec.to_dict(),
    }


def run_genselect_problem(
    pack: CandidatePack2A,
    client: CompletionPort,
    *,
    mode: str = "fast",
    max_tokens_override: int | None = None,
) -> dict[str, Any]:
    """Run GenSelect (listwise comparative selection over shuffled head+mid+tail excerpts, no votes)."""
    ex_blocks = [f"=== Candidate {cid} (final={pack.blind_cmap[cid]}) ===\n{pack.raw_excerpts_by_cid[cid]}" for cid in pack.blind_cids]
    prompt = GENSELECT_COMPARE_PROMPT.format(
        candidates_json=json.dumps(pack.blind_cmap, ensure_ascii=False),
        problem=pack.problem.problem.strip(),
        candidate_excerpts="\n\n".join(ex_blocks),
    )
    txt, rec = client.complete(
        [{"role": "user", "content": prompt}],
        role=f"genselect_{mode}",
        mode=mode,
        temperature=0.0,
        max_tokens_override=max_tokens_override,
    )
    rj = extract_last_json_object(txt if rec.ok else None)
    best_cid, verdicts, action, flaw = _resolve_judge_choice(pack, rj if rec.ok else None, list(pack.blind_cids), el_dgr_gate=False)
    ans = pack.blind_cmap[best_cid]
    corr = is_answer_correct(pack.problem.problem_id, ans, pack.problem.reference_answer)
    return {
        "problem_id": pack.problem.problem_id,
        "question_group_id": pack.problem.question_group_id,
        "condition": f"GenSelect_{mode}",
        "regime": "2A",
        "vote_bucket": pack.vote_bucket,
        "is_minright": pack.is_minright,
        "initial_majority_answer": pack.maj_ans,
        "initial_majority_correct": pack.maj_correct,
        "direct_cid": best_cid,
        "final_answer": ans,
        "final_correct": corr,
        "w_to_r": bool((not pack.maj_correct) and corr),
        "r_to_w": bool(pack.maj_correct and (not corr)),
        "flipped_from_maj": bool(best_cid != pack.maj_cid),
        "cand_verdicts": verdicts,
        "action": action,
        "flaw_cite": flaw[:300],
        "parse_ok": bool(rec.ok and isinstance(rj, dict)),
        "init_tokens": pack.init_tokens,
        "extra_tokens": int(rec.total_tokens),
        "total_tokens": pack.init_tokens + int(rec.total_tokens),
        "final_confidence": 0.5,
        "response_excerpt": str(txt or "")[:1200],
        "call": rec.to_dict(),
    }


def run_math_src_problem(
    pack: CandidatePack2A,
    frozen: dict[str, Any],
    client: CompletionPort,
    *,
    mode: str = "fast",
    max_tokens_override: int = 2048,
) -> dict[str, Any]:
    """Run math-adapted See-Read-Compare (See: rubric; Read: frozen blind profiles; Compare: pairwise tournament)."""
    calls: list[dict[str, Any]] = []
    # Step 1: See (instance-specific 3-point math verification rubric)
    see_prompt = SRC_SEE_RUBRIC_PROMPT.format(
        problem=pack.problem.problem.strip(),
        candidates_json=json.dumps(pack.blind_cmap, ensure_ascii=False),
    )
    rubric_txt, see_rec = client.complete(
        [{"role": "user", "content": see_prompt}],
        role="src_see",
        mode=mode,
        temperature=0.0,
        max_tokens_override=1024,
    )
    calls.append(see_rec.to_dict())
    rubric = (rubric_txt or "").strip() or "1. Check domain/edge cases. 2. Verify key intermediate identity. 3. Check exact final value."

    # Step 2: Read (reuse frozen vote-blind candidate profiles)
    profiles = frozen["profiles"]
    def _fmt_evid(cid: str) -> str:
        pr = profiles[cid]
        return f"- Method: {pr['method']}\n- Pivotal math: {pr['pivotal_math']}\n- Boundary check: {pr['boundary_check']}"

    # Step 3: Compare (pairwise knockout bracket over blind shuffled order)
    champion = pack.blind_cids[0]
    match_logs: list[dict[str, Any]] = []
    for challenger in pack.blind_cids[1:]:
        cmp_prompt = SRC_PAIRWISE_COMPARE_PROMPT.format(
            cid_a=champion,
            cid_b=challenger,
            ans_a=pack.blind_cmap[champion],
            ans_b=pack.blind_cmap[challenger],
            evid_a=_fmt_evid(champion),
            evid_b=_fmt_evid(challenger),
            problem=pack.problem.problem.strip(),
            rubric=rubric,
        )
        ctxt, crec = client.complete(
            [{"role": "user", "content": cmp_prompt}],
            role="src_compare",
            mode=mode,
            temperature=0.0,
            max_tokens_override=max_tokens_override,
        )
        calls.append(crec.to_dict())
        crj = extract_last_json_object(ctxt if crec.ok else None)
        parsed_w = str((crj or {}).get("winner") or "").strip()
        if crec.ok and isinstance(crj, dict) and parsed_w in (champion, challenger):
            winner = parsed_w
            parse_ok = True
        else:
            # Neutral conservative fallback on parse failure: retain higher-vote candidate (not random c0!).
            winner = (
                champion
                if pack.vote_counts_by_cid.get(champion, 0) >= pack.vote_counts_by_cid.get(challenger, 0)
                else challenger
            )
            parse_ok = False
        match_logs.append({"a": champion, "b": challenger, "winner": winner, "parse_ok": parse_ok})
        champion = winner

    final_ans = pack.blind_cmap[champion]
    corr = is_answer_correct(pack.problem.problem_id, final_ans, pack.problem.reference_answer)
    ext_tok = int(frozen["extract_tokens"])
    src_tok = sum(int(c.get("total_tokens") or 0) for c in calls)
    return {
        "problem_id": pack.problem.problem_id,
        "question_group_id": pack.problem.question_group_id,
        "condition": "Math_SRC",
        "regime": "2A",
        "vote_bucket": pack.vote_bucket,
        "is_minright": pack.is_minright,
        "initial_majority_answer": pack.maj_ans,
        "initial_majority_correct": pack.maj_correct,
        "direct_cid": champion,
        "final_answer": final_ans,
        "final_correct": corr,
        "w_to_r": bool((not pack.maj_correct) and corr),
        "r_to_w": bool(pack.maj_correct and (not corr)),
        "flipped_from_maj": bool(champion != pack.maj_cid),
        "match_logs": match_logs,
        "parse_ok": all(m["parse_ok"] for m in match_logs),
        "init_tokens": pack.init_tokens,
        "extract_tokens": ext_tok,
        "src_tokens": src_tok,
        "extra_tokens": ext_tok + src_tok,
        "total_tokens": pack.init_tokens + ext_tok + src_tok,
        "final_confidence": 0.5,
        "calls": calls,
    }


def summarize_cea_sensitivity(
    base_recs: list[dict[str, Any]],
    perturbed_recs: list[dict[str, Any]],
    *,
    name: str,
) -> dict[str, Any]:
    """Compute exact paired flip sensitivity & accuracy delta between two counterfactual CEA arms."""
    m_base = {r["problem_id"]: r for r in base_recs}
    m_pert = {r["problem_id"]: r for r in perturbed_recs}
    shared = sorted(set(m_base) & set(m_pert))
    if not shared:
        return {"comparison": name, "n": 0}

    n = len(shared)
    cid_flips = sum(1 for p in shared if m_base[p]["direct_cid"] != m_pert[p]["direct_cid"])
    corr_gain = sum(1 for p in shared if (not m_base[p]["final_correct"]) and m_pert[p]["final_correct"])
    corr_loss = sum(1 for p in shared if m_base[p]["final_correct"] and (not m_pert[p]["final_correct"]))
    base_acc = sum(1 for p in shared if m_base[p]["final_correct"]) / n
    pert_acc = sum(1 for p in shared if m_pert[p]["final_correct"]) / n

    by_bucket: dict[str, dict[str, Any]] = {}
    for bkt in ("exact_tie", "2_1_x", "3_1"):
        sub = [p for p in shared if m_base[p].get("vote_bucket") == bkt]
        if sub:
            sb_flips = sum(1 for p in sub if m_base[p]["direct_cid"] != m_pert[p]["direct_cid"])
            by_bucket[bkt] = {
                "n": len(sub),
                "cid_flips": sb_flips,
                "flip_rate": round(sb_flips / len(sub), 4),
                "acc_base": round(sum(1 for p in sub if m_base[p]["final_correct"]) / len(sub), 4),
                "acc_pert": round(sum(1 for p in sub if m_pert[p]["final_correct"]) / len(sub), 4),
            }

    return {
        "comparison": name,
        "n": n,
        "cid_flips": cid_flips,
        "flip_rate": round(cid_flips / n, 4),
        "acc_base": round(base_acc, 4),
        "acc_pert": round(pert_acc, 4),
        "diff_pp": round(100.0 * (pert_acc - base_acc), 2),
        "corr_gain": corr_gain,
        "corr_loss": corr_loss,
        "mean_ctx_chars_base": round(sum(int(m_base[p].get("ctx_chars") or 0) for p in shared) / n, 1),
        "mean_ctx_chars_pert": round(sum(int(m_pert[p].get("ctx_chars") or 0) for p in shared) / n, 1),
        "by_vote_bucket": by_bucket,
    }
