"""Hypothesis-discriminative probe schema, IG_decision scoring, and outcome mapping (Direction C)."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from typing import Any


def parse_hypothesis_probe_pool(text: str) -> dict[str, Any]:
    """Parse structured JSON pool with action-distinct hypotheses and read-only Python probes."""
    cleaned = text.strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.S)
    if not m:
        return {"hypotheses": [], "probes": [], "parse_ok": False}
    try:
        raw = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"hypotheses": [], "probes": [], "parse_ok": False}

    raw_hyps = raw.get("hypotheses") if isinstance(raw.get("hypotheses"), list) else []
    raw_probes = raw.get("probes") if isinstance(raw.get("probes"), list) else []

    # Merge hypotheses that map to the same next_action_family (protocol MSC0)
    merged_by_family: dict[str, dict[str, Any]] = {}
    id_remap: dict[str, str] = {}
    for idx, h in enumerate(raw_hyps[:4]):
        if not isinstance(h, dict):
            continue
        hid = str(h.get("id") or f"H{idx + 1}")
        fam = str(h.get("next_action_family") or f"family_{idx + 1}").strip().lower()
        claim = str(h.get("claim") or "").strip()
        w = float(h.get("prior_weight") or 1.0)
        if fam in merged_by_family:
            merged_by_family[fam]["prior_weight"] += max(0.01, w)
            id_remap[hid] = merged_by_family[fam]["id"]
        else:
            new_id = f"H{len(merged_by_family) + 1}"
            merged_by_family[fam] = {
                "id": new_id,
                "claim": claim,
                "next_action_family": fam,
                "prior_weight": max(0.01, w),
                "observable_implications": list(h.get("observable_implications") or [])[:3],
            }
            id_remap[hid] = new_id

    hyps = list(merged_by_family.values())
    w_sum = sum(h["prior_weight"] for h in hyps) or 1.0
    for h in hyps:
        h["prior_weight"] = round(h["prior_weight"] / w_sum, 4)

    probes: list[dict[str, Any]] = []
    for idx, p in enumerate(raw_probes[:4]):
        if not isinstance(p, dict):
            continue
        code = str(p.get("python_code") or p.get("code") or "").strip()
        if not code:
            continue
        raw_preds = p.get("predictions") if isinstance(p.get("predictions"), dict) else {}
        preds: dict[str, str] = {}
        for orig_h, bin_lbl in raw_preds.items():
            mapped = id_remap.get(str(orig_h))
            if mapped:
                preds[mapped] = str(bin_lbl).strip().lower()
        distinct_bins = {preds.get(h["id"], "unknown") for h in hyps}
        probes.append(
            {
                "probe_id": str(p.get("probe_id") or f"P{idx + 1}"),
                "description": str(p.get("description") or "")[:200],
                "python_code": code,
                "cost_estimate": max(0.5, float(p.get("cost_estimate") or 1.0)),
                "read_only": True,
                "outcome_bins": [str(b).strip().lower() for b in (p.get("outcome_bins") or ["a", "b", "unknown"])],
                "bin_keywords": p.get("bin_keywords") if isinstance(p.get("bin_keywords"), dict) else {},
                "predictions": preds,
                "is_discriminative": len(distinct_bins - {"unknown"}) >= 2,
                "greedy_relevance": float(p.get("relevance_score") or 0.5),
            }
        )

    return {
        "hypotheses": hyps,
        "probes": probes,
        "parse_ok": len(hyps) >= 2 and any(p["is_discriminative"] for p in probes),
    }


def _entropy_dist(probs: list[float]) -> float:
    ent = 0.0
    for p in probs:
        if p > 1e-12:
            ent -= p * math.log2(p)
    return ent


def compute_ig_decision(
    hypotheses: list[dict[str, Any]],
    probe: dict[str, Any],
    *,
    uniform_prior: bool = True,
    epsilon: float = 0.25,
) -> dict[str, float]:
    """Compute IG_decision(a) = H(D) - sum_o p(o|a) H(D|o,a) and cost-normalized score."""
    if not hypotheses:
        return {"ig_decision": 0.0, "ig_hypothesis": 0.0, "score": 0.0, "score_hyp_only": 0.0}
    n = len(hypotheses)
    priors = [1.0 / n] * n if uniform_prior else [float(h.get("prior_weight") or 1.0 / n) for h in hypotheses]
    p_sum = sum(priors) or 1.0
    priors = [p / p_sum for p in priors]

    fam_probs: dict[str, float] = defaultdict(float)
    for h, p in zip(hypotheses, priors):
        fam_probs[str(h["next_action_family"])] += p
    h_d = _entropy_dist(list(fam_probs.values()))
    h_h = _entropy_dist(priors)

    preds = probe.get("predictions") or {}
    by_outcome_h: dict[str, list[tuple[dict[str, Any], float]]] = defaultdict(list)
    for h, p in zip(hypotheses, priors):
        o = str(preds.get(h["id"], "unknown")).strip().lower()
        by_outcome_h[o].append((h, p))

    cond_h_d = 0.0
    cond_h_h = 0.0
    for _o, items in by_outcome_h.items():
        p_o = sum(p for _, p in items)
        if p_o <= 1e-12:
            continue
        post_h = [p / p_o for _, p in items]
        cond_h_h += p_o * _entropy_dist(post_h)
        post_fam: dict[str, float] = defaultdict(float)
        for h, p in items:
            post_fam[str(h["next_action_family"])] += p / p_o
        cond_h_d += p_o * _entropy_dist(list(post_fam.values()))

    ig_d = max(0.0, h_d - cond_h_d)
    ig_h = max(0.0, h_h - cond_h_h)
    cost = max(0.25, float(probe.get("cost_estimate") or 1.0))
    return {
        "ig_decision": round(ig_d, 6),
        "ig_hypothesis": round(ig_h, 6),
        "score": round(ig_d / (cost + epsilon), 6),
        "score_hyp_only": round(ig_h / (cost + epsilon), 6),
    }


def map_probe_output_to_bin(probe: dict[str, Any], output: str, ok: bool) -> str:
    """Deterministically map raw probe output to one of the pre-frozen outcome_bins."""
    low = (output or "").lower()
    bin_kw = probe.get("bin_keywords") or {}
    if isinstance(bin_kw, dict) and bin_kw:
        for bname, kws in bin_kw.items():
            if isinstance(kws, str):
                kws = [kws]
            if any(str(kw).lower() in low for kw in (kws or []) if str(kw).strip()):
                return str(bname).lower()
    m = re.search(r"bin\s*:\s*([a-z0-9_\-]+)", low)
    if m:
        cand = m.group(1).strip()
        if cand in (probe.get("outcome_bins") or []):
            return cand
    if not ok:
        for b in probe.get("outcome_bins") or []:
            if any(t in b for t in ("err", "fail", "exc", "false")):
                return b
    else:
        for b in probe.get("outcome_bins") or []:
            if any(t in b for t in ("ok", "pass", "true", "match")):
                return b
    return "unknown"
