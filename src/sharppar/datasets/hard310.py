"""Frozen 310-problem hard benchmark builder (BeyondAIME 100 + Omni-MATH>=6.0 150 + AIME 24/25 60)."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import pandas as pd

from ..track1 import (
    CandidateProblem,
    _stable_hash,
    is_sympy_auto_evaluable,
    load_competition_candidates,
    load_problem_split,
)
from .manifest import normalize_problem, problem_fingerprint


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def is_near_duplicate(norm_a: str, norm_b: str, threshold: float = 0.97) -> bool:
    """Detect exact or near-duplicate normalized problem texts deterministically."""
    if not norm_a or not norm_b:
        return False
    if norm_a == norm_b:
        return True
    lo, hi = (len(norm_a), len(norm_b)) if len(norm_a) <= len(norm_b) else (len(norm_b), len(norm_a))
    if lo / hi < threshold:
        return False
    return SequenceMatcher(None, norm_a, norm_b).ratio() >= threshold


def _matches_any(
    norm_text: str,
    fp: str,
    seen_fps: set[str],
    seen_norms: list[str],
    threshold: float,
) -> bool:
    if fp in seen_fps:
        return True
    return any(is_near_duplicate(norm_text, existing, threshold) for existing in seen_norms)


def _load_parquet_pool(
    path: Path,
    *,
    source: str,
    difficulty_tag: str,
    id_prefix: str,
) -> list[CandidateProblem]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required hard310 source parquet: {path}")
    df = pd.read_parquet(path)
    items: list[CandidateProblem] = []
    for idx, row in df.iterrows():
        prob = str(row["problem"]).strip()
        ans = str(row["answer"]).strip()
        if ans.isdigit():
            ans = str(int(ans))
        if not prob or not is_sympy_auto_evaluable(ans):
            raise ValueError(f"Non-evaluable or empty item in {path.name} at row {idx}")
        raw_id = str(row["id"]).strip() if "id" in df.columns and pd.notna(row["id"]) else f"{idx:03d}"
        pid = f"{id_prefix}__{raw_id}"
        qgid = f"{source}:{raw_id}" if "id" in df.columns else f"{source}:{problem_fingerprint(normalize_problem(prob))[:16]}"
        items.append(CandidateProblem(pid, source, difficulty_tag, qgid, prob, ans))
    return items


def build_hard310_split(
    repo_root: Path,
    output_dir: Path,
    *,
    seed: str = "track3-hard310-v1",
    omni_quota: int = 150,
    dedup_threshold: float = 0.97,
) -> dict[str, Any]:
    """Freeze strictly disjoint track3-hard310 with 0.97 cross-dataset deduplication."""
    repo_root = repo_root.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    forbidden_ids: set[str] = set()
    forbidden_qgids: set[str] = set()
    forbidden_fps: set[str] = set()
    forbidden_norms: list[str] = []
    excluded_sets: dict[str, int] = {}
    for rel in (
        "results/track2-frozen200/dataset",
        "data/track1-dev30",
        "data/track1-dev30-v2",
        "data/track3-pilot80",
    ):
        hist_dir = repo_root / rel
        if (hist_dir / "problems.jsonl").is_file():
            probs = load_problem_split(hist_dir)
            excluded_sets[rel] = len(probs)
            for p in probs:
                forbidden_ids.add(p.problem_id)
                forbidden_qgids.add(p.question_group_id)
                norm = normalize_problem(p.problem)
                fp = problem_fingerprint(norm)
                if fp not in forbidden_fps:
                    forbidden_fps.add(fp)
                    forbidden_norms.append(norm)

    sources_dir = repo_root / "data/track1-sources"
    ba_pool = _load_parquet_pool(
        sources_dir / "beyondaime.parquet",
        source="beyondaime",
        difficulty_tag="beyondaime",
        id_prefix="beyondaime",
    )
    aime24_pool = _load_parquet_pool(
        sources_dir / "aime2024.parquet",
        source="aime_2024",
        difficulty_tag="aime_2024",
        id_prefix="aime2024",
    )
    aime25_pool = _load_parquet_pool(
        sources_dir / "aime2025.parquet",
        source="aime_2025",
        difficulty_tag="aime_2025",
        id_prefix="aime2025",
    )
    omni_raw = load_competition_candidates(repo_root, math500_level=5, omnimath_min_difficulty=6.0)["omni_math"]
    omni_pool = sorted(omni_raw, key=lambda p: _stable_hash(seed, p.problem_id))

    selected: list[CandidateProblem] = []
    selected_fps: set[str] = set()
    selected_norms: list[str] = []
    selected_qgids: set[str] = set()
    dropped: dict[str, int] = {"historical_overlap": 0, "cross_source_near_dup": 0}

    def _try_add(p: CandidateProblem) -> bool:
        norm = normalize_problem(p.problem)
        fp = problem_fingerprint(norm)
        if p.problem_id in forbidden_ids or p.question_group_id in forbidden_qgids:
            dropped["historical_overlap"] += 1
            return False
        if _matches_any(norm, fp, forbidden_fps, forbidden_norms, dedup_threshold):
            dropped["historical_overlap"] += 1
            return False
        if p.question_group_id in selected_qgids or _matches_any(norm, fp, selected_fps, selected_norms, dedup_threshold):
            dropped["cross_source_near_dup"] += 1
            return False
        selected.append(p)
        selected_fps.add(fp)
        selected_norms.append(norm)
        selected_qgids.add(p.question_group_id)
        return True

    for pool_name, pool in (("beyondaime", ba_pool), ("aime_2024", aime24_pool), ("aime_2025", aime25_pool)):
        for p in pool:
            if not _try_add(p):
                raise RuntimeError(f"Mandatory fixed benchmark item dropped due to overlap/duplicate: {pool_name} {p.problem_id}")

    omni_added = 0
    for p in omni_pool:
        if omni_added >= omni_quota:
            break
        if _try_add(p):
            omni_added += 1
    if omni_added < omni_quota:
        raise RuntimeError(f"Insufficient disjoint Omni-MATH>=6.0 items after 0.97 dedup: {omni_added} < {omni_quota}")

    probs_path = output_dir / "problems.jsonl"
    ak_path = output_dir / "answer_key.jsonl"
    probs_path.write_text(
        "\n".join(json.dumps(p.public_dict(), ensure_ascii=False) for p in selected) + "\n",
        encoding="utf-8",
    )
    ak_path.write_text(
        "\n".join(json.dumps(p.answer_key_dict(), ensure_ascii=False) for p in selected) + "\n",
        encoding="utf-8",
    )

    prov_path = sources_dir / "aime_sources_provenance.json"
    aime_prov = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.is_file() else {}
    manifest = {
        "schema_version": "track3-hard310-v1",
        "seed": seed,
        "dedup_threshold": dedup_threshold,
        "n_problems": len(selected),
        "source_counts": dict(Counter(p.source for p in selected)),
        "excluded_sets": excluded_sets,
        "dropped_counts": dropped,
        "aime_provenance": aime_prov,
        "problems_sha256": _sha256_file(probs_path),
        "answer_key_sha256": _sha256_file(ak_path),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest
