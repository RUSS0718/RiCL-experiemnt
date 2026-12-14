"""WP-17 Stage 2 / T9 Independent Dataset Builder & Dedup Verification.

Refuses to build target datasets until ``wp17_t5_protocol_lock.json`` exists.
Produces strictly deduplicated, disjoint datasets across:
  1) ``Math_Omni_Disjoint`` (500 Omni-MATH problems across difficulty bands, 250 cal / 250 eval)
  2) ``Homogeneous_Qwen35_35B`` (200 disjoint Omni-MATH problems, 100 cal / 100 eval)
  3) ``CrossModel_GLM53_MiniMaxM31`` (200 disjoint Omni-MATH problems, 100 cal / 100 eval)
  4) ``Open_MultiHop_QA_Hotpot`` (200 non-binary HotpotQA distractor validation items, 100 cal / 100 eval)
  5) ``Science_MCQ_MMLU_Pro`` (200 STEM MMLU-Pro 10-choice items disjoint from GPQA, 100 cal / 100 eval)
All saved with immutable SHA-256 manifests & deterministic 50/50 cal/eval split assignment.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import collections
import hashlib
import json
import random
import re
import string
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ricl_experiment.datasets.manifest import normalize_problem, problem_fingerprint
from ricl_experiment.evaluation.answer import extract_final_answer
from scripts.wp17_common import (
    OMNI_SNAPSHOT_PATH,
    WP17_OUT_ROOT,
    load_all_diagnostic_cohorts,
    load_jsonl,
    write_jsonl,
)

LOCK_PATH = WP17_OUT_ROOT / "wp17_t5_protocol_lock.json"
STAGE2_DATA_DIR = WP17_OUT_ROOT / "stage2_datasets"

ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
PUNCT_TBL = str.maketrans("", "", string.punctuation)


def normalize_open_qa_slug(text: str | None) -> str | None:
    """Deterministically normalize short open-QA answers for Lemma-1 exact clustering & EM grading."""
    if text is None:
        return None
    s = str(text).strip()
    if not s:
        return None
    # Unwrap simple \text{...}
    m = re.fullmatch(r"\\text\s*\{(.+)\}", s, flags=re.DOTALL)
    if m:
        s = m.group(1).strip()
    s = s.lower()
    s = s.translate(PUNCT_TBL)
    s = ARTICLES_RE.sub(" ", s)
    tokens = [tok for tok in s.split() if tok]
    if not tokens:
        return None
    return "_".join(tokens)


def extract_mcq_letter(response_text: str | None, *, valid_letters: str = "ABCDEFGHIJ") -> str | None:
    """Deterministically extract final single MCQ choice letter from response."""
    raw = extract_final_answer(response_text) or ""
    raw_u = raw.strip()
    m = re.match(rf"^(?:\\text\s*\{{)?\s*\(?([{valid_letters}])\)?\s*\}}?\.?$", raw_u, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m2 = re.search(rf"\b([{valid_letters}])\b", raw_u, flags=re.IGNORECASE)
    if m2:
        return m2.group(1).upper()
    if response_text:
        m3 = re.search(rf"(?im)(?:final\s+answer|answer)\s*(?:is|:)\s*\(?([{valid_letters}])\)?\b", response_text)
        if m3:
            return m3.group(1).upper()
    return None


def extract_open_qa_answer(response_text: str | None) -> tuple[str | None, str | None]:
    """Extract raw and Lemma-1 canonical normalized slug from an Open QA trace."""
    raw = extract_final_answer(response_text)
    if not raw and response_text:
        m = list(re.finditer(r"(?im)\b(?:final\s+answer|answer)\s*(?:is|:)\s*(.+?)\.?$", response_text))
        if m:
            raw = m[-1].group(1).strip()
        else:
            last_line = next((ln.strip() for ln in reversed(response_text.splitlines()) if ln.strip()), "")
            if len(last_line) <= 80:
                raw = last_line
    slug = normalize_open_qa_slug(raw)
    return raw, slug


def grade_task_answer(task_type: str, extracted_raw: str | None, reference_answer: str, response_text: str | None = None) -> tuple[str | None, bool]:
    """Return ``(canonical_extracted, is_correct)`` deterministically per trace."""
    if task_type == "science_mcq":
        cand = extract_mcq_letter(response_text if response_text is not None else extracted_raw)
        if cand is None and extracted_raw:
            cand = extract_mcq_letter(extracted_raw)
        ref = str(reference_answer).strip().upper()
        return cand, bool(cand is not None and cand == ref)

    if task_type == "open_qa":
        raw_use = response_text if response_text is not None else extracted_raw
        _, slug = extract_open_qa_answer(raw_use)
        if slug is None and extracted_raw:
            slug = normalize_open_qa_slug(extracted_raw)
        ref_slug = normalize_open_qa_slug(reference_answer)
        return slug, bool(slug is not None and ref_slug is not None and slug == ref_slug)

    # Default math grading
    from ricl_experiment.motivation_v5.grading import is_answer_correct

    ans = extracted_raw if extracted_raw is not None else extract_final_answer(response_text)
    if ans is None:
        return None, False
    return ans, bool(is_answer_correct(ans, reference_answer))


def _load_existing_blocklist() -> tuple[set[str], set[str]]:
    """Collect ALL fingerprints & question_group_ids from Round 1 1,109 diagnostic cohorts."""
    cohorts = load_all_diagnostic_cohorts()
    used_gids: set[str] = set()
    used_fps: set[str] = set()
    for ds in cohorts.values():
        for pid in ds.get("pids", []):
            rows = ds.get("fam_a", {}).get(pid, [])
            if rows and rows[0].get("question_group_id"):
                used_gids.add(str(rows[0]["question_group_id"]))

    from scripts.run_pact_wp16_suite import _load_problem_texts_and_fps

    text_map, fps_by_cohort, _text_sources = _load_problem_texts_and_fps()
    for txt in text_map.values():
        used_fps.add(problem_fingerprint(normalize_problem(txt)))
    for cmap in fps_by_cohort.values():
        used_fps.update(cmap.values())
    return used_fps, used_gids


def _assign_cal_eval_split(problems: list[dict[str, Any]], *, n_cal: int, seed_tag: str) -> None:
    """Deterministically assign ``cal`` / ``eval`` partition without touching target outcomes."""
    ordered = sorted(problems, key=lambda r: hashlib.sha256(f"{r['question_group_id']}|{seed_tag}".encode()).hexdigest())
    cal_set = {r["problem_id"] for r in ordered[:n_cal]}
    for r in problems:
        r["stage2_split"] = "cal" if r["problem_id"] in cal_set else "eval"


def _build_omni_math_disjoint_sets(
    used_fps: set[str],
    used_gids: set[str],
    sizes: tuple[tuple[str, int, int], ...],
) -> dict[str, list[dict[str, Any]]]:
    """Stratified disjoint draw from local Omni-MATH snapshot across requested pools."""
    snap = json.loads(OMNI_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    recs = snap.get("records", [])
    bad_ans = ("yes", "no", "true", "false", "proven", "none", "impossible", "n/a", "inf", "infinity")

    by_band: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    seen_fps = set(used_fps)
    seen_gids = set(used_gids)

    for rec in recs:
        q = str(rec.get("problem") or "").strip()
        ans = str(rec.get("answer") if rec.get("answer") is not None else "").strip()
        gid = str(rec.get("question_group_id") or "").strip()
        if not q or not ans or len(ans) > 25:
            continue
        alow = ans.lower()
        if alow in bad_ans or re.search(r"\b(yes|no|true|false|proven|none|impossible)\b", alow):
            continue
        if not any(ch.isdigit() for ch in ans):
            continue
        qlow = q.lower()
        if any(tok in qlow[:120] for tok in ("prove", "show that")):
            continue
        if any(tok in qlow for tok in ("\\includegraphics", "http://", "https://", "<img")):
            continue
        fp = problem_fingerprint(normalize_problem(q))
        if fp in seen_fps or (gid and gid in seen_gids):
            continue
        seen_fps.add(fp)
        if gid:
            seen_gids.add(gid)

        diff = rec.get("difficulty")
        dval = float(diff) if diff is not None else 5.0
        band = "<4.5" if dval < 4.5 else ("4.5-5.5" if dval < 5.5 else ("5.5-6.5" if dval < 6.5 else ">=6.5"))
        by_band[band].append(
            {
                "problem_id": f"s2_omni_{len(seen_fps):05d}",
                "question_group_id": gid or fp[:16],
                "source": f"omni_{band}",
                "difficulty_tag": band,
                "difficulty": dval,
                "task_type": "math",
                "problem": q,
                "reference_answer": ans,
                "fingerprint": fp,
            }
        )

    rng = random.Random(20261212)
    bands = ["<4.5", "4.5-5.5", "5.5-6.5", ">=6.5"]
    for b in bands:
        rng.shuffle(by_band[b])

    # Target proportional band shares roughly matching 35% <4.5, 40% 4.5-5.5, 12% 5.5-6.5, 13% >=6.5
    band_weights = {"<4.5": 0.35, "4.5-5.5": 0.40, "5.5-6.5": 0.12, ">=6.5": 0.13}
    cursors = {b: 0 for b in bands}
    out: dict[str, list[dict[str, Any]]] = {}

    for ds_name, n_total, n_cal in sizes:
        items: list[dict[str, Any]] = []
        # Deterministic stratified draw
        local_cnt = {b: 0 for b in bands}
        while len(items) < n_total:
            avail = [b for b in bands if cursors[b] < len(by_band[b])]
            if not avail:
                raise RuntimeError(f"Ran out of Omni-MATH disjoint items building {ds_name} at {len(items)}/{n_total}")
            pick_b = max(avail, key=lambda b: band_weights[b] * (len(items) + 1) - local_cnt[b])
            row = dict(by_band[pick_b][cursors[pick_b]])
            row["problem_id"] = f"{ds_name}__{len(items):04d}"
            cursors[pick_b] += 1
            local_cnt[pick_b] += 1
            items.append(row)
        _assign_cal_eval_split(items, n_cal=n_cal, seed_tag=ds_name)
        out[ds_name] = items

    return out


def _draw_additional_omni_math(
    used_fps: set[str],
    used_gids: set[str],
    *,
    ds_name: str,
    n_add: int,
    start_idx: int,
) -> list[dict[str, Any]]:
    """Draw ``n_add`` extra stratified disjoint Omni-MATH problems without disturbing frozen items."""
    snap = json.loads(OMNI_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    recs = snap.get("records", [])
    bad_ans = ("yes", "no", "true", "false", "proven", "none", "impossible", "n/a", "inf", "infinity")
    by_band: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    seen_fps = set(used_fps)
    seen_gids = set(used_gids)

    for rec in recs:
        q = str(rec.get("problem") or "").strip()
        ans = str(rec.get("answer") if rec.get("answer") is not None else "").strip()
        gid = str(rec.get("question_group_id") or "").strip()
        if not q or not ans or len(ans) > 25:
            continue
        alow = ans.lower()
        if alow in bad_ans or re.search(r"\b(yes|no|true|false|proven|none|impossible)\b", alow):
            continue
        if not any(ch.isdigit() for ch in ans):
            continue
        qlow = q.lower()
        if any(tok in qlow[:120] for tok in ("prove", "show that")):
            continue
        if any(tok in qlow for tok in ("\\includegraphics", "http://", "https://", "<img")):
            continue
        fp = problem_fingerprint(normalize_problem(q))
        if fp in seen_fps or (gid and gid in seen_gids):
            continue
        seen_fps.add(fp)
        if gid:
            seen_gids.add(gid)
        diff = rec.get("difficulty")
        dval = float(diff) if diff is not None else 5.0
        band = "<4.5" if dval < 4.5 else ("4.5-5.5" if dval < 5.5 else ("5.5-6.5" if dval < 6.5 else ">=6.5"))
        by_band[band].append(
            {
                "problem_id": "",
                "question_group_id": gid or fp[:16],
                "source": f"omni_{band}",
                "difficulty_tag": band,
                "difficulty": dval,
                "task_type": "math",
                "problem": q,
                "reference_answer": ans,
                "fingerprint": fp,
            }
        )

    rng = random.Random(20261213 + start_idx)
    bands = ["<4.5", "4.5-5.5", "5.5-6.5", ">=6.5"]
    for b in bands:
        rng.shuffle(by_band[b])
    band_weights = {"<4.5": 0.35, "4.5-5.5": 0.40, "5.5-6.5": 0.12, ">=6.5": 0.13}
    cursors = {b: 0 for b in bands}
    local_cnt = {b: 0 for b in bands}
    items: list[dict[str, Any]] = []
    while len(items) < n_add:
        avail = [b for b in bands if cursors[b] < len(by_band[b])]
        if not avail:
            raise RuntimeError(f"Ran out of extra Omni-MATH items at {len(items)}/{n_add}")
        pick_b = max(avail, key=lambda b: band_weights[b] * (len(items) + 1) - local_cnt[b])
        row = dict(by_band[pick_b][cursors[pick_b]])
        row["problem_id"] = f"{ds_name}__{start_idx + len(items):04d}"
        cursors[pick_b] += 1
        local_cnt[pick_b] += 1
        items.append(row)
    return items


def _format_hotpot_prompt(question: str, context: dict[str, Any]) -> str:
    """Format multi-hop reading comprehension question + its 10 candidate passages."""
    titles = context.get("title", [])
    sents = context.get("sentences", [])
    passages = []
    for i, (t, sl) in enumerate(zip(titles, sents, strict=True), start=1):
        body = " ".join(str(x).strip() for x in sl if str(x).strip())
        passages.append(f"[{i}] {t}: {body}")
    ctx_str = "\n".join(passages)
    return (
        "Answer the multi-hop question below using ONLY the provided passages.\n"
        "Show concise step-by-step reasoning across the relevant passages, and put your exact short answer "
        "(an entity name, date, title, or number — keep it brief) inside \\boxed{...} at the end.\n\n"
        f"Passages:\n{ctx_str}\n\n"
        f"Question: {question}"
    )


def _format_mmlu_pro_prompt(question: str, options: list[str]) -> str:
    """Format 10-option MMLU-Pro STEM MCQ prompt."""
    letters = "ABCDEFGHIJ"
    opt_lines = [f"({letters[i]}) {opt}" for i, opt in enumerate(options[: len(letters)])]
    return (
        "Solve the multiple-choice science/engineering problem step by step.\n"
        "At the end, state the single final option letter (A-J) inside \\boxed{X}.\n\n"
        f"Question:\n{question}\n\n"
        "Options:\n" + "\n".join(opt_lines)
    )


def _build_hotpotqa_set(used_fps: set[str], n_total: int, n_cal: int) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation", streaming=True)
    candidates: list[dict[str, Any]] = []
    seen = set(used_fps)
    for rec in ds:
        ans = str(rec.get("answer") or "").strip()
        q = str(rec.get("question") or "").strip()
        if not ans or not q or len(ans) > 40:
            continue
        if ans.lower() in ("yes", "no", "true", "false"):
            continue
        slug = normalize_open_qa_slug(ans)
        if not slug or len(slug) > 36:
            continue
        lvl = str(rec.get("level") or "medium")
        if lvl not in ("hard", "medium"):
            continue
        prompt = _format_hotpot_prompt(q, rec["context"])
        fp = problem_fingerprint(normalize_problem(q))
        if fp in seen:
            continue
        seen.add(fp)
        candidates.append(
            {
                "problem_id": f"s2_hotpot_{len(candidates):04d}",
                "question_group_id": str(rec.get("id") or fp[:16]),
                "source": f"hotpot_{rec.get('type', 'bridge')}_{lvl}",
                "difficulty_tag": lvl,
                "task_type": "open_qa",
                "raw_question": q,
                "problem": prompt,
                "reference_answer": ans,
                "reference_slug": slug,
                "fingerprint": fp,
            }
        )
        if len(candidates) >= max(800, n_total * 3):
            break

    rng = random.Random(20261213)
    rng.shuffle(candidates)
    chosen = candidates[:n_total]
    for idx, row in enumerate(chosen):
        row["problem_id"] = f"Open_MultiHop_QA_Hotpot__{idx:04d}"
    _assign_cal_eval_split(chosen, n_cal=n_cal, seed_tag="Open_MultiHop_QA_Hotpot")
    return chosen


def _build_mmlu_pro_stem_set(used_fps: set[str], n_total: int, n_cal: int) -> list[dict[str, Any]]:
    from datasets import load_dataset

    stem_cats = {"physics", "chemistry", "biology", "engineering", "computer science", "math"}
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    by_cat: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    seen = set(used_fps)
    for rec in ds:
        cat = str(rec.get("category") or "").strip().lower()
        if cat not in stem_cats:
            continue
        q = str(rec.get("question") or "").strip()
        opts = list(rec.get("options") or [])
        ans = str(rec.get("answer") or "").strip().upper()
        if not q or len(opts) < 8 or ans not in "ABCDEFGHIJ":
            continue
        fp = problem_fingerprint(normalize_problem(q))
        if fp in seen:
            continue
        seen.add(fp)
        prompt = _format_mmlu_pro_prompt(q, opts)
        by_cat[cat].append(
            {
                "problem_id": "",
                "question_group_id": f"mmlupro_{rec.get('question_id', fp[:12])}",
                "source": f"mmlupro_{cat.replace(' ', '_')}",
                "difficulty_tag": cat,
                "task_type": "science_mcq",
                "n_options": len(opts),
                "raw_question": q,
                "problem": prompt,
                "reference_answer": ans,
                "fingerprint": fp,
            }
        )

    rng = random.Random(20261214)
    cats = sorted(by_cat.keys())
    for c in cats:
        rng.shuffle(by_cat[c])
    chosen: list[dict[str, Any]] = []
    cursors = {c: 0 for c in cats}
    while len(chosen) < n_total:
        progressed = False
        for c in cats:
            if cursors[c] < len(by_cat[c]) and len(chosen) < n_total:
                row = dict(by_cat[c][cursors[c]])
                row["problem_id"] = f"Science_MCQ_MMLU_Pro__{len(chosen):04d}"
                cursors[c] += 1
                chosen.append(row)
                progressed = True
        if not progressed:
            break
    if len(chosen) < n_total:
        raise RuntimeError(f"Only collected {len(chosen)}/{n_total} MMLU-Pro STEM items")
    _assign_cal_eval_split(chosen, n_cal=n_cal, seed_tag="Science_MCQ_MMLU_Pro")
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description="Build strictly locked Stage 2 / T9 datasets.")
    parser.add_argument("--expand-batch5-only", action="store_true", help="Surgically expand Math_Omni_Disjoint keeping all other cohorts frozen.")
    parser.add_argument("--trim-batch5-to-lock", action="store_true", help="Surgically trim Math_Omni_Disjoint & k32 to current T5 lock keeping other 4 cohorts frozen.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not LOCK_PATH.is_file():
        raise PermissionError(f"Stage 2 datasets CANNOT be built before T5 lock exists: {LOCK_PATH}")
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    t9_ds_cfg = lock["t9_confirmatory_protocol"]["datasets"]

    used_fps, used_gids = _load_existing_blocklist()
    print(f"[wp17-s2-data] Loaded Round-1 blocklist: fps={len(used_fps)}, gids={len(used_gids)}", flush=True)
    if args.dry_run:
        print("[wp17-s2-data] DRY RUN OK: T5 lock verified present.", flush=True)
        return

    STAGE2_DATA_DIR.mkdir(parents=True, exist_ok=True)
    man_path = STAGE2_DATA_DIR / "stage2_datasets_manifest.json"

    if args.expand_batch5_only:
        if not man_path.is_file():
            raise FileNotFoundError(f"Cannot --expand-batch5-only without existing manifest: {man_path}")
        trace_check = WP17_OUT_ROOT / "stage2_traces" / "Math_Omni_Disjoint" / "traces_k8.jsonl"
        if trace_check.is_file() and trace_check.stat().st_size > 0:
            raise PermissionError(f"Refusing to expand Math_Omni_Disjoint after traces exist: {trace_check}")

        manifest = json.loads(man_path.read_text(encoding="utf-8"))
        # Blocklist all existing Stage-2 cohorts + existing Math_Omni_Disjoint rows
        block_fps = set(used_fps)
        block_gids = set(used_gids)
        for ds_name, cfg in manifest["datasets"].items():
            for pr in load_jsonl(Path(cfg["problems_path"])):
                if pr.get("fingerprint"):
                    block_fps.add(str(pr["fingerprint"]))
                if pr.get("question_group_id"):
                    block_gids.add(str(pr["question_group_id"]))

        m_cfg = t9_ds_cfg["Math_Omni_Disjoint"]
        target_total = int(m_cfg["total"])
        target_cal = int(m_cfg["n_cal"])

        m_dir = STAGE2_DATA_DIR / "Math_Omni_Disjoint"
        old_probs = load_jsonl(m_dir / "problems.jsonl")
        old_keys = {str(r["problem_id"]): str(r["reference_answer"]) for r in load_jsonl(m_dir / "answer_key.jsonl")}
        for r in old_probs:
            r["reference_answer"] = old_keys[str(r["problem_id"])]

        if len(old_probs) >= target_total:
            raise ValueError(f"Math_Omni_Disjoint already has {len(old_probs)} >= {target_total}")

        extra_rows = _draw_additional_omni_math(
            block_fps,
            block_gids,
            ds_name="Math_Omni_Disjoint",
            n_add=target_total - len(old_probs),
            start_idx=len(old_probs),
        )
        math_rows = [*old_probs, *extra_rows]
        _assign_cal_eval_split(math_rows, n_cal=target_cal, seed_tag=f"Math_Omni_Disjoint_v1_1_{target_total}")

        # Verify global zero-collision across ALL 5 cohorts and Round 1
        seen_all: set[str] = set()
        for ds_name, cfg in manifest["datasets"].items():
            check_rows = math_rows if ds_name == "Math_Omni_Disjoint" else load_jsonl(Path(cfg["problems_path"]))
            for r in check_rows:
                fp = str(r["fingerprint"])
                if fp in used_fps or fp in seen_all:
                    raise RuntimeError(f"Collision detected in {ds_name}: {r['problem_id']}")
                seen_all.add(fp)

        prob_path = m_dir / "problems.jsonl"
        key_path = m_dir / "answer_key.jsonl"
        p_rows = [{k: v for k, v in r.items() if k not in ("reference_answer", "reference_slug")} for r in math_rows]
        k_rows = [
            {
                "problem_id": r["problem_id"],
                "question_group_id": r["question_group_id"],
                "task_type": r["task_type"],
                "reference_answer": r["reference_answer"],
            }
            for r in math_rows
        ]
        write_jsonl(prob_path, p_rows)
        write_jsonl(key_path, k_rows)
        manifest["datasets"]["Math_Omni_Disjoint"] = {
            "n_total": len(math_rows),
            "n_cal": sum(1 for r in math_rows if r["stage2_split"] == "cal"),
            "n_eval": sum(1 for r in math_rows if r["stage2_split"] == "eval"),
            "problems_path": str(prob_path),
            "answer_key_path": str(key_path),
            "problems_sha256": hashlib.sha256(prob_path.read_bytes()).hexdigest(),
            "zero_round1_overlap": True,
        }
        man_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[wp17-s2-data] EXPANDED Math_Omni_Disjoint -> {len(math_rows)} (cal={target_cal}, eval={target_total - target_cal}); other 4 cohorts frozen intact.", flush=True)
        return

    if args.trim_batch5_to_lock:
        if not man_path.is_file():
            raise FileNotFoundError(f"Cannot --trim-batch5-to-lock without existing manifest: {man_path}")
        trace_check = WP17_OUT_ROOT / "stage2_traces" / "Math_Omni_Disjoint" / "traces_k8.jsonl"
        if trace_check.is_file() and trace_check.stat().st_size > 0:
            raise PermissionError(f"Refusing to trim Math_Omni_Disjoint after traces exist: {trace_check}")
        manifest = json.loads(man_path.read_text(encoding="utf-8"))
        m_cfg = t9_ds_cfg["Math_Omni_Disjoint"]
        target_total = int(m_cfg["total"])
        target_cal = int(m_cfg["n_cal"])
        m_dir = STAGE2_DATA_DIR / "Math_Omni_Disjoint"
        old_probs = load_jsonl(m_dir / "problems.jsonl")[:target_total]
        old_keys = {str(r["problem_id"]): str(r["reference_answer"]) for r in load_jsonl(m_dir / "answer_key.jsonl")}
        for r in old_probs:
            r["reference_answer"] = old_keys[str(r["problem_id"])]
        _assign_cal_eval_split(old_probs, n_cal=target_cal, seed_tag="Math_Omni_Disjoint")

        prob_path = m_dir / "problems.jsonl"
        key_path = m_dir / "answer_key.jsonl"
        p_rows = [{k: v for k, v in r.items() if k not in ("reference_answer", "reference_slug")} for r in old_probs]
        k_rows = [
            {
                "problem_id": r["problem_id"],
                "question_group_id": r["question_group_id"],
                "task_type": r["task_type"],
                "reference_answer": r["reference_answer"],
            }
            for r in old_probs
        ]
        write_jsonl(prob_path, p_rows)
        write_jsonl(key_path, k_rows)
        k32_cfg = lock["t9_confirmatory_protocol"]["k_extension_16_32"]
        n_hi = int(k32_cfg["high_roi_setting"]["n_probs"])
        n_lo = int(k32_cfg["low_roi_setting"]["n_probs"])
        manifest["k32_extension_ids"]["high_roi_hard_math"] = [r["problem_id"] for r in old_probs if r["difficulty_tag"] in ("5.5-6.5", ">=6.5")][:n_hi]
        manifest["k32_extension_ids"]["low_roi_easy_math"] = [r["problem_id"] for r in old_probs if r["difficulty_tag"] == "<4.5"][:n_lo]
        manifest["datasets"]["Math_Omni_Disjoint"] = {
            "n_total": len(old_probs),
            "n_cal": sum(1 for r in old_probs if r["stage2_split"] == "cal"),
            "n_eval": sum(1 for r in old_probs if r["stage2_split"] == "eval"),
            "problems_path": str(prob_path),
            "answer_key_path": str(key_path),
            "problems_sha256": hashlib.sha256(prob_path.read_bytes()).hexdigest(),
            "zero_round1_overlap": True,
        }
        man_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[wp17-s2-data] TRIMMED Math_Omni_Disjoint -> {len(old_probs)} (cal={target_cal}, eval={target_total - target_cal}), K32={n_hi}+{n_lo}; other 4 cohorts frozen intact.", flush=True)
        return
    math_specs = (
        ("Math_Omni_Disjoint", int(t9_ds_cfg["Math_Omni_Disjoint"]["total"]), int(t9_ds_cfg["Math_Omni_Disjoint"]["n_cal"])),
        ("Homogeneous_Qwen36_35B", int(t9_ds_cfg["Homogeneous_Qwen36_35B"]["total"]), int(t9_ds_cfg["Homogeneous_Qwen36_35B"]["n_cal"])),
        ("CrossModel_GLM53_MiniMaxM31", int(t9_ds_cfg["CrossModel_GLM53_MiniMaxM31"]["total"]), int(t9_ds_cfg["CrossModel_GLM53_MiniMaxM31"]["n_cal"])),
    )
    all_sets = _build_omni_math_disjoint_sets(used_fps, used_gids, math_specs)

    hp_cfg = t9_ds_cfg["Open_MultiHop_QA_Hotpot"]
    all_sets["Open_MultiHop_QA_Hotpot"] = _build_hotpotqa_set(used_fps, int(hp_cfg["total"]), int(hp_cfg["n_cal"]))

    sc_cfg = t9_ds_cfg["Science_MCQ_MMLU_Pro"]
    all_sets["Science_MCQ_MMLU_Pro"] = _build_mmlu_pro_stem_set(used_fps, int(sc_cfg["total"]), int(sc_cfg["n_cal"]))

    # Also tag first 50 High-ROI (>=5.5) and first 50 Low-ROI (<4.5) in Math_Omni_Disjoint for K=16,32 extension
    math500 = all_sets["Math_Omni_Disjoint"]
    hi_roi = [r["problem_id"] for r in math500 if r["difficulty_tag"] in ("5.5-6.5", ">=6.5")][:50]
    lo_roi = [r["problem_id"] for r in math500 if r["difficulty_tag"] == "<4.5"][:50]

    # Global zero-collision check
    seen_all: set[str] = set()
    manifest: dict[str, Any] = {"datasets": {}, "k32_extension_ids": {"high_roi_hard_math": hi_roi, "low_roi_easy_math": lo_roi}}

    for ds_name, rows in all_sets.items():
        for r in rows:
            fp = r["fingerprint"]
            if fp in used_fps or fp in seen_all:
                raise RuntimeError(f"Collision detected in {ds_name}: {r['problem_id']}")
            seen_all.add(fp)

        ds_dir = STAGE2_DATA_DIR / ds_name
        ds_dir.mkdir(parents=True, exist_ok=True)
        prob_path = ds_dir / "problems.jsonl"
        key_path = ds_dir / "answer_key.jsonl"
        p_rows = [{k: v for k, v in r.items() if k not in ("reference_answer", "reference_slug")} for r in rows]
        k_rows = [
            {
                "problem_id": r["problem_id"],
                "question_group_id": r["question_group_id"],
                "task_type": r["task_type"],
                "reference_answer": r["reference_answer"],
            }
            for r in rows
        ]
        write_jsonl(prob_path, p_rows)
        write_jsonl(key_path, k_rows)
        manifest["datasets"][ds_name] = {
            "n_total": len(rows),
            "n_cal": sum(1 for r in rows if r["stage2_split"] == "cal"),
            "n_eval": sum(1 for r in rows if r["stage2_split"] == "eval"),
            "problems_path": str(prob_path),
            "answer_key_path": str(key_path),
            "problems_sha256": hashlib.sha256(prob_path.read_bytes()).hexdigest(),
            "zero_round1_overlap": True,
        }

    (STAGE2_DATA_DIR / "stage2_datasets_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[wp17-s2-data] BUILT ALL {len(all_sets)} DISJOINT DATASETS -> {STAGE2_DATA_DIR}", flush=True)


if __name__ == "__main__":
    _ = load_jsonl
    main()
