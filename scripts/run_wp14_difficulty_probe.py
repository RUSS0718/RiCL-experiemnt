"""WP-14 Difficulty Calibration Probe (12 independent problems x 2 models x K=2 = 48 traces).

Refreshes updated API keys directly from Windows HKCU Environment, samples 12 zero-overlap
calibration problems across Omni-MATH (8.0-8.5, 8.5+) and DeepMath-103K (8.0-8.5, 8.5+),
runs DS x Q38 (K=2 each, resilient retries for DS), and writes per-band stats to
results/pact_wp14_probe/probe_summary.json. These 12 probe problems are strictly excluded
from the subsequent 100-problem locked blind test set.
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _refresh_hkcu_keys(key_names: list[str]) -> list[str]:
    """Read fresh non-empty API keys from Windows HKCU Environment into os.environ (without printing values)."""
    refreshed: list[str] = []
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as rk:
            for name in key_names:
                try:
                    val, _ = winreg.QueryValueEx(rk, name)
                    sval = str(val or "").strip()
                    if sval:
                        os.environ[name] = sval
                        refreshed.append(name)
                except OSError:
                    pass
    return refreshed


_REFRESHED = _refresh_hkcu_keys(["JIYUAN_1", "JIYUAN_2", "JIYUAN_3", "API_KEY_GUO"])

from ricl_experiment.care_study.client_pool import CARE_MODELS
from ricl_experiment.care_study.datasets import CareProblem
from ricl_experiment.care_study.pool_builder import _load_keyed_jsonl, collect_traces
from ricl_experiment.motivation_v4.client import AllKeysExhaustedError
from ricl_experiment.pact import ensure_canonical_answers

# Force Q38 to rotate strictly across refreshed JIYUAN_1..3 (skipping exhausted JIYUAN_4).
CARE_MODELS["qwen3.8-flash"]["key_order"] = ("JIYUAN_1", "JIYUAN_2", "JIYUAN_3")

OUT_DIR = REPO_ROOT / "results" / "pact_wp14_probe"
OMNI_SNAPSHOT = Path(r"D:\project\RiCL_experiment\data\snapshots\omni_math-test.json")

EXISTING_PROBLEM_FILES: tuple[Path, ...] = (
    Path(r"D:\project\RiCL_experiment\data\track3-hard310\problems.jsonl"),
    REPO_ROOT / "results" / "track2-frozen200" / "dataset" / "problems.jsonl",
    REPO_ROOT / "results" / "wodag_v2_phase4" / "fresh2025" / "dataset" / "problems.jsonl",
    REPO_ROOT / "results" / "wodag_v2_phase4" / "gpqa_diamond" / "dataset" / "problems.jsonl",
    REPO_ROOT / "results" / "pact_wp14_blind" / "dataset" / "problems.jsonl",
)


def _norm_text(txt: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(txt or "").lower())


def _build_dedup_set() -> set[str]:
    seen: set[str] = set()
    for fp in EXISTING_PROBLEM_FILES:
        if not fp.exists():
            continue
        with fp.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                n = _norm_text(str(row.get("problem") or row.get("question") or ""))
                if n:
                    seen.add(hashlib.sha256(n.encode("utf-8")).hexdigest())
    return seen


def _is_clean_math(prob_txt: str, ans_txt: str, seen_hashes: set[str]) -> tuple[bool, str]:
    p = str(prob_txt or "").strip()
    a = str(ans_txt if ans_txt is not None else "").strip()
    if not p or not a or len(a) > 30:
        return False, ""
    low = p.lower()
    if any(tok in low[:120] for tok in ("prove", "show that")):
        return False, ""
    if any(tok in low for tok in ("\\includegraphics", "http://", "https://", "<img")):
        return False, ""
    h = hashlib.sha256(_norm_text(p).encode("utf-8")).hexdigest()
    if h in seen_hashes:
        return False, ""
    return True, h


def _fetch_json(url: str, timeout: int = 20) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_deepmath_candidates(seen_hashes: set[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    band_80_85: list[dict[str, Any]] = []
    band_85_plus: list[dict[str, Any]] = []
    local_seen: set[str] = set()

    def _consume(rows: list[dict[str, Any]]) -> None:
        for idx, r in enumerate(rows):
            row = r.get("row", r)
            diff = float(row.get("difficulty") or 0.0)
            if diff < 8.0:
                continue
            q_txt = str(row.get("question") or "").strip()
            a_txt = str(row.get("final_answer") if row.get("final_answer") is not None else "").strip()
            ok, h = _is_clean_math(q_txt, a_txt, seen_hashes)
            if not ok or h in local_seen:
                continue
            local_seen.add(h)
            rec = {"problem": q_txt, "answer": a_txt, "difficulty": diff, "topic": str(row.get("topic") or "math"), "hash": h}
            if diff < 8.5:
                band_80_85.append(rec)
            else:
                band_85_plus.append(rec)

    # Try HF /filter first
    try:
        where_q = urllib.parse.quote('"difficulty">=8.0')
        for off in (0, 100, 200):
            d = _fetch_json(f"https://datasets-server.huggingface.co/filter?dataset=zwhe99/DeepMath-103K&config=default&split=train&where={where_q}&offset={off}&length=100")
            _consume(d.get("rows", []))
            if len(band_80_85) >= 20 and len(band_85_plus) >= 20:
                return band_80_85, band_85_plus
    except Exception as exc:
        print(f"[probe] HF /filter fallback triggered: {exc}", flush=True)

    # Fallback: scan offsets via /rows
    for off in range(0, 103000, 2500):
        d = _fetch_json(f"https://datasets-server.huggingface.co/rows?dataset=zwhe99/DeepMath-103K&config=default&split=train&offset={off}&length=100")
        _consume(d.get("rows", []))
        if len(band_80_85) >= 15 and len(band_85_plus) >= 15:
            break
    return band_80_85, band_85_plus


def _prepare_probe_problems() -> list[CareProblem]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p_path = OUT_DIR / "probe_problems.jsonl"
    k_path = OUT_DIR / "probe_answer_key.jsonl"
    if p_path.exists() and k_path.exists():
        p_rows = [json.loads(l) for l in p_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        k_rows = [json.loads(l) for l in k_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        kmap = {r["problem_id"]: r["reference_answer"] for r in k_rows}
        if len(p_rows) == 12:
            print("[probe] Reusing existing 12 probe problems.", flush=True)
            return [
                CareProblem(r["problem_id"], r["question_group_id"], r["source"], r["difficulty_tag"], "wp14_probe", r["problem"], kmap[r["problem_id"]])
                for r in p_rows
            ]

    rng = random.Random(20261209)
    seen = _build_dedup_set()

    # 1. Omni-MATH local snapshot
    omni_recs = json.loads(OMNI_SNAPSHOT.read_text(encoding="utf-8"))["records"]
    o_80_85: list[dict[str, Any]] = []
    o_85_plus: list[dict[str, Any]] = []
    for r in omni_recs:
        diff = float(r.get("difficulty") or 0.0)
        if diff < 8.0:
            continue
        ok, h = _is_clean_math(r.get("problem", ""), r.get("answer", ""), seen)
        if not ok:
            continue
        rec = {
            "problem": str(r["problem"]).strip(),
            "answer": str(r["answer"]).strip(),
            "difficulty": diff,
            "uid": str(r.get("unique_id") or h[:12]),
            "hash": h,
        }
        if diff < 8.5:
            o_80_85.append(rec)
        else:
            o_85_plus.append(rec)
    rng.shuffle(o_80_85)
    rng.shuffle(o_85_plus)

    # 2. DeepMath-103K
    dm_80_85, dm_85_plus = _fetch_deepmath_candidates(seen)
    rng.shuffle(dm_80_85)
    rng.shuffle(dm_85_plus)
    print(f"[probe] Candidate pools: omni_80_85={len(o_80_85)}, omni_85+={len(o_85_plus)}, dm_80_85={len(dm_80_85)}, dm_85+={len(dm_85_plus)}", flush=True)

    selected_specs = [
        ("omni_80_85", o_80_85[:3]),
        ("omni_85_plus", o_85_plus[:3]),
        ("deepmath_80_85", dm_80_85[:3]),
        ("deepmath_85_plus", dm_85_plus[:3]),
    ]
    p_rows = []
    k_rows = []
    probs: list[CareProblem] = []
    for band, items in selected_specs:
        if len(items) < 3:
            raise RuntimeError(f"Insufficient candidates in band {band}: {len(items)} < 3")
        for idx, it in enumerate(items):
            pid = f"probe_{band}__{idx}"
            gid = f"probe:{it['hash'][:16]}"
            diff_tag = f"{band}_d{it['difficulty']}"
            p_rows.append({"problem_id": pid, "question_group_id": gid, "source": band, "difficulty_tag": diff_tag, "problem": it["problem"], "problem_sha256": it["hash"]})
            k_rows.append({"problem_id": pid, "question_group_id": gid, "reference_answer": it["answer"]})
            probs.append(CareProblem(pid, gid, band, diff_tag, "wp14_probe", it["problem"], it["answer"]))

    p_path.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in p_rows) + "\n", encoding="utf-8")
    k_path.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in k_rows) + "\n", encoding="utf-8")
    print(f"[probe] Saved {len(probs)} probe problems -> {p_path}", flush=True)
    return probs


def _collect_with_retry(model: str, probs: list[CareProblem], workers: int, max_passes: int) -> dict[str, Any]:
    expected = len(probs) * 2
    t0 = time.time()
    last_err = ""
    for p_idx in range(max_passes):
        try:
            recs = collect_traces(model, probs, OUT_DIR, k=2, max_tokens=32768, temperature=0.7, top_p=0.95, max_workers=workers)
            if len(recs) >= expected:
                return {"ok": True, "collected": len(recs), "expected": expected, "passes": p_idx + 1, "elapsed_s": round(time.time() - t0, 1)}
            print(f"[probe:{model}] pass {p_idx+1} collected {len(recs)}/{expected}; sleeping 10s before resume...", flush=True)
            time.sleep(10)
        except AllKeysExhaustedError as exc:
            last_err = str(exc)
            print(f"[probe:{model}] AllKeysExhaustedError: {exc}", flush=True)
            return {"ok": False, "halted_exhausted": True, "error": last_err, "elapsed_s": round(time.time() - t0, 1)}
        except Exception as exc:
            last_err = str(exc)
            print(f"[probe:{model}] pass {p_idx+1} error: {exc}; sleeping 10s...", flush=True)
            time.sleep(10)

    t_path = OUT_DIR / "pools" / model.replace(".", "_") / "traces.jsonl"
    existing = _load_keyed_jsonl(t_path, lambda r: (r["problem_id"], int(r["sample_idx"])))
    return {"ok": len(existing) == expected, "collected": len(existing), "expected": expected, "passes": max_passes, "last_error": last_err, "elapsed_s": round(time.time() - t0, 1)}


def _summarize_probe(probs: list[CareProblem], run_status: dict[str, Any]) -> dict[str, Any]:
    ds_rows = list(_load_keyed_jsonl(OUT_DIR / "pools" / "deepseek-v4_1-flash" / "traces.jsonl", lambda r: (r["problem_id"], int(r["sample_idx"]))).values())
    q_rows = list(_load_keyed_jsonl(OUT_DIR / "pools" / "qwen3_8-flash" / "traces.jsonl", lambda r: (r["problem_id"], int(r["sample_idx"]))).values())

    def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"n": 0}
        n = len(rows)
        return {
            "n": n,
            "pass_at_1": round(sum(1 for r in rows if r.get("correct")) / n, 4),
            "trunc_rate": round(sum(1 for r in rows if r.get("is_length_truncated")) / n, 4),
            "parse_empty_rate": round(sum(1 for r in rows if (not r.get("is_length_truncated")) and (r.get("extracted_answer") is None)) / n, 4),
            "mean_total_tokens": round(sum(int(r.get("total_tokens", 0)) for r in rows) / n, 1),
            "mean_latency_s": round(sum(float(r.get("latency_s", 0.0)) for r in rows) / n, 2),
        }

    ds_by_pid = collections.defaultdict(dict)
    q_by_pid = collections.defaultdict(dict)
    for r in ds_rows:
        ds_by_pid[r["problem_id"]][int(r["sample_idx"])] = r
    for r in q_rows:
        q_by_pid[r["problem_id"]][int(r["sample_idx"])] = r

    bands = ("omni_80_85", "omni_85_plus", "deepmath_80_85", "deepmath_85_plus")
    per_band: dict[str, Any] = {}
    for b in bands + ("OVERALL",):
        pids = {p.problem_id for p in probs if (b == "OVERALL" or p.source == b)}
        sub_ds = [r for r in ds_rows if r["problem_id"] in pids]
        sub_q = [r for r in q_rows if r["problem_id"] in pids]

        # Check cross-family pair (DS_0, Q38_0) false-consensus rate
        n_pairs = 0
        n_agree_wrong = 0
        n_both_wrong = 0
        for pid in sorted(pids):
            d0 = ds_by_pid[pid].get(0)
            q0 = q_by_pid[pid].get(0)
            if d0 is None or q0 is None:
                continue
            n_pairs += 1
            if (not d0.get("correct")) and (not q0.get("correct")):
                n_both_wrong += 1
            if (not d0.get("is_length_truncated")) and (not q0.get("is_length_truncated")):
                c0, c1 = ensure_canonical_answers([d0, q0])
                if c0 is not None and c1 is not None and c0 == c1 and (not d0.get("correct")):
                    n_agree_wrong += 1

        per_band[b] = {
            "DS": _stats(sub_ds),
            "Q38": _stats(sub_q),
            "pair_0_stats": {
                "n_pairs": n_pairs,
                "both_wrong_rate": round(n_both_wrong / n_pairs, 4) if n_pairs else 0.0,
                "false_consensus_rate": round(n_agree_wrong / n_pairs, 4) if n_pairs else 0.0,
            },
        }

    summary = {"refreshed_key_names": _REFRESHED, "run_status": run_status, "per_band": per_band}
    (OUT_DIR / "probe_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    print(f"[probe] Refreshed HKCU key names: {_REFRESHED}", flush=True)
    probs = _prepare_probe_problems()
    run_status: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=2) as ex:
        fa = ex.submit(_collect_with_retry, "deepseek-v4.1-flash", probs, 3, 3)
        fb = ex.submit(_collect_with_retry, "qwen3.8-flash", probs, 3, 2)
        run_status["DS"] = fa.result()
        run_status["Q38"] = fb.result()

    summary = _summarize_probe(probs, run_status)
    print("[PROBE SUMMARY]", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
