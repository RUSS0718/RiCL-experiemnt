"""Dataset manifest builder with strict zero-leakage split isolation."""

from __future__ import annotations

import ast
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .state import stable_hash

HIST_MATH_FILES = (
    "data/track2-frozen200/problems.jsonl",
    "data/track1-dev30/problems.jsonl",
    "data/track1-dev30-v2/problems.jsonl",
    "data/track3-hard310/problems.jsonl",
    "data/track3-pilot50-hard/problems.jsonl",
    "data/track3-pilot80/problems.jsonl",
)


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).lower()


def _load_historical_math_blacklist(hist_root: Path) -> tuple[set[str], set[str], set[str]]:
    qgids: set[str] = set()
    pids: set[str] = set()
    norm_hashes: set[str] = set()
    for rel in HIST_MATH_FILES:
        fp = hist_root / rel
        if not fp.exists():
            continue
        for line in fp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("question_group_id"):
                qgids.add(str(row["question_group_id"]))
            if row.get("problem_id"):
                pids.add(str(row["problem_id"]))
            if row.get("problem"):
                norm_hashes.add(stable_hash(_norm_text(str(row["problem"]))))
    return qgids, pids, norm_hashes


def build_math_manifests(
    *,
    repo_root: Path,
    hist_data_root: Path,
    seeds: tuple[int, int] = (42, 2026),
) -> dict[str, Any]:
    """Build clean, non-overlapping math splits excluding all historical RiCL sets."""
    qgids, pids, norm_hashes = _load_historical_math_blacklist(hist_data_root)
    m500_path = hist_data_root / "data/snapshots/math500-test.json"
    omni_path = hist_data_root / "data/snapshots/omni_math-test.json"

    candidates: list[dict[str, Any]] = []
    excluded: dict[str, int] = defaultdict(int)

    if m500_path.exists():
        m500 = json.loads(m500_path.read_text(encoding="utf-8"))["records"]
        for r in m500:
            prob = str(r.get("problem") or "")
            qgid = str(r.get("question_group_id") or "")
            uid = str(r.get("unique_id") or "")
            h = stable_hash(_norm_text(prob))
            if qgid in qgids or uid in pids or h in norm_hashes:
                excluded["historical_overlap"] += 1
                continue
            lvl = int(r.get("level") or 0)
            if lvl not in (4, 5):
                excluded["math500_level_out_of_band"] += 1
                continue
            ans = str(r.get("answer") or "").strip()
            if not ans or len(ans) > 80:
                excluded["unsuitable_answer"] += 1
                continue
            candidates.append(
                {
                    "task_id": f"m500_{uid.replace('/', '_').replace('.json', '')}",
                    "source": "math500",
                    "task_family": f"math500:{r.get('subject', 'other')}",
                    "difficulty": float(lvl),
                    "problem": prob,
                    "answer": ans,
                    "problem_sha256": h,
                }
            )

    if omni_path.exists():
        omni = json.loads(omni_path.read_text(encoding="utf-8"))["records"]
        for r in omni:
            prob = str(r.get("problem") or "")
            qgid = str(r.get("question_group_id") or "")
            uid = str(r.get("unique_id") or "")
            h = stable_hash(_norm_text(prob))
            if qgid in qgids or uid in pids or h in norm_hashes:
                excluded["historical_overlap"] += 1
                continue
            try:
                diff = float(r.get("difficulty"))
            except (TypeError, ValueError):
                excluded["missing_difficulty"] += 1
                continue
            if not (4.0 <= diff <= 6.5):
                excluded["omni_difficulty_out_of_band"] += 1
                continue
            ans = str(r.get("answer") or "").strip()
            # Keep clean closed-form short answers suitable for deterministic SymPy comparison
            if not ans or len(ans) > 64 or "\\" in ans and "\\begin" in ans:
                excluded["unsuitable_answer"] += 1
                continue
            dom_raw = str(r.get("domain") or "other")
            fam = dom_raw.split("->")[-1].strip(" []'\"") or "other"
            candidates.append(
                {
                    "task_id": f"omni_{uid.replace('/', '_')}",
                    "source": "omni_math",
                    "task_family": f"omni:{fam}",
                    "difficulty": diff,
                    "problem": prob,
                    "answer": ans,
                    "problem_sha256": h,
                }
            )

    # Group-preserving deterministic shuffle using combined seed
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        by_family[c["task_family"]].append(c)

    rng = random.Random(f"{seeds[0]}-{seeds[1]}-math")
    families = sorted(by_family.keys())
    rng.shuffle(families)

    # Take balanced items across families while keeping family isolation between pilot_dev and dev_recheck
    # Split families: 15% smoke/buffer, 50% pilot_dev, 35% dev_recheck (rest holdout)
    smoke_items: list[dict[str, Any]] = []
    pilot_items: list[dict[str, Any]] = []
    recheck_items: list[dict[str, Any]] = []
    holdout_items: list[dict[str, Any]] = []

    for fam in families:
        grp = sorted(by_family[fam], key=lambda x: x["task_id"])
        rng.shuffle(grp)
        if len(smoke_items) < 4 and len(grp) >= 2:
            smoke_items.append(grp.pop())
        if len(pilot_items) < 48:
            take = grp[: min(6, 48 - len(pilot_items))]
            pilot_items.extend(take)
            holdout_items.extend(grp[len(take) :])
        elif len(recheck_items) < 32:
            take = grp[: min(5, 32 - len(recheck_items))]
            recheck_items.extend(take)
            holdout_items.extend(grp[len(take) :])
        else:
            holdout_items.extend(grp)

    public_dir = repo_root / "data/vnext/public_tasks/math"
    hidden_dir = repo_root / "data/vnext/hidden_eval/math"
    public_dir.mkdir(parents=True, exist_ok=True)
    hidden_dir.mkdir(parents=True, exist_ok=True)

    def _persist_split(items: list[dict[str, Any]], split_name: str) -> list[dict[str, Any]]:
        out_meta: list[dict[str, Any]] = []
        for item in items:
            safe_id = item["task_id"]
            pub = {
                "task_id": item["task_id"],
                "source": item["source"],
                "task_family": item["task_family"],
                "difficulty": item["difficulty"],
                "problem": item["problem"],
                "problem_sha256": item["problem_sha256"],
                "split": split_name,
            }
            (public_dir / f"{safe_id}.json").write_text(
                json.dumps(pub, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            hid = {"task_id": item["task_id"], "answer": item["answer"], "split": split_name}
            (hidden_dir / f"{safe_id}.json").write_text(
                json.dumps(hid, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            out_meta.append(
                {
                    "task_id": item["task_id"],
                    "source": item["source"],
                    "task_family": item["task_family"],
                    "difficulty": item["difficulty"],
                    "problem_sha256": item["problem_sha256"],
                }
            )
        return out_meta

    manifest = {
        "schema_version": "ricl-vnext-math-manifest-v1",
        "seeds": list(seeds),
        "historical_blacklist_counts": {
            "qgids": len(qgids),
            "pids": len(pids),
            "norm_hashes": len(norm_hashes),
        },
        "total_candidates_after_filter": len(candidates),
        "excluded_counts": dict(excluded),
        "splits": {
            "smoke": _persist_split(smoke_items, "smoke"),
            "pilot_dev": _persist_split(pilot_items, "pilot_dev"),
            "dev_recheck": _persist_split(recheck_items, "dev_recheck"),
        },
        "holdout_count": len(holdout_items),
        "holdout_ids_sha256": [
            {"task_id": x["task_id"], "problem_sha256": x["problem_sha256"]}
            for x in holdout_items[:200]
        ],
    }
    manifest["manifest_hash"] = stable_hash(manifest["splits"])

    man_dir = repo_root / "manifests/vnext"
    man_dir.mkdir(parents=True, exist_ok=True)
    (man_dir / "math_splits.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def _extract_public_check_src(
    code_prompt: str, test_src: str, *, keep_half: bool = False
) -> tuple[str, list[str], list[str]] | None:
    """Use AST to extract imports + TestCases with public test_* methods (+ setUp/tearDown)."""
    try:
        tree = ast.parse(test_src)
    except SyntaxError:
        return None

    lines = test_src.splitlines()
    header_parts: list[str] = []
    tc_node: ast.ClassDef | None = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "TestCases":
            tc_node = node
            break
        seg = ast.get_source_segment(test_src, node)
        if seg:
            header_parts.append(seg)

    if tc_node is None:
        return None

    all_tests: list[str] = []
    test_method_segs: list[tuple[str, str]] = []
    helper_segs: list[str] = []

    for item in tc_node.body:
        seg = "\n".join(lines[item.lineno - 1 : item.end_lineno])
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if item.name.startswith("test_"):
                all_tests.append(item.name)
                test_method_segs.append((item.name, seg))
            else:
                helper_segs.append(seg)
        else:
            helper_segs.append(seg)

    if len(all_tests) < 4:
        return None

    n_keep = max(2, len(all_tests) // 2) if keep_half else 1
    kept_names = {name for name, _ in test_method_segs[:n_keep]}
    kept_segs = [seg for name, seg in test_method_segs[:n_keep]]
    public_methods_src = helper_segs + kept_segs
    hidden_tests = [m for m in all_tests if m not in kept_names]
    public_src = (
        "from solution import *\n"
        + "\n".join(header_parts)
        + "\n\nclass TestCases(unittest.TestCase):\n"
        + "\n\n".join(public_methods_src)
        + "\n\nif __name__ == '__main__':\n    unittest.main()\n"
    )
    return public_src, all_tests, hidden_tests


def _parse_libs(raw_libs: Any) -> list[str]:
    if isinstance(raw_libs, list):
        return [str(x).strip() for x in raw_libs if str(x).strip()]
    if isinstance(raw_libs, str):
        s = raw_libs.strip()
        if s.startswith("["):
            try:
                parsed = ast.literal_eval(s)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip()]
            except Exception:
                pass
        return [x.strip() for x in s.split(",") if x.strip()]
    return []


def _verify_one_bcb_task(row: dict[str, Any]) -> tuple[str, dict[str, Any] | None, str]:
    libs = _parse_libs(row.get("libs"))
    for lib in libs:
        try:
            __import__(lib)
        except Exception:
            return str(row["task_id"]), None, f"missing_lib:{lib}"

    extracted = _extract_public_check_src(str(row["code_prompt"]), str(row["test"]))
    if extracted is None:
        return str(row["task_id"]), None, "lt4_tests_or_ast_fail"
    public_src, all_tests, hidden_tests = extracted

    tmp_dir = Path(tempfile.mkdtemp(prefix="bcb_vfy_"))
    try:
        sol_file = tmp_dir / "solution.py"
        sol_file.write_text(
            str(row["code_prompt"]) + "\n" + str(row["canonical_solution"]) + "\n",
            encoding="utf-8",
        )
        # Verify public_check.py passes
        pub_file = tmp_dir / "public_check.py"
        pub_file.write_text(public_src, encoding="utf-8")
        env = dict(os.environ, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
        p_pub = subprocess.run(
            [sys.executable, str(pub_file)],
            cwd=str(tmp_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=6.0,
        )
        if p_pub.returncode != 0:
            return str(row["task_id"]), None, "canonical_public_check_fail"

        # Verify full test suite passes
        full_file = tmp_dir / "full_check.py"
        full_src = (
            sol_file.read_text(encoding="utf-8")
            + "\n\n"
            + str(row["test"])
            + "\n\nif __name__ == '__main__':\n    unittest.main()\n"
        )
        full_file.write_text(full_src, encoding="utf-8")
        p_full = subprocess.run(
            [sys.executable, str(full_file)],
            cwd=str(tmp_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=6.0,
        )
        if p_full.returncode != 0:
            return str(row["task_id"]), None, "canonical_full_test_fail"

        return (
            str(row["task_id"]),
            {
                "task_id": str(row["task_id"]),
                "is_hard": bool(row.get("_is_hard", False)),
                "libs": libs,
                "task_family": f"bcb:{libs[0] if libs else 'stdlib'}",
                "entry_point": str(row.get("entry_point") or ""),
                "public_prompt": str(row.get("instruct_prompt") or row.get("complete_prompt") or ""),
                "code_prompt": str(row["code_prompt"]),
                "public_check_src": public_src,
                "public_test_method": all_tests[0],
                "all_test_methods": all_tests,
                "hidden_test_methods": hidden_tests,
                "test_src": str(row["test"]),
                "prompt_sha256": stable_hash(str(row.get("instruct_prompt") or "")),
            },
            "ok",
        )
    except subprocess.TimeoutExpired:
        return str(row["task_id"]), None, "timeout"
    except Exception as exc:
        return str(row["task_id"]), None, f"error:{type(exc).__name__}"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def build_code_manifests(
    *,
    repo_root: Path,
    seeds: tuple[int, int] = (42, 2026),
    max_scan: int = 600,
    target_verified: int = 260,
) -> dict[str, Any]:
    """Download, locally verify, and cleanly partition BigCodeBench tasks across B, C, D."""
    from datasets import load_dataset

    ds_hard = load_dataset("bigcode/bigcodebench-hard", split="v0.1.4")
    ds_full = load_dataset("bigcode/bigcodebench", split="v0.1.3")
    hard_ids = {str(x) for x in ds_hard["task_id"]}

    ordered_rows: list[dict[str, Any]] = []
    for r in ds_hard:
        d = dict(r)
        d["_is_hard"] = True
        ordered_rows.append(d)
    for r in ds_full:
        if str(r["task_id"]) not in hard_ids:
            d = dict(r)
            d["_is_hard"] = False
            ordered_rows.append(d)

    ordered_rows = ordered_rows[:max_scan]
    verified: list[dict[str, Any]] = []
    excluded: dict[str, int] = defaultdict(int)

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(_verify_one_bcb_task, r) for r in ordered_rows]
        for fut in as_completed(futures):
            _tid, item, reason = fut.result()
            if item is not None:
                verified.append(item)
            else:
                excluded[reason] += 1

    # Deterministic sort: hard tasks first, then task_id
    verified.sort(key=lambda x: (0 if x["is_hard"] else 1, x["task_id"]))
    if len(verified) > target_verified:
        # Keep all hard tasks plus deterministic sample of remaining
        hard_list = [x for x in verified if x["is_hard"]]
        rest_list = [x for x in verified if not x["is_hard"]]
        rng_pre = random.Random(f"{seeds[0]}-pre")
        rng_pre.shuffle(rest_list)
        verified = hard_list + rest_list[: max(0, target_verified - len(hard_list))]

    # Partition across smoke (3) + B_pilot (40) + B_recheck (28) + C_pilot (40) + C_recheck (28) + D_pilot (45) + D_recheck (32) = 216
    rng = random.Random(f"{seeds[0]}-{seeds[1]}-code")
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for v in verified:
        by_fam[v["task_family"]].append(v)

    # Interleave families deterministically so each split gets diverse families while keeping tasks disjoint
    fams = sorted(by_fam.keys())
    rng.shuffle(fams)
    interleaved: list[dict[str, Any]] = []
    for fam in fams:
        rng.shuffle(by_fam[fam])
    idx = 0
    while True:
        added = False
        for fam in fams:
            if idx < len(by_fam[fam]):
                interleaved.append(by_fam[fam][idx])
                added = True
        if not added:
            break
        idx += 1

    # Ensure smoke gets 3 non-hard/medium items and B/C/D pilot_dev get priority of hard items
    hard_pool = [x for x in interleaved if x["is_hard"]]
    std_pool = [x for x in interleaved if not x["is_hard"]]
    combined = hard_pool + std_pool

    smoke = combined[:3]
    rem = combined[3:]

    # Round-robin across B, C, D pilot_dev (40, 40, 45) then recheck (28, 28, 32)
    b_pilot: list[dict[str, Any]] = []
    c_pilot: list[dict[str, Any]] = []
    d_pilot: list[dict[str, Any]] = []
    b_recheck: list[dict[str, Any]] = []
    c_recheck: list[dict[str, Any]] = []
    d_recheck: list[dict[str, Any]] = []
    holdout: list[dict[str, Any]] = []

    cursor = 0
    while cursor < len(rem):
        progressed = False
        for bucket, cap in (
            (b_pilot, 40),
            (c_pilot, 40),
            (d_pilot, 45),
        ):
            if cursor < len(rem) and len(bucket) < cap:
                bucket.append(rem[cursor])
                cursor += 1
                progressed = True
        if not progressed:
            break

    while cursor < len(rem):
        progressed = False
        for bucket, cap in (
            (b_recheck, 28),
            (c_recheck, 28),
            (d_recheck, 32),
        ):
            if cursor < len(rem) and len(bucket) < cap:
                bucket.append(rem[cursor])
                cursor += 1
                progressed = True
        if not progressed:
            break

    holdout = rem[cursor:]

    public_dir = repo_root / "data/vnext/public_tasks/code"
    hidden_dir = repo_root / "data/vnext/hidden_eval/code"
    public_dir.mkdir(parents=True, exist_ok=True)
    hidden_dir.mkdir(parents=True, exist_ok=True)

    splits_raw = {
        "smoke": smoke,
        "B_pilot_dev": b_pilot,
        "B_dev_recheck": b_recheck,
        "C_pilot_dev": c_pilot,
        "C_dev_recheck": c_recheck,
        "D_pilot_dev": d_pilot,
        "D_dev_recheck": d_recheck,
    }

    splits_meta: dict[str, list[dict[str, Any]]] = {}
    for split_name, items in splits_raw.items():
        lst: list[dict[str, Any]] = []
        for item in items:
            safe_id = item["task_id"].replace("/", "_")
            pub = {
                "task_id": item["task_id"],
                "is_hard": item["is_hard"],
                "libs": item["libs"],
                "task_family": item["task_family"],
                "entry_point": item["entry_point"],
                "public_prompt": item["public_prompt"],
                "code_prompt": item["code_prompt"],
                "public_check_src": item["public_check_src"],
                "public_test_method": item["public_test_method"],
                "prompt_sha256": item["prompt_sha256"],
                "split": split_name,
            }
            (public_dir / f"{safe_id}.json").write_text(
                json.dumps(pub, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            hid = {
                "task_id": item["task_id"],
                "test_src": item["test_src"],
                "all_test_methods": item["all_test_methods"],
                "hidden_test_methods": item["hidden_test_methods"],
                "split": split_name,
            }
            (hidden_dir / f"{safe_id}.json").write_text(
                json.dumps(hid, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            lst.append(
                {
                    "task_id": item["task_id"],
                    "is_hard": item["is_hard"],
                    "task_family": item["task_family"],
                    "prompt_sha256": item["prompt_sha256"],
                    "n_all_tests": len(item["all_test_methods"]),
                }
            )
        splits_meta[split_name] = lst

    manifest = {
        "schema_version": "ricl-vnext-code-manifest-v1",
        "sources": ["bigcode/bigcodebench-hard@v0.1.4", "bigcode/bigcodebench@v0.1.3"],
        "seeds": list(seeds),
        "scanned_count": len(ordered_rows),
        "verified_count": len(verified),
        "hard_verified_count": sum(1 for x in verified if x["is_hard"]),
        "excluded_counts": dict(excluded),
        "splits": splits_meta,
        "holdout_count": len(holdout),
        "holdout_ids_sha256": [
            {"task_id": x["task_id"], "prompt_sha256": x["prompt_sha256"]} for x in holdout
        ],
    }
    manifest["manifest_hash"] = stable_hash(manifest["splits"])

    man_dir = repo_root / "manifests/vnext"
    man_dir.mkdir(parents=True, exist_ok=True)
    (man_dir / "code_splits.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def upgrade_code_public_checks_half_split(repo_root: Path) -> dict[str, Any]:
    """Upgrade public_check_src to first max(2, n//2) test methods (Regime-2), preserving hidden test isolation."""
    pub_dir = repo_root / "data/vnext/public_tasks/code"
    hid_dir = repo_root / "data/vnext/hidden_eval/code"
    man_file = repo_root / "manifests/vnext/code_splits.json"
    man = json.loads(man_file.read_text(encoding="utf-8"))

    upgraded = 0
    pub_counts: list[int] = []
    hid_counts: list[int] = []

    for pub_path in sorted(pub_dir.glob("*.json")):
        pub_obj = json.loads(pub_path.read_text(encoding="utf-8"))
        hid_path = hid_dir / pub_path.name
        if not hid_path.exists():
            continue
        hid_obj = json.loads(hid_path.read_text(encoding="utf-8"))
        extracted = _extract_public_check_src(
            str(pub_obj["code_prompt"]), str(hid_obj["test_src"]), keep_half=True
        )
        if extracted is None:
            continue
        public_src, all_tests, hidden_tests = extracted
        assert set(hidden_tests).isdisjoint(set(all_tests[: max(2, len(all_tests) // 2)]))
        pub_obj["public_check_src"] = public_src
        pub_obj["public_test_methods"] = all_tests[: max(2, len(all_tests) // 2)]
        pub_obj["public_check_regime"] = "half_multitest_v2"
        pub_path.write_text(json.dumps(pub_obj, indent=2, ensure_ascii=False), encoding="utf-8")

        hid_obj["hidden_test_methods"] = hidden_tests
        hid_path.write_text(json.dumps(hid_obj, indent=2, ensure_ascii=False), encoding="utf-8")

        upgraded += 1
        pub_counts.append(len(pub_obj["public_test_methods"]))
        hid_counts.append(len(hidden_tests))

    man["public_check_regime"] = "half_multitest_v2"
    man["public_check_stats"] = {
        "upgraded_tasks": upgraded,
        "min_public_tests": min(pub_counts) if pub_counts else 0,
        "max_public_tests": max(pub_counts) if pub_counts else 0,
        "min_hidden_tests": min(hid_counts) if hid_counts else 0,
        "mean_public_tests": round(sum(pub_counts) / max(1, len(pub_counts)), 2),
    }
    man["manifest_hash"] = stable_hash({"splits": man["splits"], "regime": "half_multitest_v2"})
    man_file.write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
    return man["public_check_stats"]
