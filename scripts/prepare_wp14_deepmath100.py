"""WP-14 Step 2a: Lock preregistration_lock.json, build BlindDeepMath-100, and bundle Blind2026-90."""

from __future__ import annotations

import collections
import datetime as dt
import gzip
import hashlib
import json
import random
import re
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

OUT_ROOT = REPO_ROOT / "results" / "pact_wp14_deepmath100"
DS_DIR = OUT_ROOT / "dataset"
CKPT_DIR = REPO_ROOT / "results" / "wodag_v2_checkpoints" / "lora_full310_ep1"

BLIND90_ROOT = REPO_ROOT / "results" / "pact_wp14_blind"

EXISTING_PROBLEM_FILES: tuple[Path, ...] = (
    Path(r"D:\project\RiCL_experiment\data\track3-hard310\problems.jsonl"),
    REPO_ROOT / "results" / "track2-frozen200" / "dataset" / "problems.jsonl",
    REPO_ROOT / "results" / "wodag_v2_phase4" / "fresh2025" / "dataset" / "problems.jsonl",
    REPO_ROOT / "results" / "wodag_v2_phase4" / "gpqa_diamond" / "dataset" / "problems.jsonl",
    BLIND90_ROOT / "dataset" / "problems.jsonl",
    REPO_ROOT / "results" / "pact_wp14_probe" / "probe_problems.jsonl",
)

BAD_ANS_TOKENS = ("yes", "no", "true", "false", "proven", "none", "impossible", "n/a", "inf", "infinity")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _norm_text(txt: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(txt or "").lower())


def _write_preregistration_lock() -> dict[str, Any]:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    weights_p = CKPT_DIR / "adapter_model.safetensors"
    cfg_p = CKPT_DIR / "adapter_config.json"
    if not weights_p.exists() or not cfg_p.exists():
        raise FileNotFoundError(f"Missing LoRA checkpoint files in {CKPT_DIR}")

    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    prev_lock = json.loads((BLIND90_ROOT / "preregistration_lock.json").read_text(encoding="utf-8"))

    lock = {
        "utc_timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_head_before_collection": git_head,
        "calibration_probe_summary_ref": "results/pact_wp14_probe/probe_summary.json",
        "dataset_name": "BlindDeepMath-100",
        "primary_method": "PACT-1Pass",
        "verifier": "p_adapt (Qwen2.5-Math-PRM-7B + lora_full310_ep1, single BF16 forward pass)",
        "lora_checkpoint_sha256": {
            "adapter_model.safetensors": _sha256_file(weights_p),
            "adapter_config.json": _sha256_file(cfg_p),
        },
        "routing_config": dict(prev_lock["routing_config"]),
        "secondary_cost_tau_preregistered": prev_lock["secondary_cost_tau_preregistered"],
        "global_platt_hard201": dict(prev_lock["global_platt_hard201"]),
        "modelswitch_external_weights_hard201": dict(prev_lock["modelswitch_external_weights_hard201"]),
        "preregistered_metrics": list(prev_lock["preregistered_metrics"]),
        "comparison_baselines": list(prev_lock["comparison_baselines"]),
    }
    lock_p = OUT_ROOT / "preregistration_lock.json"
    lock_p.write_text(json.dumps(lock, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[dm100] Wrote preregistration lock -> {lock_p}", flush=True)
    return lock


def _build_dedup_index() -> tuple[set[str], set[str], list[str]]:
    full_h: set[str] = set()
    pref_h: set[str] = set()
    checked: list[str] = []
    for pf in EXISTING_PROBLEM_FILES:
        if not pf.exists():
            continue
        checked.append(str(pf))
        with pf.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                n = _norm_text(str(row.get("problem") or row.get("question") or ""))
                if not n:
                    continue
                full_h.add(hashlib.sha256(n.encode("utf-8")).hexdigest())
                if len(n) >= 80:
                    pref_h.add(hashlib.sha256(n[:80].encode("utf-8")).hexdigest())
    return full_h, pref_h, checked


def _is_clean_candidate(q_txt: str, a_txt: str, full_idx: set[str], pref_idx: set[str], seen_new: set[str]) -> tuple[bool, str]:
    q = str(q_txt or "").strip()
    a = str(a_txt if a_txt is not None else "").strip()
    if not q or not a or len(a) > 25:
        return False, ""
    alow = a.lower()
    if alow in BAD_ANS_TOKENS or re.search(r"\b(yes|no|true|false|proven|none|impossible)\b", alow):
        return False, ""
    if not any(ch.isdigit() for ch in a):
        return False, ""
    qlow = q.lower()
    if any(tok in qlow[:120] for tok in ("prove", "show that")):
        return False, ""
    if any(tok in qlow for tok in ("\\includegraphics", "http://", "https://", "<img")):
        return False, ""

    norm = _norm_text(q)
    if not norm:
        return False, ""
    hf = hashlib.sha256(norm.encode("utf-8")).hexdigest()
    hp = hashlib.sha256(norm[:80].encode("utf-8")).hexdigest() if len(norm) >= 80 else ""
    if hf in full_idx or (hp and hp in pref_idx) or hf in seen_new:
        return False, ""
    return True, hf


def _fetch_rows_batch(offset: int, length: int = 100) -> list[dict[str, Any]]:
    url = f"https://datasets-server.huggingface.co/rows?dataset=zwhe99/DeepMath-103K&config=default&split=train&offset={offset}&length={length}"
    backoffs = (2, 4, 8, 12)
    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                url,
                headers={"Accept-Encoding": "gzip", "User-Agent": "pact-wp14-prep/1.0"},
            )
            with urllib.request.urlopen(req, timeout=40) as resp:
                raw = resp.read()
                if resp.headers.get("Content-Encoding", "").lower() == "gzip":
                    raw = gzip.decompress(raw)
            payload = json.loads(raw.decode("utf-8"))
            return [r.get("row", r) for r in payload.get("rows", [])]
        except Exception as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(backoffs[attempt])
    raise RuntimeError(f"Failed fetching DeepMath-103K rows at offset={offset}: {last_exc}") from last_exc


def _build_blind_deepmath100() -> dict[str, Any]:
    DS_DIR.mkdir(parents=True, exist_ok=True)
    full_idx, pref_idx, checked_files = _build_dedup_index()

    offsets = list(range(0, 100000, 5000)) + list(range(2500, 100000, 5000)) + list(range(1000, 100000, 5000))
    strata: dict[str, list[dict[str, Any]]] = {"deepmath_65_70": [], "deepmath_75": [], "deepmath_80": []}
    seen_new: set[str] = set()
    offsets_scanned: list[int] = []

    with ThreadPoolExecutor(max_workers=2) as ex:
        for i in range(0, len(offsets), 2):
            pair = offsets[i : i + 2]
            futures = [(off, ex.submit(_fetch_rows_batch, off, 100)) for off in pair]
            for off, fut in futures:
                rows = fut.result()
                offsets_scanned.append(off)
                for row in rows:
                    diff = float(row.get("difficulty") or 0.0)
                    if diff < 6.5 or diff >= 8.5:
                        continue
                    ok, hf = _is_clean_candidate(row.get("question"), row.get("final_answer"), full_idx, pref_idx, seen_new)
                    if not ok:
                        continue
                    seen_new.add(hf)
                    band = "deepmath_65_70" if diff <= 7.0 else ("deepmath_75" if diff < 8.0 else "deepmath_80")
                    strata[band].append(
                        {
                            "problem": str(row["question"]).strip(),
                            "answer": str(row["final_answer"]).strip(),
                            "difficulty": diff,
                            "topic": str(row.get("topic") or "math"),
                            "hash": hf,
                        }
                    )
            print(
                f"[dm100] offsets={pair}: 65_70={len(strata['deepmath_65_70'])}, 75={len(strata['deepmath_75'])}, 80={len(strata['deepmath_80'])}",
                flush=True,
            )
            if len(strata["deepmath_65_70"]) >= 60 and len(strata["deepmath_75"]) >= 60 and len(strata["deepmath_80"]) >= 35:
                break
            time.sleep(0.4)

    targets = (("deepmath_65_70", 40), ("deepmath_75", 40), ("deepmath_80", 20))
    rng = random.Random(202612091)
    p_rows: list[dict[str, Any]] = []
    k_rows: list[dict[str, Any]] = []
    per_source: dict[str, int] = {}

    for band, need_n in targets:
        cands = strata[band]
        if len(cands) < need_n:
            raise RuntimeError(f"Insufficient clean candidates in {band}: {len(cands)} < {need_n}")
        rng.shuffle(cands)
        chosen = cands[:need_n]
        per_source[band] = len(chosen)
        for idx, it in enumerate(chosen):
            pid = f"{band}__{idx:03d}"
            gid = f"deepmath:{it['hash'][:16]}"
            diff_tag = f"{band}_d{it['difficulty']:.2f}"
            p_rows.append(
                {
                    "problem_id": pid,
                    "question_group_id": gid,
                    "source": band,
                    "difficulty_tag": diff_tag,
                    "topic": it["topic"],
                    "problem": it["problem"],
                }
            )
            k_rows.append({"problem_id": pid, "question_group_id": gid, "reference_answer": it["answer"]})

    p_path = DS_DIR / "problems.jsonl"
    k_path = DS_DIR / "answer_key.jsonl"
    p_path.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in p_rows) + "\n", encoding="utf-8")
    k_path.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in k_rows) + "\n", encoding="utf-8")

    manifest = {
        "dataset_name": "BlindDeepMath-100",
        "total_problems": len(p_rows),
        "per_source": per_source,
        "offsets_scanned": offsets_scanned,
        "overlap_count_with_existing_and_probe": 0,
        "dedup_checked_files": checked_files,
        "problems_sha256": _sha256_file(p_path),
        "answer_key_sha256": _sha256_file(k_path),
    }
    (DS_DIR / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[dm100] Built BlindDeepMath-100 -> {json.dumps(manifest, ensure_ascii=False)}", flush=True)
    return manifest


def _bundle_blind2026_90() -> None:
    ds_tr = collections.defaultdict(list)
    q_tr = collections.defaultdict(list)
    for l in (BLIND90_ROOT / "pools" / "deepseek-v4_1-flash" / "traces.jsonl").open(encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            ds_tr[r["problem_id"]].append(r)
    for l in (BLIND90_ROOT / "pools" / "qwen3_8-flash" / "traces.jsonl").open(encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            q_tr[r["problem_id"]].append(r)

    paired = {pid for pid in ds_tr if len(ds_tr[pid]) >= 4 and len(q_tr.get(pid, [])) >= 4}
    p_rows = [json.loads(l) for l in (BLIND90_ROOT / "dataset" / "problems.jsonl").open(encoding="utf-8") if l.strip()]
    k_rows = [json.loads(l) for l in (BLIND90_ROOT / "dataset" / "answer_key.jsonl").open(encoding="utf-8") if l.strip()]
    p90 = [r for r in p_rows if r["problem_id"] in paired]
    k90 = [r for r in k_rows if r["problem_id"] in paired]
    if len(p90) != 90:
        raise RuntimeError(f"Expected 90 paired Blind2026 problems, got {len(p90)}")

    p90_path = BLIND90_ROOT / "blind2026_90_problems.jsonl"
    k90_path = BLIND90_ROOT / "blind2026_90_answer_key.jsonl"
    p90_path.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in p90) + "\n", encoding="utf-8")
    k90_path.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in k90) + "\n", encoding="utf-8")

    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "prepare_prm_bundle.py"),
            "--problems",
            str(p90_path),
            "--answer-key",
            str(k90_path),
            "--pool",
            f"deepseek={BLIND90_ROOT / 'pools' / 'deepseek-v4_1-flash' / 'traces.jsonl'}",
            "--pool",
            f"qwen3_8={BLIND90_ROOT / 'pools' / 'qwen3_8-flash' / 'traces.jsonl'}",
            "--max-k",
            "4",
            "--out-dir",
            str(BLIND90_ROOT),
            "--prefix",
            "blind2026_90",
        ],
        check=True,
    )


def main() -> None:
    _write_preregistration_lock()
    _build_blind_deepmath100()
    _bundle_blind2026_90()


if __name__ == "__main__":
    main()
