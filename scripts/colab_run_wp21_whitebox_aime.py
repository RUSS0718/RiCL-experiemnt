"""Colab L4 white-box reasoning + token logprobs collector (v2 with anti-truncation guardrails).

Zero-leakage design: loads ONLY public HuggingFace math benchmarks
(``aime24``, ``aime25``, ``aime24_25``, or ``math500_l5``), never touches
reserve_80 or any local private benchmark file.

v2 Guardrails (preventing silent high-truncation runs):
  1. Strict untruncated extraction: ``finish_reason == "length"`` always sets
     ``extracted_answer = None`` and ``correct = False`` (no ghost integers).
  2. Mandatory Pilot Gate (``--pilot-gate-n 3``, ``--max-pilot-trunc-rate 0.25``,
     ``--min-pilot-valid-rate 0.70``): fails fast with exit code 2 and writes
     ``pilot_gate_failed.json`` if truncation exceeds threshold.
  3. Rolling Circuit Breaker (``--max-cum-trunc-rate 0.30`` for n >= 5): stops
     with exit code 3 while preserving completed checkpoints.
  4. Progressive wave schedule (e.g. ``--wave-schedule 16,32``): finishes full
     zero-padding ``H=16`` snapshot (``traces_wave16.jsonl.gz``) before seamlessly
     appending slots ``16..31`` for ``H=32`` without reloading vLLM weights.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import gc
import gzip
import hashlib
import inspect
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np


def _normalize_text_field(row: dict[str, Any], candidates: tuple[str, ...]) -> str | None:
    for key in candidates:
        if key in row and row[key] is not None:
            val = str(row[key]).strip()
            if val:
                return val
    return None


def _extract_last_boxed(text: str) -> str | None:
    """Extract content inside the last balanced \\boxed{...} or \\fbox{...}."""
    for token in ("\\boxed{", "\\fbox{"):
        idx = text.rfind(token)
        if idx == -1:
            continue
        start = idx + len(token)
        depth = 1
        pos = start
        n = len(text)
        while pos < n and depth > 0:
            ch = text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start:pos].strip()
            pos += 1
    return None


def _clean_latex_scalar(raw: str) -> str:
    s = raw.strip()
    s = s.replace("$", "").replace(",", "").replace(" ", "")
    s = re.sub(r"^\\text\{(.*)\}$", r"\1", s)
    s = re.sub(r"^\\mathrm\{(.*)\}$", r"\1", s)
    s = re.sub(r"^\\mathbf\{(.*)\}$", r"\1", s)
    s = s.rstrip(".!?:;")
    return s.strip()


def _normalize_aime_answer(raw: str | None) -> str | None:
    """Normalize an extracted or gold AIME answer into canonical integer string when valid."""
    if raw is None:
        return None
    cleaned = _clean_latex_scalar(raw)
    if not cleaned:
        return None
    if re.fullmatch(r"[+-]?\d+", cleaned):
        return str(int(cleaned))
    m_frac = re.fullmatch(r"\\(?:d|t)?frac\{([+-]?\d+)\}\{1\}", cleaned)
    if m_frac:
        return str(int(m_frac.group(1)))
    m_int = re.search(r"(?<![\d.])(\d{1,4})(?![\d.])", cleaned)
    if m_int and len(cleaned) <= 12:
        return str(int(m_int.group(1)))
    return cleaned


def _normalize_math_answer(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = _clean_latex_scalar(raw)
    return cleaned if cleaned else None


def extract_strict_answer(text: str, *, finish_reason: str, is_aime: bool) -> tuple[str | None, str | None]:
    """Extract answer strictly from non-truncated completions (never grab ghost ints on length-cutoff)."""
    if str(finish_reason) == "length":
        return None, None
    norm_fn = _normalize_aime_answer if is_aime else _normalize_math_answer

    boxed = _extract_last_boxed(text)
    if boxed is not None:
        return boxed, norm_fn(boxed)

    tail = text[-600:]
    if is_aime:
        for pat in (
            r"(?:final answer|the answer)\s*(?:is|=|:)\s*\$?([+-]?\d{1,4})\$?",
            r"(?:Answer|ANSWER)\s*(?:is|=|:)\s*\$?([+-]?\d{1,4})\$?",
        ):
            matches = re.findall(pat, tail, flags=re.IGNORECASE)
            if matches:
                raw = matches[-1]
                return raw, norm_fn(raw)
    return None, None


def load_public_benchmark(dataset_name: str) -> list[dict[str, Any]]:
    """Load public HuggingFace math benchmark (zero private-data contact)."""
    from datasets import Dataset, concatenate_datasets, get_dataset_config_names, load_dataset

    def _to_dataset(obj: Any) -> Dataset:
        if isinstance(obj, Dataset):
            return obj
        for sp in ("train", "test", "validation"):
            if sp in obj:
                return obj[sp]
        first_key = next(iter(obj.keys()))
        return obj[first_key]

    def _convert_aime(ds: Dataset, source: str) -> list[dict[str, Any]]:
        rows = [dict(r) for r in ds]
        out: list[dict[str, Any]] = []
        for idx, row in enumerate(rows):
            prob = _normalize_text_field(row, ("problem", "Problem", "question", "Question"))
            if not prob:
                raise ValueError(f"Missing problem text in {source}[{idx}]: keys={list(row.keys())}")
            ans_raw = _normalize_text_field(row, ("answer", "Answer"))
            if ans_raw is None:
                sol = _normalize_text_field(row, ("solution", "Solution"))
                if sol is not None:
                    ans_raw = _extract_last_boxed(sol)
            gold = _normalize_aime_answer(ans_raw)
            if gold is None:
                raise ValueError(f"Missing gold answer in {source}[{idx}]: raw={ans_raw!r}")
            orig_id = _normalize_text_field(row, ("ID", "id", "problem_id", "url")) or f"{source}_{idx:02d}"
            out.append(
                {
                    "problem_id": f"{source}__{idx:02d}",
                    "orig_id": orig_id,
                    "source": source,
                    "problem_index": idx,
                    "problem_text": prob,
                    "gold_answer_raw": ans_raw,
                    "gold_answer": gold,
                    "is_aime": True,
                }
            )
        return out

    if dataset_name in ("aime24", "aime24_25"):
        ds24 = _to_dataset(load_dataset("Maxwell-Jia/AIME_2024", split="train"))
        if len(ds24) != 30:
            raise RuntimeError(f"Expected 30 problems from Maxwell-Jia/AIME_2024, got {len(ds24)}")
        probs24 = _convert_aime(ds24, "aime2024")
        if dataset_name == "aime24":
            return probs24
    else:
        probs24 = []

    if dataset_name in ("aime25", "aime24_25"):
        ds25: Dataset | None = None
        try:
            configs = list(get_dataset_config_names("yentinglin/aime_2025"))
            if "default" in configs:
                ds25 = _to_dataset(load_dataset("yentinglin/aime_2025", "default"))
            elif len(configs) > 1:
                parts = [_to_dataset(load_dataset("yentinglin/aime_2025", cfg)) for cfg in sorted(configs)]
                ds25 = concatenate_datasets(parts)
            elif len(configs) == 1:
                ds25 = _to_dataset(load_dataset("yentinglin/aime_2025", configs[0]))
            else:
                ds25 = _to_dataset(load_dataset("yentinglin/aime_2025"))
        except (OSError, RuntimeError, ValueError, KeyError):
            ds25 = None
        if ds25 is None or len(ds25) != 30:
            ds25 = _to_dataset(load_dataset("math-ai/aime25"))
        if len(ds25) != 30:
            raise RuntimeError(f"Expected 30 problems from AIME_2025, got {len(ds25)}")
        probs25 = _convert_aime(ds25, "aime2025")
        if dataset_name == "aime25":
            return probs25
        return probs24 + probs25

    if dataset_name == "math500_l5":
        ds_m = _to_dataset(load_dataset("HuggingFaceH4/MATH-500", split="test"))
        out_m: list[dict[str, Any]] = []
        for row in ds_m:
            r = dict(row)
            lvl = r.get("level")
            if str(lvl).strip() not in ("5", "Level 5"):
                continue
            prob = _normalize_text_field(r, ("problem", "question"))
            ans_raw = _normalize_text_field(r, ("answer",))
            gold = _normalize_math_answer(ans_raw)
            if not prob or not gold:
                continue
            idx = len(out_m)
            out_m.append(
                {
                    "problem_id": f"math500_l5__{idx:03d}",
                    "orig_id": str(r.get("unique_id", f"math500_l5_{idx:03d}")),
                    "source": "math500_l5",
                    "problem_index": idx,
                    "problem_text": prob,
                    "gold_answer_raw": ans_raw,
                    "gold_answer": gold,
                    "is_aime": False,
                }
            )
        if not out_m:
            raise RuntimeError("No Level 5 problems found in HuggingFaceH4/MATH-500")
        return out_m

    raise ValueError(f"Unsupported --dataset {dataset_name!r}")


def _sliding_trailing_mean(arr: np.ndarray, window: int) -> np.ndarray:
    """Compute O(L) trailing window average over ``arr`` with window clamped at prefix start."""
    length = int(arr.shape[0])
    if length == 0:
        return np.zeros(0, dtype=np.float64)
    cs = np.concatenate(([0.0], np.cumsum(arr, dtype=np.float64)))
    idx = np.arange(length, dtype=np.int64)
    starts = np.maximum(0, idx - int(window) + 1)
    counts = (idx - starts + 1).astype(np.float64)
    return (cs[idx + 1] - cs[starts]) / counts


def _assert_finite_float(val: float, name: str) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite float in {name}: {val!r}")
    return f


def compute_deepconf_metrics(logprobs_steps: Any, logprobs_k: int) -> dict[str, Any]:
    """Compute DeepConf token/group confidence metrics & 64-tok bucketed min curves."""
    token_confs: list[float] = []
    top1_lps: list[float] = []
    k_cap = max(1, int(logprobs_k))

    if logprobs_steps:
        for step_dict in logprobs_steps:
            if not step_dict:
                continue
            vals: list[float] = []
            raw_iter = step_dict.values() if isinstance(step_dict, dict) else step_dict
            for item in raw_iter:
                lp = float(getattr(item, "logprob", item))
                if math.isfinite(lp):
                    vals.append(lp)
            if not vals:
                continue
            vals.sort(reverse=True)
            top_vals = vals[:k_cap]
            token_confs.append(-sum(top_vals) / float(len(top_vals)))
            top1_lps.append(top_vals[0])

    length = len(token_confs)
    if length == 0:
        return {
            "n_logprob_tokens": 0,
            "trace_avg_conf": 0.0,
            "tail_conf_2048": 0.0,
            "lowest_group_conf_w2048": 0.0,
            "lowest_group_conf_w2048_fullwin": 0.0,
            "bottom10_group_conf_w2048": 0.0,
            "lowest_group_conf_w512": 0.0,
            "lowest_group_conf_w128": 0.0,
            "top1_logprob_mean": 0.0,
            "curve_stride_tokens": 64,
            "conf_min_curve_w2048_s64": [],
            "conf_min_curve_w512_s64": [],
            "conf_mean_curve_raw_s64": [],
        }

    c = np.asarray(token_confs, dtype=np.float64)
    top1_arr = np.asarray(top1_lps, dtype=np.float64)

    g_2048 = _sliding_trailing_mean(c, 2048)
    g_512 = _sliding_trailing_mean(c, 512)
    g_128 = _sliding_trailing_mean(c, 128)

    trace_avg = _assert_finite_float(float(np.mean(c)), "trace_avg_conf")
    tail_2048 = _assert_finite_float(float(np.mean(c[-2048:])), "tail_conf_2048")
    low_2048 = _assert_finite_float(float(np.min(g_2048[min(length - 1, 63) :])), "lowest_group_conf_w2048")
    low_2048_full = _assert_finite_float(
        float(np.min(g_2048[2047:])) if length >= 2048 else trace_avg,
        "lowest_group_conf_w2048_fullwin",
    )
    bottom_n = max(1, math.ceil(0.10 * length))
    bottom10_2048 = _assert_finite_float(
        float(np.mean(np.sort(g_2048)[:bottom_n])),
        "bottom10_group_conf_w2048",
    )
    low_512 = _assert_finite_float(float(np.min(g_512[min(length - 1, 63) :])), "lowest_group_conf_w512")
    low_128 = _assert_finite_float(float(np.min(g_128[min(length - 1, 31) :])), "lowest_group_conf_w128")
    top1_mean = _assert_finite_float(float(np.mean(top1_arr)), "top1_logprob_mean")

    stride = 64
    curve_w2048 = [
        round(_assert_finite_float(float(np.min(g_2048[s : s + stride])), "curve_w2048"), 4)
        for s in range(0, length, stride)
    ]
    curve_w512 = [
        round(_assert_finite_float(float(np.min(g_512[s : s + stride])), "curve_w512"), 4)
        for s in range(0, length, stride)
    ]
    curve_raw = [
        round(_assert_finite_float(float(np.mean(c[s : s + stride])), "curve_raw"), 4)
        for s in range(0, length, stride)
    ]

    return {
        "n_logprob_tokens": length,
        "trace_avg_conf": round(trace_avg, 6),
        "tail_conf_2048": round(tail_2048, 6),
        "lowest_group_conf_w2048": round(low_2048, 6),
        "lowest_group_conf_w2048_fullwin": round(low_2048_full, 6),
        "bottom10_group_conf_w2048": round(bottom10_2048, 6),
        "lowest_group_conf_w512": round(low_512, 6),
        "lowest_group_conf_w128": round(low_128, 6),
        "top1_logprob_mean": round(top1_mean, 6),
        "curve_stride_tokens": stride,
        "conf_min_curve_w2048_s64": curve_w2048,
        "conf_min_curve_w512_s64": curve_w512,
        "conf_mean_curve_raw_s64": curve_raw,
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _format_prompt(tokenizer: Any, problem_text: str, *, enable_thinking: bool = True) -> str:
    user_msg = (
        f"{problem_text.strip()}\n\n"
        "Please reason step by step, and put your final answer within \\boxed{}."
    )
    messages = [{"role": "user", "content": user_msg}]
    try:
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=bool(enable_thinking),
            )
        )
    except TypeError:
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )


def _build_vllm_engine(args: argparse.Namespace) -> tuple[Any, Any, str]:
    from vllm import LLM, EngineArgs

    llm_params = set(inspect.signature(LLM.__init__).parameters.keys())
    engine_params = set(inspect.signature(EngineArgs.__init__).parameters.keys())
    supported_params = llm_params | engine_params
    has_kwargs = "kwargs" in llm_params
    kv_candidates = [str(args.kv_cache_dtype)]
    if "auto" not in kv_candidates:
        kv_candidates.append("auto")

    last_err: Exception | None = None
    for kv_dtype in kv_candidates:
        kwargs: dict[str, Any] = {
            "model": args.model,
            "dtype": str(args.dtype),
            "enable_prefix_caching": True,
            "max_num_seqs": int(args.max_num_seqs),
            "max_model_len": int(args.max_model_len),
            "gpu_memory_utilization": float(args.gpu_memory_utilization),
            "trust_remote_code": True,
        }
        if has_kwargs or "kv_cache_dtype" in supported_params:
            kwargs["kv_cache_dtype"] = kv_dtype
        if has_kwargs or "max_logprobs" in supported_params:
            kwargs["max_logprobs"] = max(20, int(args.logprobs_k))
        try:
            llm = LLM(**kwargs)
            tok = llm.get_tokenizer()
            return llm, tok, kv_dtype
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"[warn] LLM init failed with kv_cache_dtype={kv_dtype}: {exc}", flush=True)
    raise RuntimeError(f"Unable to initialize vLLM engine for {args.model}: {last_err}")


def _load_existing_slots(traces_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Load existing trace slots grouped by problem_id, preserving contiguous slot prefixes."""
    by_pid: dict[str, dict[int, dict[str, Any]]] = collections.defaultdict(dict)
    if not traces_path.is_file():
        return {}
    with traces_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            pid = str(rec["problem_id"])
            slot = int(rec["slot_idx"])
            by_pid[pid][slot] = rec

    cleaned: dict[str, list[dict[str, Any]]] = {}
    needs_rewrite = False
    for pid, slot_map in sorted(by_pid.items()):
        # Keep longest contiguous prefix 0..m-1
        m = 0
        while m in slot_map:
            m += 1
        if m != len(slot_map):
            needs_rewrite = True
        if m > 0:
            cleaned[pid] = [slot_map[i] for i in range(m)]
        else:
            needs_rewrite = True

    if needs_rewrite:
        tmp = traces_path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as out_fh:
            for pid in sorted(cleaned):
                for rec in cleaned[pid]:
                    out_fh.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
            out_fh.flush()
            os.fsync(out_fh.fileno())
        os.replace(tmp, traces_path)
    return cleaned


def _compute_live_telemetry(records_by_pid: dict[str, list[dict[str, Any]]], *, min_slots: int) -> dict[str, Any]:
    """Compute strict non-truncated accuracy, truncation, length quantiles, and W2 competition telemetry."""
    done_pids = [pid for pid, recs in records_by_pid.items() if len(recs) >= min_slots]
    if not done_pids:
        return {
            "n_problems": 0,
            "n_traces": 0,
            "trunc_rate_cum": 0.0,
            "valid_stop_rate_cum": 0.0,
            "strict_pass1_acc": 0.0,
            "strict_maj_acc": 0.0,
            "w2_nonzero_prob_rate": 0.0,
            "stop_p50_tok": 0,
            "stop_p90_tok": 0,
            "avg_out_tok": 0.0,
        }

    p1_hits = 0
    maj_hits = 0
    w2_gt0_probs = 0
    all_tr: list[dict[str, Any]] = []
    stop_lens: list[int] = []
    n_trunc = 0
    n_valid_stop = 0

    for pid in done_pids:
        recs = sorted(records_by_pid[pid], key=lambda r: int(r["slot_idx"]))[:min_slots]
        all_tr.extend(recs)
        if str(recs[0].get("finish_reason", "")) != "length" and bool(recs[0].get("correct", False)):
            p1_hits += 1
        counts: collections.Counter[str] = collections.Counter()
        for r in recs:
            is_len = str(r.get("finish_reason", "")) == "length"
            if is_len:
                n_trunc += 1
            else:
                stop_lens.append(int(r.get("output_tokens", 0)))
                ans = r.get("extracted_answer")
                if ans is not None:
                    n_valid_stop += 1
                    counts[str(ans)] += 1
        gold = str(recs[0]["gold_answer"])
        if counts and counts.most_common(1)[0][0] == gold:
            maj_hits += 1
        if len(counts) >= 2:
            w2_gt0_probs += 1

    n_p = len(done_pids)
    n_t = len(all_tr)
    stop_lens_sorted = sorted(stop_lens)
    p50 = stop_lens_sorted[len(stop_lens_sorted) // 2] if stop_lens_sorted else 0
    p90 = stop_lens_sorted[min(len(stop_lens_sorted) - 1, int(0.9 * len(stop_lens_sorted)))] if stop_lens_sorted else 0
    avg_tok = sum(int(r.get("output_tokens", 0)) for r in all_tr) / max(1, n_t)

    return {
        "n_problems": n_p,
        "n_traces": n_t,
        "trunc_rate_cum": round(n_trunc / max(1, n_t), 6),
        "valid_stop_rate_cum": round(n_valid_stop / max(1, n_t), 6),
        "strict_pass1_acc": round(p1_hits / n_p, 6),
        "strict_maj_acc": round(maj_hits / n_p, 6),
        "w2_nonzero_prob_rate": round(w2_gt0_probs / n_p, 6),
        "stop_p50_tok": int(p50),
        "stop_p90_tok": int(p90),
        "avg_out_tok": round(avg_tok, 1),
    }


def _pack_wave_snapshot(run_dir: Path, records_by_pid: dict[str, list[dict[str, Any]]], wave_h: int) -> dict[str, Any]:
    """Write gzip snapshot containing exact ``0..wave_h-1`` slots across all completed problems."""
    gz_path = run_dir / f"traces_wave{wave_h}.jsonl.gz"
    h_raw = hashlib.sha256()
    n_lines = 0
    with gzip.open(gz_path, "wb", compresslevel=6) as f_out:
        for pid in sorted(records_by_pid):
            recs = sorted(records_by_pid[pid], key=lambda r: int(r["slot_idx"]))[:wave_h]
            if len(recs) < wave_h:
                continue
            for r in recs:
                line_b = (json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
                h_raw.update(line_b)
                f_out.write(line_b)
                n_lines += 1
    h_gz = hashlib.sha256(gz_path.read_bytes()).hexdigest()
    meta = {
        "wave_h": wave_h,
        "gz_path": str(gz_path),
        "n_lines": n_lines,
        "gz_bytes": gz_path.stat().st_size,
        "raw_sha256": h_raw.hexdigest(),
        "gz_sha256": h_gz,
        "created_utc": dt.datetime.now(dt.UTC).isoformat(),
    }
    _atomic_write_json(run_dir / f"wave_{wave_h}_complete.json", meta)
    return meta


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect white-box DeepConf token logprobs with anti-truncation guardrails.")
    p.add_argument("--model", default="Qwen/Qwen3-8B-FP8")
    p.add_argument("--model-tag", default=None)
    p.add_argument("--dataset", default="aime24", choices=["aime24", "aime25", "aime24_25", "math500_l5"])
    p.add_argument("--out-dir", default="/content/whitebox_runs")
    p.add_argument("--n-samples", type=int, default=32)
    p.add_argument("--wave-schedule", default="16,32", help="Comma-separated progressive slot targets (e.g. '16,32')")
    p.add_argument("--max-tokens", type=int, default=24576)
    p.add_argument("--max-model-len", type=int, default=26624)
    p.add_argument("--max-num-seqs", type=int, default=16)
    p.add_argument("--max-chunk-n", type=int, default=8, help="Max traces per llm.generate call to cap logprob RAM")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--logprobs-k", type=int, default=20)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    p.add_argument("--dtype", default="auto")
    p.add_argument("--kv-cache-dtype", default="fp8")
    p.add_argument("--disable-thinking", action="store_true")
    p.add_argument("--pilot-gate-n", type=int, default=3)
    p.add_argument("--max-pilot-trunc-rate", type=float, default=0.25)
    p.add_argument("--min-pilot-valid-rate", type=float, default=0.70)
    p.add_argument("--max-cum-trunc-rate", type=float, default=0.30)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    waves = [int(x.strip()) for x in str(args.wave_schedule).split(",") if x.strip()]
    if not waves:
        waves = [int(args.n_samples)]
    waves = sorted(set(waves))

    model_tag = args.model_tag or args.model.split("/")[-1].lower().replace("-", "_").replace(".", "_")
    run_dir = Path(args.out_dir) / model_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    traces_path = run_dir / "traces.jsonl"
    status_path = run_dir / "status.json"

    problems = load_public_benchmark(str(args.dataset))
    if args.limit is not None:
        problems = problems[: int(args.limit)]
    target_problems = len(problems)

    records_by_pid: dict[str, list[dict[str, Any]]] = {}
    if args.resume and traces_path.is_file():
        records_by_pid = _load_existing_slots(traces_path)
    elif not args.resume and traces_path.is_file():
        traces_path.unlink()

    print(
        f"[wb-v2] model={args.model} tag={model_tag} dataset={args.dataset} "
        f"n_probs={target_problems} waves={waves} max_tokens={args.max_tokens} "
        f"pilot_gate=({args.pilot_gate_n}, max_trunc={args.max_pilot_trunc_rate}, min_valid={args.min_pilot_valid_rate})",
        flush=True,
    )

    from vllm import SamplingParams

    t_init0 = time.perf_counter()
    llm, tokenizer, kv_dtype_used = _build_vllm_engine(args)
    init_s = time.perf_counter() - t_init0
    print(f"[wb-v2] engine ready in {init_s:.1f}s (kv_cache_dtype={kv_dtype_used})", flush=True)

    run_t0 = time.perf_counter()
    session_out_tokens = 0
    prior_out_tokens = sum(int(r["output_tokens"]) for recs in records_by_pid.values() for r in recs)
    pilot_gate_checked = (run_dir / "pilot_gate_passed.json").is_file()

    for wave_h in waves:
        wave_t0 = time.perf_counter()
        wave_session_probs = 0
        print(f"[wb-v2] === Starting Wave H={wave_h} ===", flush=True)

        for prob in problems:
            pid = str(prob["problem_id"])
            existing = records_by_pid.get(pid, [])
            m_have = len(existing)
            if m_have >= wave_h:
                continue

            need = wave_h - m_have
            prompt_str = _format_prompt(tokenizer, str(prob["problem_text"]), enable_thinking=(not args.disable_thinking))
            prompt_toks = len(tokenizer.encode(prompt_str))
            eff_max_toks = min(int(args.max_tokens), max(256, int(args.max_model_len) - prompt_toks - 16))

            chunk_cap = max(1, int(args.max_chunk_n))
            new_recs: list[dict[str, Any]] = []
            prob_out_toks = 0
            last_trunc = 0
            prob_wall_s = 0.0
            cur_slot = m_have
            remaining_need = need
            while remaining_need > 0:
                sub_n = min(chunk_cap, remaining_need)
                sp = SamplingParams(
                    n=sub_n,
                    temperature=float(args.temperature),
                    top_p=float(args.top_p),
                    top_k=int(args.top_k),
                    max_tokens=eff_max_toks,
                    logprobs=int(args.logprobs_k),
                    seed=202604 + int(prob["problem_index"]) + cur_slot * 1000 + (0 if prob["source"] == "aime2024" else 100),
                )
                t_p0 = time.perf_counter()
                outputs = llm.generate([prompt_str], sp, use_tqdm=False)
                chunk_wall_s = time.perf_counter() - t_p0
                prob_wall_s += chunk_wall_s
                req_out = outputs[0]

                chunk_recs: list[dict[str, Any]] = []
                for j, comp in enumerate(req_out.outputs):
                    slot_idx = cur_slot + j
                    text = comp.text or ""
                    fin_reason = str(getattr(comp, "finish_reason", ""))
                    if fin_reason == "length":
                        last_trunc += 1
                    raw_ans, norm_ans = extract_strict_answer(text, finish_reason=fin_reason, is_aime=bool(prob["is_aime"]))
                    gold = str(prob["gold_answer"])
                    is_correct = bool(fin_reason != "length" and norm_ans is not None and norm_ans == gold)
                    out_toks = len(getattr(comp, "token_ids", []) or [])
                    prob_out_toks += out_toks
                    conf_metrics = compute_deepconf_metrics(getattr(comp, "logprobs", None), int(args.logprobs_k))

                    rec: dict[str, Any] = {
                        "model": args.model,
                        "model_tag": model_tag,
                        "dtype": str(args.dtype),
                        "kv_cache_dtype": kv_dtype_used,
                        "max_tokens_cfg": int(args.max_tokens),
                        "problem_id": pid,
                        "orig_id": str(prob["orig_id"]),
                        "source": str(prob["source"]),
                        "problem_index": int(prob["problem_index"]),
                        "slot_idx": int(slot_idx),
                        "gold_answer": gold,
                        "extracted_raw": raw_ans,
                        "extracted_answer": norm_ans,
                        "correct": is_correct,
                        "finish_reason": fin_reason,
                        "prompt_tokens": int(prompt_toks),
                        "output_tokens": int(out_toks),
                        "prob_wall_s": round(float(chunk_wall_s), 3),
                        "answer_tail_snippet": text[-400:],
                        **conf_metrics,
                    }
                    chunk_recs.append(rec)
                del outputs, req_out
                gc.collect()

                with traces_path.open("a", encoding="utf-8") as t_fh:
                    for rec in chunk_recs:
                        t_fh.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
                    t_fh.flush()
                    os.fsync(t_fh.fileno())
                new_recs.extend(chunk_recs)
                cur_slot += sub_n
                remaining_need -= sub_n

            records_by_pid.setdefault(pid, []).extend(new_recs)
            session_out_tokens += prob_out_toks
            wave_session_probs += 1

            tel = _compute_live_telemetry(records_by_pid, min_slots=wave_h)
            elapsed_s = time.perf_counter() - run_t0
            wave_elapsed = time.perf_counter() - wave_t0
            avg_sec_wave = wave_elapsed / max(1, wave_session_probs)
            rem_wave_probs = max(0, target_problems - int(tel["n_problems"]))
            eta_wave = avg_sec_wave * rem_wave_probs
            avg_tok_s = session_out_tokens / max(1e-6, elapsed_s)
            trunc_last = round(last_trunc / max(1, need), 4)

            status_payload = {
                "schema_version": "wp21_whitebox_v2",
                "model": args.model,
                "model_tag": model_tag,
                "dataset": str(args.dataset),
                "dtype": str(args.dtype),
                "kv_cache_dtype": kv_dtype_used,
                "max_tokens": int(args.max_tokens),
                "max_model_len": int(args.max_model_len),
                "init_s": round(init_s, 2),
                "wave_schedule": waves,
                "active_wave_h": wave_h,
                "completed_problems_in_wave": int(tel["n_problems"]),
                "target_problems": target_problems,
                "last_problem_id": pid,
                "last_problem_wall_s": round(prob_wall_s, 2),
                "last_problem_out_tokens": prob_out_toks,
                "trunc_rate_last": trunc_last,
                **tel,
                "total_output_tokens": prior_out_tokens + session_out_tokens,
                "elapsed_s": round(elapsed_s, 2),
                "avg_tok_per_s": round(avg_tok_s, 2),
                "avg_sec_per_problem_wave": round(avg_sec_wave, 2),
                "eta_wave_s": round(eta_wave, 1),
                "pilot_gate_passed": pilot_gate_checked,
                "updated_utc": dt.datetime.now(dt.UTC).isoformat(),
            }
            _atomic_write_json(status_path, status_payload)
            print(
                f"[wb-v2 H={wave_h} {tel['n_problems']}/{target_problems}] {pid} | "
                f"wall={prob_wall_s:.1f}s out={prob_out_toks} tok/s={avg_tok_s:.1f} eta_w={eta_wave/60:.1f}m | "
                f"trunc={trunc_last:.1%}(cum={tel['trunc_rate_cum']:.1%}) valid={tel['valid_stop_rate_cum']:.1%} "
                f"p50/p90={tel['stop_p50_tok']}/{tel['stop_p90_tok']} | "
                f"p1={tel['strict_pass1_acc']:.3f} maj={tel['strict_maj_acc']:.3f} w2>0={tel['w2_nonzero_prob_rate']:.2f}",
                flush=True,
            )

            # Guardrail 1: Mandatory Pilot Gate on Wave 1
            if (not pilot_gate_checked) and wave_h == waves[0] and int(tel["n_problems"]) >= int(args.pilot_gate_n):
                passed = (
                    float(tel["trunc_rate_cum"]) <= float(args.max_pilot_trunc_rate) + 1e-12
                    and float(tel["valid_stop_rate_cum"]) >= float(args.min_pilot_valid_rate) - 1e-12
                )
                gate_report = {
                    **status_payload,
                    "gate_max_trunc": float(args.max_pilot_trunc_rate),
                    "gate_min_valid": float(args.min_pilot_valid_rate),
                    "est_wave_first_hours": round((avg_sec_wave * target_problems) / 3600.0, 2),
                    "passed": passed,
                }
                _atomic_write_json(run_dir / "pilot_gate_report.json", gate_report)
                if not passed:
                    _atomic_write_json(run_dir / "pilot_gate_failed.json", gate_report)
                    print(
                        f"[PILOT GATE FAILED] trunc_rate_cum={tel['trunc_rate_cum']:.3f} > {args.max_pilot_trunc_rate} "
                        f"OR valid_stop_rate_cum={tel['valid_stop_rate_cum']:.3f} < {args.min_pilot_valid_rate}. "
                        "Aborting cleanly with exit code 2!",
                        flush=True,
                    )
                    return 2
                pilot_gate_checked = True
                _atomic_write_json(run_dir / "pilot_gate_passed.json", gate_report)
                print(
                    f"[PILOT GATE PASSED] n={tel['n_problems']} trunc={tel['trunc_rate_cum']:.1%} "
                    f"valid={tel['valid_stop_rate_cum']:.1%} maj={tel['strict_maj_acc']:.3f} "
                    f"w2>0={tel['w2_nonzero_prob_rate']:.2f} est_wave_h={gate_report['est_wave_first_hours']}h",
                    flush=True,
                )

            # Guardrail 2: Rolling Circuit Breaker after n >= 5
            if (
                int(tel["n_problems"]) >= max(5, int(args.pilot_gate_n) + 2)
                and float(tel["trunc_rate_cum"]) > float(args.max_cum_trunc_rate) + 1e-12
            ):
                _atomic_write_json(run_dir / "circuit_breaker_triggered.json", status_payload)
                print(
                    f"[CIRCUIT BREAKER] cum trunc={tel['trunc_rate_cum']:.3f} > {args.max_cum_trunc_rate}. "
                    "Stopping cleanly with exit code 3!",
                    flush=True,
                )
                return 3

        snap = _pack_wave_snapshot(run_dir, records_by_pid, wave_h)
        print(
            f"[wb-v2] === Wave H={wave_h} COMPLETE: {snap['n_lines']} traces, {snap['gz_bytes']} B -> {snap['gz_path']} ===",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
