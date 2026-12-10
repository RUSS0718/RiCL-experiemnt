"""Step 2 AutoDL single-GPU BF16 scorer for WP-14 BlindHard-112.

Scores all valid traces on the exact same GPU under BF16 / sdpa / max_len=4096:
  1) Qwen2.5-Math-PRM-7B base -> blind_hard_stage0_scores.jsonl (p_zs)
  2) Qwen2.5-Math-PRM-7B + lora_full310_ep1 -> blind_hard_stage2b_scores.jsonl (p_adapt / locked PACT-1Pass)
  3) Gen-Verse/ReasonFlux-PRM-1.5B -> blind_hard_rf15b_scores.jsonl
  4) Gen-Verse/ReasonFlux-PRM-7B -> blind_hard_rf7b_scores.jsonl
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse
import gc
import gzip
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download, snapshot_download
from peft import PeftModel
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

STEP_SEP = "<extra_0>"
QWEN_REPO = "Qwen/Qwen2.5-Math-PRM-7B"
RF15B_REPO = "Gen-Verse/ReasonFlux-PRM-1.5B"
RF7B_REPO = "Gen-Verse/ReasonFlux-PRM-7B"
SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."


def _get_attn_impl() -> str:
    try:
        import flash_attn  # noqa: F401

        return "flash_attention_2"
    except Exception:
        return "sdpa"


def _load_bundle(gz_path: Path) -> tuple[dict[str, str], list[Any]]:
    with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
        raw = json.load(fh)
    return raw["p"], raw["i"]


def _head_tail_truncate(ids: list[int], max_len: int) -> tuple[list[int], bool]:
    if len(ids) <= max_len:
        return ids, False
    hl = min(512, max_len // 4)
    return ids[:hl] + ids[-(max_len - hl) :], True


def _latency_summary(out_path: Path) -> dict[str, Any]:
    lats = [float(json.loads(l)["latency_ms"]) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not lats:
        return {"n": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    arr = np.asarray(lats, dtype=np.float64)
    return {
        "n": int(len(lats)),
        "mean_ms": round(float(np.mean(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
    }


def _resolve_model_dir(local_dir: Path, repo_id: str, max_workers: int = 4) -> str:
    marker = local_dir / ".download_complete"
    if marker.exists():
        return str(local_dir)
    path = snapshot_download(repo_id, local_dir=str(local_dir), max_workers=max_workers)
    marker.write_text("ok\n", encoding="utf-8")
    return path


def _score_step_prm(
    model: Any,
    tok: Any,
    gz_path: Path,
    out_path: Path,
    *,
    max_len: int = 4096,
    use_system_prompt: bool = True,
    is_s2b: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    probs_map, items = _load_bundle(gz_path)
    if limit is not None:
        items = items[:limit]

    step_sep_id = tok.encode(STEP_SEP, add_special_tokens=False)[-1]
    done: set[str] = set()
    if limit is None and out_path.exists():
        done = {str(json.loads(l)["trace_key"]) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()}
        if len(done) == len(items):
            print(f"[skip] {out_path.name} complete ({len(done)})", flush=True)
            return _latency_summary(out_path)

    t0 = time.time()
    mode = "a" if limit is None else "w"
    with out_path.open(mode, encoding="utf-8") as fout:
        for idx, (tk, pid, steps) in enumerate(items):
            if limit is None and tk in done:
                continue
            marked = STEP_SEP.join(steps) + STEP_SEP
            msgs = []
            if use_system_prompt:
                msgs.append({"role": "system", "content": SYSTEM_PROMPT})
            msgs.extend([{"role": "user", "content": probs_map[pid]}, {"role": "assistant", "content": marked}])
            conv_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            ids = tok.encode(conv_str, add_special_tokens=False)
            n_raw = len(ids)
            ids, trunc = _head_tail_truncate(ids, max_len=max_len)
            seps = [p for p, t in enumerate(ids) if t == step_sep_id]
            if not seps:
                ids[-2] = step_sep_id
                seps = [len(ids) - 2]

            inp = torch.tensor(ids, dtype=torch.long).unsqueeze(0).cuda(non_blocking=True)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            with torch.inference_mode():
                out = model(input_ids=inp, use_cache=False, return_dict=True) if not is_s2b else model(input_ids=inp, use_cache=False, return_dict=True)
                logits = out[0] if isinstance(out, (tuple, list)) else (out.logits if hasattr(out, "logits") else out[0])
                lg = logits[0, seps].float()
                probs = F.softmax(lg, dim=-1)[:, 1].cpu().tolist()
                margins = (lg[:, 1] - lg[:, 0]).cpu().tolist()
            torch.cuda.synchronize()
            lat = (time.perf_counter() - ts) * 1000.0

            sc = [max(1e-6, min(1.0 - 1e-6, float(x))) for x in probs]
            row: dict[str, Any] = {
                "trace_key": tk,
                "prm_min": round(min(sc), 6),
                "prm_geo": round(math.exp(sum(math.log(s) for s in sc) / len(sc)), 6),
                "prm_mean": round(sum(sc) / len(sc), 6),
                "prm_last": round(sc[-1], 6),
                "prm_prod": round(math.exp(sum(math.log(s) for s in sc)), 6),
                "n_steps": len(sc),
                "n_tokens": n_raw,
                "token_truncated": bool(trunc),
                "step_scores": [round(s, 4) for s in sc],
                "latency_ms": round(lat, 2),
            }
            if is_s2b:
                m_last = float(margins[-1])
                row["ep1_prob"] = round(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, m_last)))), 6)
                row["ep1_margin"] = round(m_last, 6)
            fout.write(json.dumps(row) + "\n")
            if (idx + 1) % 200 == 0 or (idx + 1) == len(items):
                fout.flush()
                print(f"[{out_path.name}] {idx + 1}/{len(items)} elapsed={time.time() - t0:.1f}s", flush=True)

    return _latency_summary(out_path) if limit is None else {"n": len(items)}


def _score_rf15b(
    base_model: Any,
    reward_head: nn.Linear,
    tok: Any,
    gz_path: Path,
    out_path: Path,
    *,
    max_len: int = 4096,
    limit: int | None = None,
) -> dict[str, Any]:
    probs_map, items = _load_bundle(gz_path)
    if limit is not None:
        items = items[:limit]

    done: set[str] = set()
    if limit is None and out_path.exists():
        done = {str(json.loads(l)["trace_key"]) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()}
        if len(done) == len(items):
            print(f"[skip] {out_path.name} complete ({len(done)})", flush=True)
            return _latency_summary(out_path)

    t0 = time.time()
    mode = "a" if limit is None else "w"
    with out_path.open(mode, encoding="utf-8") as fout:
        for idx, (tk, pid, steps) in enumerate(items):
            if limit is None and tk in done:
                continue
            text = probs_map[pid] + "\n\n" + "\n\n".join(steps)
            ids = tok.encode(text, add_special_tokens=True)
            n_raw = len(ids)
            ids, trunc = _head_tail_truncate(ids, max_len=max_len)

            inp = torch.tensor(ids, dtype=torch.long).unsqueeze(0).cuda(non_blocking=True)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            with torch.inference_mode():
                out = base_model.model(input_ids=inp, use_cache=False, return_dict=True)
                last_h = out.last_hidden_state[0, -1].float()
                logit = float(reward_head(last_h).squeeze(-1).item())
                prob = max(1e-6, min(1.0 - 1e-6, 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, logit))))))
            torch.cuda.synchronize()
            lat = (time.perf_counter() - ts) * 1000.0

            row = {
                "trace_key": tk,
                "prm_min": round(prob, 6),
                "prm_geo": round(prob, 6),
                "prm_mean": round(prob, 6),
                "prm_last": round(prob, 6),
                "prm_prod": round(prob, 6),
                "raw_logit": round(logit, 6),
                "n_steps": len(steps),
                "n_tokens": n_raw,
                "token_truncated": bool(trunc),
                "latency_ms": round(lat, 2),
            }
            fout.write(json.dumps(row) + "\n")
            if (idx + 1) % 200 == 0 or (idx + 1) == len(items):
                fout.flush()
                print(f"[{out_path.name}] {idx + 1}/{len(items)} elapsed={time.time() - t0:.1f}s", flush=True)

    return _latency_summary(out_path) if limit is None else {"n": len(items)}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _parse_bundles(bundle_args: list[str] | None, fallback_gz: Path) -> list[tuple[str, Path]]:
    if not bundle_args:
        return [("blind_hard", fallback_gz)]
    out: list[tuple[str, Path]] = []
    for spec in bundle_args:
        if "=" not in spec:
            raise ValueError(f"Invalid --bundle spec {spec!r}; expected name=path")
        name, p_str = spec.split("=", 1)
        out.append((name.strip(), Path(p_str.strip())))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Score WP-14 blind bundles on a single AutoDL >=24GB GPU.")
    parser.add_argument("--input-gz", type=Path, default=Path("/root/autodl-tmp/wp14_blind/blind_hard_prm_inputs.json.gz"))
    parser.add_argument(
        "--bundle",
        action="append",
        default=None,
        help="Bundle spec as name=path/to/prm_inputs.json.gz (repeatable; scores all bundles in single model load)",
    )
    parser.add_argument("--lora-dir", type=Path, default=Path("/root/autodl-tmp/wp14_blind/lora_full310_ep1"))
    parser.add_argument("--out-dir", type=Path, default=Path("/root/autodl-tmp/wp14_blind/scores"))
    parser.add_argument("--models-root", type=Path, default=Path("/root/autodl-tmp/models"))
    parser.add_argument("--max-len", type=int, default=4096)
    args = parser.parse_args()

    bundles = _parse_bundles(args.bundle, args.input_gz)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.models_root.mkdir(parents=True, exist_ok=True)

    lora_weights = args.lora_dir / "adapter_model.safetensors"
    if not lora_weights.exists():
        raise FileNotFoundError(f"Missing LoRA weights at {lora_weights}")
    lora_sha256 = _sha256_file(lora_weights)

    attn_impl = _get_attn_impl()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[wp14-gpu] GPU={gpu_name}, attn_impl={attn_impl}, max_len={args.max_len}, bundles={[b[0] for b in bundles]}", flush=True)
    timing: dict[str, Any] = {
        "gpu_name": gpu_name,
        "dtype": "bfloat16",
        "attn_impl": attn_impl,
        "max_len": args.max_len,
        "lora_adapter_sha256": lora_sha256,
        "bundles": {bname: {} for bname, _ in bundles},
    }

    first_gz = bundles[0][1]

    # 1. Qwen2.5-Math-PRM-7B base (p_zs) + LoRA lora_full310_ep1 (p_adapt / PACT-1Pass)
    qwen_dir = _resolve_model_dir(args.models_root / "Qwen2.5-Math-PRM-7B", QWEN_REPO, max_workers=4)
    tok_q = AutoTokenizer.from_pretrained(qwen_dir, trust_remote_code=True)
    m_q = AutoModel.from_pretrained(qwen_dir, torch_dtype=torch.bfloat16, attn_implementation=attn_impl, trust_remote_code=True).cuda().eval()
    _score_step_prm(m_q, tok_q, first_gz, args.out_dir / "_warmup_q.jsonl", max_len=args.max_len, use_system_prompt=True, is_s2b=False, limit=4)
    for bname, gz_p in bundles:
        timing["bundles"][bname]["stage0_p_zs"] = _score_step_prm(
            m_q, tok_q, gz_p, args.out_dir / f"{bname}_stage0_scores.jsonl", max_len=args.max_len, use_system_prompt=True, is_s2b=False
        )

    m_s2b = PeftModel.from_pretrained(m_q, str(args.lora_dir)).cuda().eval()
    _score_step_prm(m_s2b, tok_q, first_gz, args.out_dir / "_warmup_s2b.jsonl", max_len=args.max_len, use_system_prompt=True, is_s2b=True, limit=4)
    for bname, gz_p in bundles:
        timing["bundles"][bname]["stage2b_p_adapt"] = _score_step_prm(
            m_s2b, tok_q, gz_p, args.out_dir / f"{bname}_stage2b_scores.jsonl", max_len=args.max_len, use_system_prompt=True, is_s2b=True
        )
    del m_s2b, m_q
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Gen-Verse/ReasonFlux-PRM-7B
    rf7_dir = _resolve_model_dir(args.models_root / "ReasonFlux-PRM-7B", RF7B_REPO, max_workers=4)
    tok_rf7 = AutoTokenizer.from_pretrained(rf7_dir, trust_remote_code=True)
    m_rf7 = AutoModel.from_pretrained(rf7_dir, torch_dtype=torch.bfloat16, attn_implementation=attn_impl, trust_remote_code=True).cuda().eval()
    _score_step_prm(m_rf7, tok_rf7, first_gz, args.out_dir / "_warmup_rf7b.jsonl", max_len=args.max_len, use_system_prompt=False, is_s2b=False, limit=4)
    for bname, gz_p in bundles:
        timing["bundles"][bname]["rf7b"] = _score_step_prm(
            m_rf7, tok_rf7, gz_p, args.out_dir / f"{bname}_rf7b_scores.jsonl", max_len=args.max_len, use_system_prompt=False, is_s2b=False
        )
    del m_rf7
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Gen-Verse/ReasonFlux-PRM-1.5B
    rf15_dir = _resolve_model_dir(args.models_root / "ReasonFlux-PRM-1.5B", RF15B_REPO, max_workers=2)
    tok_rf15 = AutoTokenizer.from_pretrained(rf15_dir, trust_remote_code=True)
    m_rf15 = AutoModelForCausalLM.from_pretrained(rf15_dir, torch_dtype=torch.bfloat16, attn_implementation=attn_impl, trust_remote_code=True).cuda().eval()
    rh_p = Path(rf15_dir) / "reward_head.pt"
    if not rh_p.exists():
        rh_p = Path(hf_hub_download(repo_id=RF15B_REPO, filename="reward_head.pt"))
    r_head = nn.Linear(m_rf15.config.hidden_size, 1)
    r_head.load_state_dict(torch.load(str(rh_p), map_location="cpu"))
    r_head = r_head.cuda().eval()
    _score_rf15b(m_rf15, r_head, tok_rf15, first_gz, args.out_dir / "_warmup_rf15b.jsonl", max_len=args.max_len, limit=4)
    for bname, gz_p in bundles:
        timing["bundles"][bname]["rf15b"] = _score_rf15b(
            m_rf15, r_head, tok_rf15, gz_p, args.out_dir / f"{bname}_rf15b_scores.jsonl", max_len=args.max_len
        )
    del m_rf15, r_head
    gc.collect()
    torch.cuda.empty_cache()

    (args.out_dir / "wp14_gpu_timing.json").write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
    print("[wp14-gpu] COMPLETE:", json.dumps(timing), flush=True)


if __name__ == "__main__":
    main()
