"""AutoDL BF16 batch scorer for WP-9: Gen-Verse/ReasonFlux-PRM-7B, ReasonFlux-PRM-1.5B, and same-GPU Qwen benchmark."""

from __future__ import annotations

import gc
import gzip
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

WORK_DIR = Path("/root/autodl-tmp/pact_wp9")
QWEN_LOCAL_DIR = Path("/root/autodl-tmp/models/Qwen2.5-Math-PRM-7B")
RF7B_REPO = "Gen-Verse/ReasonFlux-PRM-7B"
RF15B_REPO = "Gen-Verse/ReasonFlux-PRM-1.5B"
STEP_SEP = "<extra_0>"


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


def _score_step_prm(
    model: Any,
    tok: Any,
    gz_path: Path,
    out_path: Path,
    *,
    max_len: int = 4096,
    limit: int | None = None,
    use_system_prompt: bool = False,
) -> dict[str, Any]:
    """Score traces with <extra_0> step-level PRM (ReasonFlux-PRM-7B or Qwen2.5-Math-PRM-7B)."""
    probs_map, items = _load_bundle(gz_path)
    if limit is not None:
        items = items[:limit]

    step_sep_id = tok.encode(STEP_SEP, add_special_tokens=False)[-1]
    done: set[str] = set()
    if limit is None and out_path.exists():
        done = {json.loads(l)["trace_key"] for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()}
        if len(done) == len(items):
            lats = [json.loads(l)["latency_ms"] for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            return {"n": len(lats), "mean_ms": round(sum(lats) / max(1, len(lats)), 2)}

    lats: list[float] = []
    t0 = time.time()
    mode = "a" if limit is None else "w"
    with out_path.open(mode, encoding="utf-8") as fout:
        for idx, (tk, pid, steps) in enumerate(items):
            if limit is None and tk in done:
                continue
            marked = STEP_SEP.join(steps) + STEP_SEP
            msgs = []
            if use_system_prompt:
                msgs.append({"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."})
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
                out = model(input_ids=inp)
                logits = out[0] if isinstance(out, (tuple, list)) else (out.logits if hasattr(out, "logits") else out[0])
                lg = logits[0, seps].float()
                probs = F.softmax(lg, dim=-1)[:, 1].cpu().tolist()
            torch.cuda.synchronize()
            lat = (time.perf_counter() - ts) * 1000.0
            lats.append(lat)

            sc = [max(1e-6, min(1.0 - 1e-6, float(x))) for x in probs]
            row = {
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
            fout.write(json.dumps(row) + "\n")
            if (idx + 1) % 250 == 0 or (idx + 1) == len(items):
                fout.flush()
                print(f"[{out_path.name}] {idx + 1}/{len(items)} elapsed={time.time() - t0:.1f}s", flush=True)

    return {"n": len(lats), "mean_ms": round(sum(lats) / max(1, len(lats)), 2)}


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
    """Score traces using Gen-Verse/ReasonFlux-PRM-1.5B (CausalLM backbone + reward_head.pt)."""
    probs_map, items = _load_bundle(gz_path)
    if limit is not None:
        items = items[:limit]

    if limit is None and out_path.exists():
        done = {json.loads(l)["trace_key"] for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()}
        if len(done) == len(items):
            lats = [json.loads(l)["latency_ms"] for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            return {"n": len(lats), "mean_ms": round(sum(lats) / max(1, len(lats)), 2)}
    else:
        done = set()

    lats: list[float] = []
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
            lats.append(lat)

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
            if (idx + 1) % 250 == 0 or (idx + 1) == len(items):
                fout.flush()
                print(f"[{out_path.name}] {idx + 1}/{len(items)} elapsed={time.time() - t0:.1f}s", flush=True)

    return {"n": len(lats), "mean_ms": round(sum(lats) / max(1, len(lats)), 2)}


def _stats_from_jsonl(path: Path) -> dict[str, Any]:
    lats = [json.loads(l)["latency_ms"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {"n": len(lats), "mean_ms": round(sum(lats) / max(1, len(lats)), 2)}


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    attn_impl = _get_attn_impl()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[wp9] GPU={gpu_name}, attn_impl={attn_impl}", flush=True)

    f2_gz = WORK_DIR / "frozen200_prm_inputs.json.gz"
    h2_gz = WORK_DIR / "hard201_prm_inputs.json.gz"
    bench: dict[str, Any] = {"gpu_name": gpu_name, "dtype": "bfloat16", "attn_impl": attn_impl, "max_len": 4096}

    # 1. ReasonFlux-PRM-7B (resume-safe: reuse existing complete outputs without reloading 7B)
    b7_p = WORK_DIR / "_bench_rf7b64.jsonl"
    f7_p = WORK_DIR / "rf7b_frozen200.jsonl"
    h7_p = WORK_DIR / "rf7b_hard201.jsonl"
    _, f2_items = _load_bundle(f2_gz)
    _, h2_items = _load_bundle(h2_gz)
    if (
        b7_p.exists() and sum(1 for _ in b7_p.open(encoding="utf-8")) >= 64
        and f7_p.exists() and sum(1 for _ in f7_p.open(encoding="utf-8")) >= len(f2_items)
        and h7_p.exists() and sum(1 for _ in h7_p.open(encoding="utf-8")) >= len(h2_items)
    ):
        print("[wp9] Reusing completed ReasonFlux-PRM-7B outputs.", flush=True)
        bench["rf7b_64"] = _stats_from_jsonl(b7_p)
        bench["rf7b_frozen200"] = _stats_from_jsonl(f7_p)
        bench["rf7b_hard201"] = _stats_from_jsonl(h7_p)
    else:
        print("[wp9] Prefetching & Loading ReasonFlux-PRM-7B...", flush=True)
        rf7b_dir = snapshot_download(RF7B_REPO, max_workers=8)
        tok7 = AutoTokenizer.from_pretrained(rf7b_dir, trust_remote_code=True)
        m7 = AutoModel.from_pretrained(
            rf7b_dir, torch_dtype=torch.bfloat16, attn_implementation=attn_impl, trust_remote_code=True
        ).cuda().eval()
        _score_step_prm(m7, tok7, f2_gz, WORK_DIR / "_warmup_rf7b.jsonl", limit=4, use_system_prompt=False)
        bench["rf7b_64"] = _score_step_prm(m7, tok7, f2_gz, b7_p, limit=64, use_system_prompt=False)
        bench["rf7b_frozen200"] = _score_step_prm(m7, tok7, f2_gz, f7_p, use_system_prompt=False)
        bench["rf7b_hard201"] = _score_step_prm(m7, tok7, h2_gz, h7_p, use_system_prompt=False)
        del m7
        gc.collect()
        torch.cuda.empty_cache()

    # 2. ReasonFlux-PRM-1.5B (full frozen200 + Hard-201 + 64-trace latency check)
    rf15b_local = Path("/root/autodl-tmp/models/ReasonFlux-PRM-1.5B")
    if rf15b_local.exists() and (rf15b_local / "reward_head.pt").exists():
        print(f"[wp9] Loading ReasonFlux-PRM-1.5B from local {rf15b_local}...", flush=True)
        rf15b_dir = str(rf15b_local)
    else:
        print("[wp9] Prefetching & Loading ReasonFlux-PRM-1.5B...", flush=True)
        rf15b_dir = snapshot_download(RF15B_REPO, max_workers=2)
    tok15 = AutoTokenizer.from_pretrained(rf15b_dir, trust_remote_code=True)
    m15 = AutoModelForCausalLM.from_pretrained(
        rf15b_dir, torch_dtype=torch.bfloat16, attn_implementation=attn_impl, trust_remote_code=True
    ).cuda().eval()
    rh_path = str(Path(rf15b_dir) / "reward_head.pt")
    if not Path(rh_path).exists():
        rh_path = hf_hub_download(repo_id=RF15B_REPO, filename="reward_head.pt")
    r_head = nn.Linear(m15.config.hidden_size, 1)
    r_head.load_state_dict(torch.load(rh_path, map_location="cpu"))
    r_head = r_head.cuda().eval()
    _score_rf15b(m15, r_head, tok15, f2_gz, WORK_DIR / "_warmup_rf15b.jsonl", limit=4)
    bench["rf15b_64"] = _score_rf15b(m15, r_head, tok15, f2_gz, WORK_DIR / "_bench_rf15b64.jsonl", limit=64)
    bench["rf15b_frozen200"] = _score_rf15b(m15, r_head, tok15, f2_gz, WORK_DIR / "rf15b_frozen200.jsonl")
    bench["rf15b_hard201"] = _score_rf15b(m15, r_head, tok15, h2_gz, WORK_DIR / "rf15b_hard201.jsonl")
    del m15, r_head
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Same-GPU Qwen2.5-Math-PRM-7B 64-trace benchmark
    qwen_src = str(QWEN_LOCAL_DIR) if QWEN_LOCAL_DIR.exists() else "Qwen/Qwen2.5-Math-PRM-7B"
    print(f"[wp9] Benchmarking Qwen2.5-Math-PRM-7B from {qwen_src}...", flush=True)
    tokq = AutoTokenizer.from_pretrained(qwen_src, trust_remote_code=True)
    mq = AutoModel.from_pretrained(
        qwen_src, torch_dtype=torch.bfloat16, attn_implementation=attn_impl, trust_remote_code=True
    ).cuda().eval()
    _score_step_prm(mq, tokq, f2_gz, WORK_DIR / "_warmup_qwen.jsonl", limit=4, use_system_prompt=True)
    bench["qwen7b_64"] = _score_step_prm(mq, tokq, f2_gz, WORK_DIR / "_bench_qwen64.jsonl", limit=64, use_system_prompt=True)
    del mq
    gc.collect()
    torch.cuda.empty_cache()

    (WORK_DIR / "same_gpu_latency_benchmark.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")
    print("[wp9] DONE:", json.dumps(bench), flush=True)


if __name__ == "__main__":
    main()
