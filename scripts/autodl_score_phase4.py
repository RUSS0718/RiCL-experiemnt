"""AutoDL BF16 batch scorer for Phase 4 (#60) newly collected pools:
- Stage 0 (Qwen2.5-Math-PRM-7B base, max_len=8192) across all present bundles
- Stage 2B_ep1 (lora_full310_ep1, max_len=4096) for glm_frozen200 & gpqa_diamond
- Stage 2B_ep1 anti-contamination (lora_no_a25_ep1, max_len=4096) for fresh2025 (AIME2025 + HMMT2025)
"""

from __future__ import annotations

import gc
import gzip
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModel, AutoTokenizer

MODEL_DIR = Path("/root/autodl-tmp/models/Qwen2.5-Math-PRM-7B")
RUNS_DIR = Path("/root/autodl-tmp/wodag_v2_runs")
P4_DIR = RUNS_DIR / "phase4"
SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."
STEP_SEP = "<extra_0>"


def get_attn_impl() -> str:
    try:
        import flash_attn  # noqa: F401

        return "flash_attention_2"
    except Exception:
        return "sdpa"


def encode_trace(tokenizer: Any, question: str, steps: list[str], step_sep_id: int, max_len: int) -> tuple[list[int], list[int], int, bool]:
    marked = STEP_SEP.join(steps) + STEP_SEP
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
        {"role": "assistant", "content": marked},
    ]
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    n_raw = len(ids)
    trunc = False
    if len(ids) > max_len:
        trunc = True
        hl = min(512, max_len // 4)
        ids = ids[:hl] + ids[-(max_len - hl) :]
    seps = [p for p, t in enumerate(ids) if t == step_sep_id]
    if not seps:
        ids[-2] = step_sep_id
        seps = [len(ids) - 2]
    return ids, seps, n_raw, trunc


def score_bundle(model: Any, tok: Any, step_sep_id: int, gz_path: Path, out_path: Path, max_len: int, is_s2b: bool) -> None:
    if not gz_path.exists():
        print(f"[skip] missing {gz_path}", flush=True)
        return
    with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
        raw = json.load(fh)
    probs_map, items = raw["p"], raw["i"]
    done = set()
    if out_path.exists():
        done = {json.loads(l)["trace_key"] for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    if len(done) == len(items):
        print(f"[skip] {out_path.name} already complete ({len(items)})", flush=True)
        return

    t0 = time.time()
    with out_path.open("a", encoding="utf-8") as fout:
        for idx, (tk, pid, steps) in enumerate(items):
            if tk in done:
                continue
            ids, seps, n_raw, trunc = encode_trace(tok, probs_map[pid], steps, step_sep_id, max_len=max_len)
            inp = torch.tensor(ids, dtype=torch.long).unsqueeze(0).cuda(non_blocking=True)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            with torch.no_grad():
                out = model(input_ids=inp, use_cache=False, return_dict=True)
                lg = out.logits[0, seps].float()
                probs = torch.softmax(lg, dim=-1)[:, 1].cpu().tolist()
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


def main() -> None:
    attn_impl = get_attn_impl()
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    step_sep_id = tok.encode(STEP_SEP, add_special_tokens=False)[0]

    bundles = [
        ("fresh2025", RUNS_DIR / "lora_no_a25_ep1"),
        ("glm_frozen200", RUNS_DIR / "lora_full310_ep1"),
        ("gpqa_diamond", RUNS_DIR / "lora_full310_ep1"),
    ]

    # Pass 1: Stage 0 on all present bundles
    base = AutoModel.from_pretrained(
        str(MODEL_DIR), torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True, attn_implementation=attn_impl
    ).eval()
    for name, _ in bundles:
        score_bundle(base, tok, step_sep_id, P4_DIR / f"{name}_prm_inputs.json.gz", P4_DIR / f"{name}_stage0_scores.jsonl", 8192, False)
    del base
    gc.collect()
    torch.cuda.empty_cache()

    # Pass 2: Stage 2B grouped by adapter path (so adapters never cross-contaminate)
    for adapter_dir in (RUNS_DIR / "lora_full310_ep1", RUNS_DIR / "lora_no_a25_ep1"):
        targets = [n for n, ad in bundles if ad == adapter_dir and (P4_DIR / f"{n}_prm_inputs.json.gz").exists()]
        if not targets:
            continue
        base = AutoModel.from_pretrained(
            str(MODEL_DIR), torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True, attn_implementation=attn_impl
        )
        model = PeftModel.from_pretrained(base, str(adapter_dir)).eval()
        for name in targets:
            score_bundle(model, tok, step_sep_id, P4_DIR / f"{name}_prm_inputs.json.gz", P4_DIR / f"{name}_stage2b_scores.jsonl", 4096, True)
        del model, base
        gc.collect()
        torch.cuda.empty_cache()

    print("[PHASE4 SCORING COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
