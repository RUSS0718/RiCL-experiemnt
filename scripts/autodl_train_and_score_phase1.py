"""AutoDL 32GB RTX 4080 SUPER runner for Phase 1 (#57):
1) Train lora_full310_ep1 (all 2,761 traces, 1 epoch BF16) + save weights & train_timing_meta.json
2) Train lora_no_a25_ep1 (excluding aime_2025, 1 epoch BF16) + save weights & train_timing_meta.json
3) Score frozen200 with Stage0 (Qwen2.5-Math-PRM-7B, max_len=8192) + bs=1/4 GPU latency benchmark
4) Score frozen200 with lora_full310_ep1 (Stage2B_ep1, max_len=4096) including all step_scores
"""

from __future__ import annotations

import collections
import gc
import gzip
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModel, AutoTokenizer

MODEL_DIR = Path("/root/autodl-tmp/models/Qwen2.5-Math-PRM-7B")
TRAIN_INPUTS_GZ = Path("/root/autodl-tmp/gate0a_prm/gate0a_inputs.json.gz")
TRAIN_META_JSONL = Path("/root/autodl-tmp/stage2_prm/gate0a_meta.jsonl")
FROZEN_DIR = Path("/root/autodl-tmp/wodag_v2_runs/frozen200")
FROZEN_INPUTS_GZ = FROZEN_DIR / "frozen200_prm_inputs.json.gz"
RUNS_DIR = Path("/root/autodl-tmp/wodag_v2_runs")

SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."
STEP_SEP = "<extra_0>"
GC_SEQ_THRESHOLD = 1024


def get_attn_impl() -> str:
    try:
        import flash_attn  # noqa: F401

        return "flash_attention_2"
    except Exception:
        return "sdpa"


def encode_trace(
    tokenizer: Any,
    question: str,
    steps: list[str],
    step_sep_id: int,
    max_len: int,
    head_len: int = 512,
) -> tuple[list[int], list[int], int, bool]:
    marked = STEP_SEP.join(steps) + STEP_SEP
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
        {"role": "assistant", "content": marked},
    ]
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    raw_len = len(ids)
    truncated = False
    if len(ids) > max_len:
        truncated = True
        hl = min(head_len, max_len // 4)
        ids = ids[:hl] + ids[-(max_len - hl) :]
    sep_pos = [pos for pos, tid in enumerate(ids) if tid == step_sep_id]
    if not sep_pos:
        ids[-2] = step_sep_id
        sep_pos = [len(ids) - 2]
    return ids, sep_pos, raw_len, truncated


def build_fresh_lora(attn_impl: str):
    base = AutoModel.from_pretrained(
        str(MODEL_DIR),
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation=attn_impl,
    ).cuda()
    child_names = [name for name, _ in base.named_children()]
    head_name = "score" if "score" in child_names else child_names[-1]
    assert hasattr(base, head_name)

    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    backbone = base.model

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        modules_to_save=[head_name],
    )
    model = get_peft_model(base, lora_cfg)
    return model, backbone


def load_train_records(tokenizer: Any, step_sep_id: int, exclude_source: str | None) -> list[dict[str, Any]]:
    meta = {}
    with TRAIN_META_JSONL.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                d = json.loads(line)
                meta[d["trace_key"]] = d
    with gzip.open(TRAIN_INPUTS_GZ, "rt", encoding="utf-8") as fh:
        raw = json.load(fh)
    problems = raw["p"]
    items = raw["i"]

    records = []
    n_trunc = 0
    for trace_key, pid, steps in items:
        m = meta[trace_key]
        if exclude_source and m["source"] == exclude_source:
            continue
        ids, sep_pos, _, trunc = encode_trace(tokenizer, problems[pid], steps, step_sep_id, max_len=4096, head_len=512)
        if trunc:
            n_trunc += 1
        records.append(
            {
                "trace_key": trace_key,
                "cohort": m["cohort"],
                "problem_id": m["problem_id"],
                "question_group_id": m["question_group_id"],
                "source": m["source"],
                "correct": bool(m["correct"]),
                "input_ids": torch.tensor(ids, dtype=torch.long),
                "last_sep": int(sep_pos[-1]),
            }
        )
    print(f"[train-load] exclude={exclude_source} records={len(records)} truncated={n_trunc}", flush=True)
    return records


def train_1epoch_adapter(run_name: str, exclude_source: str | None, tokenizer: Any, step_sep_id: int, attn_impl: str) -> None:
    out_dir = RUNS_DIR / run_name
    meta_file = out_dir / "train_timing_meta.json"
    weights_file = out_dir / "adapter_model.safetensors"
    if meta_file.exists() and weights_file.exists():
        print(f"[{run_name}] already completed at {out_dir}, skipping.", flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    records = load_train_records(tokenizer, step_sep_id, exclude_source=exclude_source)

    seed = 42
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    model, backbone = build_fresh_lora(attn_impl=attn_impl)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[{run_name}] trainable={n_trainable:,} / total={n_total:,} ({100.0 * n_trainable / n_total:.4f}%)", flush=True)

    groups_map = collections.defaultdict(list)
    for r in records:
        groups_map[(r["cohort"], r["problem_id"])].append(r)
    groups = [groups_map[k] for k in sorted(groups_map)]

    n_total_rec = len(records)
    n_pos = max(1, sum(1 for r in records if r["correct"]))
    n_neg = max(1, n_total_rec - n_pos)
    w_pos = n_total_rec / (2.0 * n_pos)
    w_neg = n_total_rec / (2.0 * n_neg)

    grad_accum = 8
    lam_pair = 1.0
    optimizer = torch.optim.AdamW(trainable_params, lr=1e-4, weight_decay=0.05)
    steps_per_epoch = max(1, math.ceil(len(groups) / grad_accum))
    total_steps = steps_per_epoch * 2  # Matches 2-epoch OOF cosine schedule
    warmup_steps = max(1, int(round(0.10 * total_steps)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Sanity check on trace 0
    model.train()
    probe = records[0]
    backbone.gradient_checkpointing = probe["input_ids"].shape[0] > GC_SEQ_THRESHOLD
    out_p = model(input_ids=probe["input_ids"].unsqueeze(0).cuda(non_blocking=True), use_cache=False, return_dict=True)
    lg_p = out_p.logits[0, probe["last_sep"]]
    m_p = (lg_p[1] - lg_p[0]).float()
    loss_p = F.binary_cross_entropy_with_logits(m_p, torch.tensor(1.0 if probe["correct"] else 0.0, device=m_p.device))
    assert math.isfinite(float(loss_p.item()))
    loss_p.backward()
    assert any(p.grad is not None and float(p.grad.abs().sum().cpu().item()) > 0.0 for p in trainable_params)
    optimizer.zero_grad(set_to_none=True)
    print(f"[{run_name}] sanity backward OK (loss={loss_p.item():.4f})", flush=True)

    torch.cuda.reset_peak_memory_stats()
    order = list(range(len(groups)))
    random.Random(seed).shuffle(order)
    running_loss = 0.0
    accum_count = 0
    t_ep = time.time()

    for g_idx_pos, g_idx in enumerate(order):
        grp = groups[g_idx]
        pos_indices = [i for i, r in enumerate(grp) if r["correct"]]
        neg_indices = [i for i, r in enumerate(grp) if not r["correct"]]
        is_mixed = bool(pos_indices and neg_indices)
        scale = 1.0 / grad_accum

        if not is_mixed:
            k = len(grp)
            grp_loss_val = 0.0
            for r in grp:
                ids = r["input_ids"].unsqueeze(0).cuda(non_blocking=True)
                backbone.gradient_checkpointing = ids.shape[1] > GC_SEQ_THRESHOLD
                out = model(input_ids=ids, use_cache=False, return_dict=True)
                lg = out.logits[0, r["last_sep"]]
                m = (lg[1] - lg[0]).float()
                target = torch.tensor(1.0 if r["correct"] else 0.0, device=m.device, dtype=torch.float32)
                w = w_pos if r["correct"] else w_neg
                loss_i = (w / k) * F.binary_cross_entropy_with_logits(m, target) * scale
                loss_i.backward()
                grp_loss_val += float(loss_i.item())
            running_loss += grp_loss_val
        else:
            det_margins = []
            backbone.gradient_checkpointing = False
            with torch.no_grad():
                for r in grp:
                    ids = r["input_ids"].unsqueeze(0).cuda(non_blocking=True)
                    out = model(input_ids=ids, use_cache=False, return_dict=True)
                    lg = out.logits[0, r["last_sep"]]
                    det_margins.append(float((lg[1] - lg[0]).float().item()))

            m_vec = torch.tensor(det_margins, dtype=torch.float32, requires_grad=True)
            targets = torch.tensor([1.0 if r["correct"] else 0.0 for r in grp], dtype=torch.float32)
            weights = torch.tensor([w_pos if r["correct"] else w_neg for r in grp], dtype=torch.float32)
            bce_loss = (weights * F.binary_cross_entropy_with_logits(m_vec, targets, reduction="none")).mean()
            pair_losses = [F.softplus(-(m_vec[pi] - m_vec[ni])) for pi in pos_indices for ni in neg_indices]
            pair_loss = lam_pair * torch.stack(pair_losses).mean()
            total_grp_loss = (bce_loss + pair_loss) * scale
            total_grp_loss.backward()
            grads = m_vec.grad.tolist()
            running_loss += float(total_grp_loss.item())

            for r, g_val in zip(grp, grads):
                if abs(g_val) < 1e-12:
                    continue
                ids = r["input_ids"].unsqueeze(0).cuda(non_blocking=True)
                backbone.gradient_checkpointing = ids.shape[1] > GC_SEQ_THRESHOLD
                out = model(input_ids=ids, use_cache=False, return_dict=True)
                lg = out.logits[0, r["last_sep"]]
                m = (lg[1] - lg[0]).float()
                (g_val * m).backward()

        accum_count += 1
        if accum_count == grad_accum or g_idx_pos == len(order) - 1:
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            accum_count = 0

        if (g_idx_pos + 1) % 100 == 0 or (g_idx_pos + 1) == len(order):
            peak = torch.cuda.max_memory_allocated() / 1e9
            print(f"[{run_name}] ep1 grp {g_idx_pos + 1}/{len(order)} elapsed={time.time() - t_ep:.1f}s peak_vram={peak:.2f}GB", flush=True)

    model.save_pretrained(str(out_dir))
    timing = {
        "run_name": run_name,
        "exclude_source": exclude_source,
        "n_traces": len(records),
        "n_groups": len(groups),
        "n_question_groups": len({r["question_group_id"] for r in records}),
        "trainable_params": n_trainable,
        "total_params": n_total,
        "train_loss_mean": round(running_loss / max(1, len(groups)) * grad_accum, 4),
        "train_elapsed_s": round(time.time() - t_ep, 2),
        "total_elapsed_s": round(time.time() - t_start, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "gpu_name": torch.cuda.get_device_name(0),
        "dtype": "bfloat16",
        "attn_impl": attn_impl,
    }
    meta_file.write_text(json.dumps(timing, indent=2), encoding="utf-8")
    print(f"[{run_name}] SAVED -> {out_dir} | {json.dumps(timing)}", flush=True)

    del model, backbone, optimizer, scheduler, records
    gc.collect()
    torch.cuda.empty_cache()


def run_toy_sanity(model: Any, tokenizer: Any, step_sep_id: int, tag: str) -> None:
    q_toy = "Find x such that 4x + 5 = 6x + 7."
    good_steps = [
        "Subtract 4x from both sides: 5 = 2x + 7.",
        "Subtract 7 from both sides: -2 = 2x.",
        "Divide by 2: x = -1. Final answer: \\boxed{-1}.",
    ]
    bad_steps = [
        "Subtract 4x from both sides: 5 = 2x + 7.",
        "Subtract 7 from both sides: 12 = 2x.",
        "Divide by 2: x = 6. Final answer: \\boxed{6}.",
    ]

    def _score_one(steps: list[str]) -> list[float]:
        ids, seps, _, _ = encode_trace(tokenizer, q_toy, steps, step_sep_id, max_len=2048)
        inp = torch.tensor(ids, dtype=torch.long).unsqueeze(0).cuda()
        with torch.no_grad():
            out = model(input_ids=inp, use_cache=False, return_dict=True)
            lg = out.logits[0, seps].float()
            probs = torch.softmax(lg, dim=-1)[:, 1].cpu().tolist()
        return [round(float(x), 4) for x in probs]

    gs = _score_one(good_steps)
    bs = _score_one(bad_steps)
    print(f"[sanity:{tag}] good={gs} bad={bs}", flush=True)
    assert gs[-1] > bs[-1], f"Sanity check failed for {tag}: good={gs} vs bad={bs}"


def load_done_keys(path: Path) -> set[str]:
    done: set[str] = set()
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    done.add(str(json.loads(line)["trace_key"]))
    return done


def score_stage0_and_bench(tokenizer: Any, step_sep_id: int, attn_impl: str) -> None:
    out_jsonl = FROZEN_DIR / "frozen200_stage0_scores.jsonl"
    timing_path = FROZEN_DIR / "frozen200_gpu_timing.json"
    with gzip.open(FROZEN_INPUTS_GZ, "rt", encoding="utf-8") as fh:
        raw = json.load(fh)
    problems, items = raw["p"], raw["i"]
    done = load_done_keys(out_jsonl)

    if len(done) == len(items) and timing_path.exists():
        print(f"[stage0] already scored {len(items)} items + benchmark exists, skipping.", flush=True)
        return

    base = AutoModel.from_pretrained(
        str(MODEL_DIR),
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
        attn_implementation=attn_impl,
    ).eval()
    run_toy_sanity(base, tokenizer, step_sep_id, "stage0")

    t0 = time.time()
    lats_ms: list[float] = []
    if len(done) < len(items):
        with out_jsonl.open("a", encoding="utf-8") as fout:
            for idx, (tk, pid, steps) in enumerate(items):
                if tk in done:
                    continue
                ids, seps, n_raw, trunc = encode_trace(tokenizer, problems[pid], steps, step_sep_id, max_len=8192, head_len=512)
                inp = torch.tensor(ids, dtype=torch.long).unsqueeze(0).cuda(non_blocking=True)
                torch.cuda.synchronize()
                ts = time.perf_counter()
                with torch.no_grad():
                    out = base(input_ids=inp, use_cache=False, return_dict=True)
                    lg = out.logits[0, seps].float()
                    probs = torch.softmax(lg, dim=-1)[:, 1].cpu().tolist()
                torch.cuda.synchronize()
                lat = (time.perf_counter() - ts) * 1000.0
                lats_ms.append(lat)

                scores = [max(1e-6, min(1.0 - 1e-6, float(x))) for x in probs]
                prm_min = min(scores)
                prm_geo = math.exp(sum(math.log(s) for s in scores) / len(scores))
                prm_mean = sum(scores) / len(scores)
                prm_last = scores[-1]
                prm_prod = math.exp(sum(math.log(s) for s in scores))

                fout.write(
                    json.dumps(
                        {
                            "trace_key": tk,
                            "prm_min": round(prm_min, 6),
                            "prm_geo": round(prm_geo, 6),
                            "prm_mean": round(prm_mean, 6),
                            "prm_last": round(prm_last, 6),
                            "prm_prod": round(prm_prod, 6),
                            "n_steps": len(scores),
                            "n_tokens": n_raw,
                            "token_truncated": bool(trunc),
                            "step_scores": [round(s, 4) for s in scores],
                            "latency_ms": round(lat, 2),
                        }
                    )
                    + "\n"
                )
                if (idx + 1) % 200 == 0 or (idx + 1) == len(items):
                    fout.flush()
                    print(f"[stage0] {idx + 1}/{len(items)} elapsed={time.time() - t0:.1f}s", flush=True)

    # Benchmark bs=1 and bs=4 inference latency on 64 diverse items
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    bench_recs = []
    step = max(1, len(items) // 64)
    for tk, pid, steps in items[::step][:64]:
        ids, seps, _, _ = encode_trace(tokenizer, problems[pid], steps, step_sep_id, max_len=4096, head_len=512)
        bench_recs.append((len(ids), ids, seps[-1]))
    bench_recs.sort(key=lambda x: x[0])

    # Warmup
    for _, ids, _ in bench_recs[:4]:
        with torch.no_grad():
            _ = base(input_ids=torch.tensor(ids, dtype=torch.long).unsqueeze(0).cuda(), use_cache=False, return_dict=True)
    torch.cuda.synchronize()

    bs1_lats, bs1_toks = [], []
    for L, ids, _ in bench_recs:
        inp = torch.tensor(ids, dtype=torch.long).unsqueeze(0).cuda()
        torch.cuda.synchronize()
        ts = time.perf_counter()
        with torch.no_grad():
            _ = base(input_ids=inp, use_cache=False, return_dict=True)
        torch.cuda.synchronize()
        bs1_lats.append((time.perf_counter() - ts) * 1000.0)
        bs1_toks.append(L)

    bs4_batch_lats, bs4_per_item_lats = [], []
    for i in range(0, len(bench_recs), 4):
        chunk = bench_recs[i : i + 4]
        maxl = max(c[0] for c in chunk)
        bsz = len(chunk)
        x = torch.full((bsz, maxl), pad_id, dtype=torch.long, device="cuda")
        mask = torch.zeros((bsz, maxl), dtype=torch.long, device="cuda")
        for b, (L, ids, _) in enumerate(chunk):
            x[b, :L] = torch.tensor(ids, dtype=torch.long, device="cuda")
            mask[b, :L] = 1
        torch.cuda.synchronize()
        ts = time.perf_counter()
        with torch.no_grad():
            _ = base(input_ids=x, attention_mask=mask, use_cache=False, return_dict=True)
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - ts) * 1000.0
        bs4_batch_lats.append(dt_ms)
        bs4_per_item_lats.extend([dt_ms / bsz] * bsz)

    s0_all = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    all_s0_lats = [float(d.get("latency_ms", 0.0)) for d in s0_all if d.get("latency_ms")]
    timing_obj = {
        "gpu_name": torch.cuda.get_device_name(0),
        "dtype": "bfloat16",
        "attn_impl": attn_impl,
        "prm_sec_per_trace_mean": round(float(np.mean(all_s0_lats)) / 1000.0, 4) if all_s0_lats else None,
        "stage0_full": {
            "n": len(s0_all),
            "mean_ms": round(float(np.mean(all_s0_lats)), 2) if all_s0_lats else None,
            "p50_ms": round(float(np.percentile(all_s0_lats, 50)), 2) if all_s0_lats else None,
            "p95_ms": round(float(np.percentile(all_s0_lats, 95)), 2) if all_s0_lats else None,
        },
        "bench_64_maxlen4096": {
            "bs1_mean_ms": round(float(np.mean(bs1_lats)), 2),
            "bs1_p50_ms": round(float(np.percentile(bs1_lats, 50)), 2),
            "bs1_p95_ms": round(float(np.percentile(bs1_lats, 95)), 2),
            "bs1_tok_per_s": round(sum(bs1_toks) / (sum(bs1_lats) / 1000.0), 1),
            "bs4_per_item_mean_ms": round(float(np.mean(bs4_per_item_lats)), 2),
            "bs4_per_item_p95_ms": round(float(np.percentile(bs4_per_item_lats, 95)), 2),
            "bs4_tok_per_s": round(sum(bs1_toks) / (sum(bs4_batch_lats) / 1000.0), 1),
        },
    }
    timing_path.write_text(json.dumps(timing_obj, indent=2), encoding="utf-8")
    print("[stage0] timing summary:", json.dumps(timing_obj), flush=True)

    del base
    gc.collect()
    torch.cuda.empty_cache()


def score_stage2b_frozen200(tokenizer: Any, step_sep_id: int, attn_impl: str) -> None:
    out_jsonl = FROZEN_DIR / "frozen200_stage2b_scores.jsonl"
    timing_path = FROZEN_DIR / "frozen200_gpu_timing.json"
    adapter_dir = RUNS_DIR / "lora_full310_ep1"
    with gzip.open(FROZEN_INPUTS_GZ, "rt", encoding="utf-8") as fh:
        raw = json.load(fh)
    problems, items = raw["p"], raw["i"]
    done = load_done_keys(out_jsonl)

    if len(done) == len(items):
        print(f"[stage2b] already scored {len(items)} items, skipping.", flush=True)
        return

    base = AutoModel.from_pretrained(
        str(MODEL_DIR),
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
        attn_implementation=attn_impl,
    )
    model = PeftModel.from_pretrained(base, str(adapter_dir)).eval()
    run_toy_sanity(model, tokenizer, step_sep_id, "stage2b_ep1")

    t0 = time.time()
    with out_jsonl.open("a", encoding="utf-8") as fout:
        for idx, (tk, pid, steps) in enumerate(items):
            if tk in done:
                continue
            ids, seps, n_raw, trunc = encode_trace(tokenizer, problems[pid], steps, step_sep_id, max_len=4096, head_len=512)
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

            scores = [max(1e-6, min(1.0 - 1e-6, float(x))) for x in probs]
            last_margin = float(margins[-1])
            ep1_prob = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, last_margin))))

            fout.write(
                json.dumps(
                    {
                        "trace_key": tk,
                        "ep1_prob": round(float(ep1_prob), 6),
                        "ep1_margin": round(last_margin, 6),
                        "n_steps": len(scores),
                        "n_tokens": n_raw,
                        "token_truncated": bool(trunc),
                        "step_scores": [round(s, 4) for s in scores],
                        "latency_ms": round(lat, 2),
                    }
                )
                + "\n"
            )
            if (idx + 1) % 200 == 0 or (idx + 1) == len(items):
                fout.flush()
                print(f"[stage2b] {idx + 1}/{len(items)} elapsed={time.time() - t0:.1f}s", flush=True)

    s2b_all = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    all_s2b_lats = [float(d.get("latency_ms", 0.0)) for d in s2b_all if d.get("latency_ms")]
    if timing_path.exists():
        timing_obj = json.loads(timing_path.read_text(encoding="utf-8"))
        timing_obj["stage2b_ep1_full"] = {
            "n": len(s2b_all),
            "mean_ms": round(float(np.mean(all_s2b_lats)), 2) if all_s2b_lats else None,
            "p50_ms": round(float(np.percentile(all_s2b_lats, 50)), 2) if all_s2b_lats else None,
            "p95_ms": round(float(np.percentile(all_s2b_lats, 95)), 2) if all_s2b_lats else None,
        }
        timing_path.write_text(json.dumps(timing_obj, indent=2), encoding="utf-8")
        print("[stage2b] updated gpu timing:", json.dumps(timing_obj["stage2b_ep1_full"]), flush=True)

    del model, base
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    FROZEN_DIR.mkdir(parents=True, exist_ok=True)
    attn_impl = get_attn_impl()
    print(f"[init] gpu={torch.cuda.get_device_name(0)}, attn_impl={attn_impl}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    step_sep_ids = tokenizer.encode(STEP_SEP, add_special_tokens=False)
    assert len(step_sep_ids) == 1
    step_sep_id = step_sep_ids[0]

    train_1epoch_adapter("lora_full310_ep1", None, tokenizer, step_sep_id, attn_impl)
    train_1epoch_adapter("lora_no_a25_ep1", "aime_2025", tokenizer, step_sep_id, attn_impl)
    score_stage0_and_bench(tokenizer, step_sep_id, attn_impl)
    score_stage2b_frozen200(tokenizer, step_sep_id, attn_impl)
    print("[ALL DONE]", flush=True)


if __name__ == "__main__":
    main()
