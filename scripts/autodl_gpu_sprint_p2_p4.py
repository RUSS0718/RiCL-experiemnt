"""AutoDL 32GB RTX 4080 SUPER GPU sprint for Phase 2 (7B Judge) & Phase 4 P2 (Llama3.1-8B-PRM):
1) Qwen/Qwen2.5-Math-7B-Instruct zero-shot Yes/No Judge on frozen200 (1,563 traces) -> clean cache
2) RLHFlow/Llama3.1-8B-PRM-Deepseek-Data (cross-architecture verifier-agnostic validation):
   - Stage 0 zero-shot scoring on Track 1 (2,761 traces) + frozen200 (1,563 traces)
   - Protocol 1 (train != beyondaime) 1-epoch LoRA fine-tuning -> save adapter + blind beyondaime (1,167) + frozen200 (1,563)
   - Clean model weights after completion to stay well below /root/autodl-tmp 50GB disk cap.
"""

from __future__ import annotations

import collections
import gc
import gzip
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

os.environ["MODELSCOPE_CACHE"] = "/root/autodl-tmp/ms_cache"

import numpy as np
import torch
import torch.nn.functional as F
from modelscope.hub.snapshot_download import snapshot_download
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

RUNS_DIR = Path("/root/autodl-tmp/wodag_v2_runs")
FROZEN_DIR = RUNS_DIR / "frozen200"
FROZEN_INPUTS_GZ = FROZEN_DIR / "frozen200_prm_inputs.json.gz"
TRAIN_INPUTS_GZ = Path("/root/autodl-tmp/gate0a_prm/gate0a_inputs.json.gz")
TRAIN_META_JSONL = Path("/root/autodl-tmp/stage2_prm/gate0a_meta.jsonl")
ALT_DIR = RUNS_DIR / "alt_prm"
MODELS_TMP = Path("/root/autodl-tmp/models_tmp")
MS_CACHE = Path("/root/autodl-tmp/ms_cache")

GC_SEQ_THRESHOLD = 1024


def get_attn_impl() -> str:
    try:
        import flash_attn  # noqa: F401

        return "flash_attention_2"
    except Exception:
        return "sdpa"


def clean_temp_models() -> None:
    shutil.rmtree(MODELS_TMP, ignore_errors=True)
    shutil.rmtree(MS_CACHE, ignore_errors=True)
    gc.collect()
    torch.cuda.empty_cache()


def run_qwen7b_judge() -> None:
    out_jsonl = FROZEN_DIR / "frozen200_qwen7b_judge_scores.jsonl"
    timing_p = FROZEN_DIR / "frozen200_qwen7b_judge_timing.json"
    with gzip.open(FROZEN_INPUTS_GZ, "rt", encoding="utf-8") as fh:
        raw = json.load(fh)
    problems, items = raw["p"], raw["i"]

    done = set()
    if out_jsonl.exists():
        done = {json.loads(l)["trace_key"] for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()}
    if len(done) == len(items) and timing_p.exists():
        print(f"[qwen7b-judge] already completed {len(items)} items, skipping.", flush=True)
        return

    clean_temp_models()
    model_dir = MODELS_TMP / "Qwen2.5-Math-7B-Instruct"
    t_dl = time.time()
    print("[qwen7b-judge] downloading Qwen/Qwen2.5-Math-7B-Instruct via ModelScope...", flush=True)
    snapshot_download("Qwen/Qwen2.5-Math-7B-Instruct", local_dir=str(model_dir))
    print(f"[qwen7b-judge] downloaded in {time.time() - t_dl:.1f}s", flush=True)

    attn_impl = get_attn_impl()
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True, attn_implementation=attn_impl
    ).eval()

    yes_id = tok.encode("Yes", add_special_tokens=False)[-1]
    no_id = tok.encode("No", add_special_tokens=False)[-1]
    sys_msg = (
        "You are an impartial mathematical solution verifier. Carefully check the reasoning and final answer. "
        "Reply with ONLY 'Yes' if the solution and final answer are completely correct, or 'No' if there is any error."
    )

    def _score_judge(q: str, steps: list[str], max_len: int = 4096) -> tuple[float, float, int, bool, float]:
        sol = "\n\n".join(steps)
        user_msg = f"Problem:\n{q}\n\nCandidate Solution:\n{sol}\n\nIs this solution completely correct? Answer Yes or No:"
        msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
        ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        n_raw = len(ids)
        trunc = False
        if len(ids) > max_len:
            trunc = True
            ids = ids[:512] + ids[-(max_len - 512) :]
        inp = torch.tensor(ids, dtype=torch.long).unsqueeze(0).cuda(non_blocking=True)
        torch.cuda.synchronize()
        ts = time.perf_counter()
        with torch.no_grad():
            logits = model(input_ids=inp, use_cache=False).logits[0, -1, [yes_id, no_id]].float()
            probs = torch.softmax(logits, dim=-1)
            p_yes = float(probs[0].item())
            margin = float((logits[0] - logits[1]).item())
        torch.cuda.synchronize()
        lat_ms = (time.perf_counter() - ts) * 1000.0
        return p_yes, margin, n_raw, trunc, lat_ms

    # Toy sanity check
    q_toy = "Find x such that 4x + 5 = 6x + 7."
    p_g, m_g, *_ = _score_judge(q_toy, ["5 = 2x + 7", "-2 = 2x", "x = -1, \\boxed{-1}"])
    p_b, m_b, *_ = _score_judge(q_toy, ["5 = 2x + 7", "12 = 2x", "x = 6, \\boxed{6}"])
    print(f"[sanity:qwen7b-judge] good=({p_g:.4f}, {m_g:.2f}) bad=({p_b:.4f}, {m_b:.2f})", flush=True)
    assert p_g > p_b, f"Qwen7B Judge sanity failed: {p_g} vs {p_b}"

    t0 = time.time()
    with out_jsonl.open("a", encoding="utf-8") as fout:
        for idx, (tk, pid, steps) in enumerate(items):
            if tk in done:
                continue
            p_yes, margin, n_tok, trunc, lat_ms = _score_judge(problems[pid], steps, max_len=4096)
            fout.write(
                json.dumps(
                    {
                        "trace_key": tk,
                        "judge_prob": round(p_yes, 6),
                        "judge_margin": round(margin, 6),
                        "n_tokens": n_tok,
                        "token_truncated": trunc,
                        "latency_ms": round(lat_ms, 2),
                    }
                )
                + "\n"
            )
            if (idx + 1) % 200 == 0 or (idx + 1) == len(items):
                fout.flush()
                print(f"[qwen7b-judge] {idx + 1}/{len(items)} elapsed={time.time() - t0:.1f}s", flush=True)

    rows = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    lats = [float(r["latency_ms"]) for r in rows]
    t_summary = {
        "model": "Qwen/Qwen2.5-Math-7B-Instruct",
        "n": len(rows),
        "mean_ms": round(float(np.mean(lats)), 2),
        "p50_ms": round(float(np.percentile(lats, 50)), 2),
        "p95_ms": round(float(np.percentile(lats, 95)), 2),
    }
    timing_p.write_text(json.dumps(t_summary, indent=2), encoding="utf-8")
    print("[qwen7b-judge] done:", json.dumps(t_summary), flush=True)

    del model, tok
    clean_temp_models()


def _encode_llama_prm_conversation(
    tok: Any,
    question: str,
    steps: list[str],
    plus_id: int,
    max_len: int = 4096,
) -> tuple[list[int], list[int], int, bool]:
    """Encode multi-turn Llama3.1 PRM conversation & locate prediction positions before '+' tokens.

    If sequence exceeds max_len, drop middle steps evenly while keeping first and last steps intact.
    """
    header_suffix = tok.encode("<|start_header_id|>assistant<|end_header_id|>\n\n", add_special_tokens=False)
    eot_id = tok.encode("<|eot_id|>", add_special_tokens=False)[0]

    def _build_conv_ids(sub_steps: list[str]) -> list[int]:
        conv = []
        for si, st in enumerate(sub_steps):
            content = f"{question} {st}" if si == 0 else st
            conv.append({"role": "user", "content": content})
            conv.append({"role": "assistant", "content": "+"})
        return tok.apply_chat_template(conv, tokenize=True)

    ids = _build_conv_ids(steps)
    raw_len = len(ids)
    truncated = False
    cur_steps = list(steps)
    if len(ids) > max_len and len(cur_steps) > 2:
        truncated = True
        # Keep prefix + suffix steps that fit within max_len
        lo, hi = 2, len(cur_steps)
        best_steps = [cur_steps[0], cur_steps[-1]]
        while lo <= hi:
            mid = (lo + hi) // 2
            n_head = max(1, mid // 3)
            n_tail = mid - n_head
            cand = cur_steps[:n_head] + cur_steps[-n_tail:]
            if len(_build_conv_ids(cand)) <= max_len:
                best_steps = cand
                lo = mid + 1
            else:
                hi = mid - 1
        cur_steps = best_steps
        ids = _build_conv_ids(cur_steps)

    if len(ids) > max_len:
        truncated = True
        ids = ids[:512] + ids[-(max_len - 512) :]

    # Locate exact position p - 1 immediately before '+' inside each assistant '+'<|eot_id|> block
    hs_len = len(header_suffix)
    pred_pos: list[int] = []
    for p in range(hs_len, len(ids) - 1):
        if ids[p] == plus_id and ids[p + 1] == eot_id and ids[p - hs_len : p] == header_suffix:
            pred_pos.append(p - 1)
    if not pred_pos:
        # Fallback to last -3 position (official single-turn end)
        pred_pos = [max(0, len(ids) - 3)]
    return ids, pred_pos, raw_len, truncated


def run_llama_alt_prm() -> None:
    ALT_DIR.mkdir(parents=True, exist_ok=True)
    s0_t1_p = ALT_DIR / "alt_prm_track1_stage0.jsonl"
    s0_f2_p = ALT_DIR / "alt_prm_frozen200_stage0.jsonl"
    s2b_p1_p = ALT_DIR / "alt_prm_protocol1_stage2b.jsonl"
    s2b_f2_p = ALT_DIR / "alt_prm_frozen200_stage2b.jsonl"
    lora_dir = RUNS_DIR / "lora_alt_prm_proto1_ep1"

    if (
        s0_t1_p.exists()
        and s0_f2_p.exists()
        and s2b_p1_p.exists()
        and s2b_f2_p.exists()
        and (lora_dir / "adapter_model.safetensors").exists()
        and (lora_dir / "train_timing_meta.json").exists()
    ):
        print("[alt-prm] all outputs already exist, skipping.", flush=True)
        return

    clean_temp_models()
    model_dir = MODELS_TMP / "Llama3.1-8B-PRM-Deepseek-Data"
    t_dl = time.time()
    print("[alt-prm] downloading RLHFlow/Llama3.1-8B-PRM-Deepseek-Data via ModelScope...", flush=True)
    snapshot_download("RLHFlow/Llama3.1-8B-PRM-Deepseek-Data", local_dir=str(model_dir))
    print(f"[alt-prm] downloaded in {time.time() - t_dl:.1f}s", flush=True)

    attn_impl = get_attn_impl()
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    tok.padding_side = "right"
    tok.pad_token = tok.eos_token
    plus_id = tok.encode("+")[-1]
    minus_id = tok.encode("-")[-1]
    cand_ids = [plus_id, minus_id]

    base = AutoModelForCausalLM.from_pretrained(
        str(model_dir), torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True, attn_implementation=attn_impl
    ).eval()
    base.config.pad_token_id = base.config.eos_token_id

    # Verify 1-pass multi-turn equivalence vs turn-by-turn official loop on a 3-step toy example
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

    def _turn_by_turn(steps: list[str]) -> list[float]:
        conv = []
        out_s = []
        for si, st in enumerate(steps):
            conv.append({"role": "user", "content": f"{q_toy} {st}" if si == 0 else st})
            conv.append({"role": "assistant", "content": "+"})
            inp = tok.apply_chat_template(conv, return_tensors="pt").cuda()
            with torch.no_grad():
                lg = base(inp, use_cache=False).logits[:, -3, cand_ids].float()
                out_s.append(float(torch.softmax(lg, dim=-1)[0, 0].item()))
        return out_s

    def _one_pass(model_obj: Any, q: str, steps: list[str], max_len: int = 4096) -> tuple[list[float], list[float], int, bool]:
        ids, pred_pos, n_raw, trunc = _encode_llama_prm_conversation(tok, q, steps, plus_id, max_len=max_len)
        inp = torch.tensor(ids, dtype=torch.long).unsqueeze(0).cuda(non_blocking=True)
        with torch.no_grad():
            logits = model_obj(input_ids=inp, use_cache=False).logits[0, pred_pos][:, cand_ids].float()
            probs = torch.softmax(logits, dim=-1)[:, 0].cpu().tolist()
            margins = (logits[:, 0] - logits[:, 1]).cpu().tolist()
        return [float(x) for x in probs], [float(x) for x in margins], n_raw, trunc

    g_ref = _turn_by_turn(good_steps)
    g_1p, _, _, _ = _one_pass(base, q_toy, good_steps)
    b_1p, _, _, _ = _one_pass(base, q_toy, bad_steps)
    max_diff = max(abs(a - b) for a, b in zip(g_ref, g_1p))
    print(f"[sanity:alt-prm] turn_by_turn={g_ref} one_pass={g_1p} bad={b_1p} max_diff={max_diff:.6f}", flush=True)
    assert max_diff < 2e-2, f"1-pass mismatch vs turn-by-turn: {max_diff}"
    assert g_1p[-1] > b_1p[-1], f"Sanity good <= bad on Llama3.1 PRM: {g_1p} vs {b_1p}"

    def _score_bundle(model_obj: Any, gz_path: Path, out_path: Path, max_len: int, is_stage2b: bool) -> None:
        with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
            raw = json.load(fh)
        probs_map, items = raw["p"], raw["i"]
        done = set()
        if out_path.exists():
            done = {json.loads(l)["trace_key"] for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()}
        if len(done) == len(items):
            print(f"[alt-prm] {out_path.name} already complete ({len(items)}), skipping.", flush=True)
            return
        t0 = time.time()
        with out_path.open("a", encoding="utf-8") as fout:
            for idx, (tk, pid, steps) in enumerate(items):
                if tk in done:
                    continue
                torch.cuda.synchronize()
                ts = time.perf_counter()
                probs, margins, n_raw, trunc = _one_pass(model_obj, probs_map[pid], steps, max_len=max_len)
                torch.cuda.synchronize()
                lat = (time.perf_counter() - ts) * 1000.0
                sc = [max(1e-6, min(1.0 - 1e-6, p)) for p in probs]
                row: dict[str, Any] = {
                    "trace_key": tk,
                    "prm_min": round(min(sc), 6),
                    "prm_geo": round(math.exp(sum(math.log(x) for x in sc) / len(sc)), 6),
                    "prm_mean": round(sum(sc) / len(sc), 6),
                    "prm_last": round(sc[-1], 6),
                    "prm_prod": round(math.exp(sum(math.log(x) for x in sc)), 6),
                    "n_steps": len(sc),
                    "n_tokens": n_raw,
                    "token_truncated": bool(trunc),
                    "step_scores": [round(x, 4) for x in sc],
                    "latency_ms": round(lat, 2),
                }
                if is_stage2b:
                    row["ep1_prob"] = round(sc[-1], 6)
                    row["ep1_margin"] = round(float(margins[-1]), 6)
                fout.write(json.dumps(row) + "\n")
                if (idx + 1) % 300 == 0 or (idx + 1) == len(items):
                    fout.flush()
                    print(f"[{out_path.name}] {idx + 1}/{len(items)} elapsed={time.time() - t0:.1f}s", flush=True)

    # 1) Stage 0 scoring
    _score_bundle(base, TRAIN_INPUTS_GZ, s0_t1_p, max_len=4096, is_stage2b=False)
    _score_bundle(base, FROZEN_INPUTS_GZ, s0_f2_p, max_len=4096, is_stage2b=False)

    # 2) Protocol 1 LoRA fine-tuning (train != beyondaime, blind == beyondaime)
    if not ((lora_dir / "adapter_model.safetensors").exists() and (lora_dir / "train_timing_meta.json").exists()):
        lora_dir.mkdir(parents=True, exist_ok=True)
        meta = {}
        with TRAIN_META_JSONL.open("r", encoding="utf-8") as fh:
            for l in fh:
                if l.strip():
                    d = json.loads(l)
                    meta[d["trace_key"]] = d
        with gzip.open(TRAIN_INPUTS_GZ, "rt", encoding="utf-8") as fh:
            raw = json.load(fh)
        probs_map, items = raw["p"], raw["i"]

        tr_recs = []
        for tk, pid, steps in items:
            m = meta[tk]
            if m["source"] == "beyondaime":
                continue
            ids, pred_pos, _, _ = _encode_llama_prm_conversation(tok, probs_map[pid], steps, plus_id, max_len=4096)
            tr_recs.append(
                {
                    "trace_key": tk,
                    "cohort": m["cohort"],
                    "problem_id": m["problem_id"],
                    "question_group_id": m["question_group_id"],
                    "correct": bool(m["correct"]),
                    "input_ids": torch.tensor(ids, dtype=torch.long),
                    "last_pos": int(pred_pos[-1]),
                }
            )
        print(f"[alt-prm-lora] train records (excl beyondaime) = {len(tr_recs)}", flush=True)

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
        )
        peft_model = get_peft_model(base, lora_cfg)
        trainable = [p for p in peft_model.parameters() if p.requires_grad]
        n_tr_p = sum(p.numel() for p in trainable)
        n_all_p = sum(p.numel() for p in peft_model.parameters())
        print(f"[alt-prm-lora] trainable={n_tr_p:,} / total={n_all_p:,} ({100.0*n_tr_p/n_all_p:.4f}%)", flush=True)

        groups_map = collections.defaultdict(list)
        for r in tr_recs:
            groups_map[(r["cohort"], r["problem_id"])].append(r)
        groups = [groups_map[k] for k in sorted(groups_map)]

        n_tot = len(tr_recs)
        n_pos = max(1, sum(1 for r in tr_recs if r["correct"]))
        n_neg = max(1, n_tot - n_pos)
        w_pos = n_tot / (2.0 * n_pos)
        w_neg = n_tot / (2.0 * n_neg)

        grad_accum = 8
        lam_pair = 1.0
        seed = 42
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)

        opt = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=0.05)
        steps_ep = max(1, math.ceil(len(groups) / grad_accum))
        total_steps = steps_ep * 2
        warmup = max(1, int(round(0.10 * total_steps)))

        def lr_fn(s: int) -> float:
            if s < warmup:
                return float(s + 1) / float(warmup)
            prog = float(s - warmup) / float(max(1, total_steps - warmup))
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
        torch.cuda.reset_peak_memory_stats()
        peft_model.train()

        # Sanity backward
        pr = tr_recs[0]
        backbone.gradient_checkpointing = pr["input_ids"].shape[0] > GC_SEQ_THRESHOLD
        op = peft_model(input_ids=pr["input_ids"].unsqueeze(0).cuda(), use_cache=False).logits[0, pr["last_pos"], cand_ids].float()
        lp = F.binary_cross_entropy_with_logits(op[0] - op[1], torch.tensor(1.0 if pr["correct"] else 0.0, device=op.device))
        lp.backward()
        assert any(p.grad is not None and float(p.grad.abs().sum().cpu().item()) > 0.0 for p in trainable)
        opt.zero_grad(set_to_none=True)

        order = list(range(len(groups)))
        random.Random(seed).shuffle(order)
        running_loss = 0.0
        accum = 0
        t_ep = time.time()

        for gpos, gidx in enumerate(order):
            grp = groups[gidx]
            pos_i = [i for i, r in enumerate(grp) if r["correct"]]
            neg_i = [i for i, r in enumerate(grp) if not r["correct"]]
            is_mixed = bool(pos_i and neg_i)
            scale = 1.0 / grad_accum

            if not is_mixed:
                k = len(grp)
                for r in grp:
                    ids = r["input_ids"].unsqueeze(0).cuda(non_blocking=True)
                    backbone.gradient_checkpointing = ids.shape[1] > GC_SEQ_THRESHOLD
                    lg = peft_model(input_ids=ids, use_cache=False).logits[0, r["last_pos"], cand_ids].float()
                    m = lg[0] - lg[1]
                    tgt = torch.tensor(1.0 if r["correct"] else 0.0, device=m.device)
                    w = w_pos if r["correct"] else w_neg
                    loss_i = (w / k) * F.binary_cross_entropy_with_logits(m, tgt) * scale
                    loss_i.backward()
                    running_loss += float(loss_i.item())
            else:
                det_m = []
                backbone.gradient_checkpointing = False
                with torch.no_grad():
                    for r in grp:
                        ids = r["input_ids"].unsqueeze(0).cuda(non_blocking=True)
                        lg = peft_model(input_ids=ids, use_cache=False).logits[0, r["last_pos"], cand_ids].float()
                        det_m.append(float((lg[0] - lg[1]).item()))
                m_vec = torch.tensor(det_m, dtype=torch.float32, requires_grad=True)
                tgts = torch.tensor([1.0 if r["correct"] else 0.0 for r in grp], dtype=torch.float32)
                ws = torch.tensor([w_pos if r["correct"] else w_neg for r in grp], dtype=torch.float32)
                bce = (ws * F.binary_cross_entropy_with_logits(m_vec, tgts, reduction="none")).mean()
                ploss = lam_pair * torch.stack([F.softplus(-(m_vec[pi] - m_vec[ni])) for pi in pos_i for ni in neg_i]).mean()
                tot_l = (bce + ploss) * scale
                tot_l.backward()
                grads = m_vec.grad.tolist()
                running_loss += float(tot_l.item())

                for r, gv in zip(grp, grads):
                    if abs(gv) < 1e-12:
                        continue
                    ids = r["input_ids"].unsqueeze(0).cuda(non_blocking=True)
                    backbone.gradient_checkpointing = ids.shape[1] > GC_SEQ_THRESHOLD
                    lg = peft_model(input_ids=ids, use_cache=False).logits[0, r["last_pos"], cand_ids].float()
                    (gv * (lg[0] - lg[1])).backward()

            accum += 1
            if accum == grad_accum or gpos == len(order) - 1:
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                accum = 0
            if (gpos + 1) % 100 == 0 or (gpos + 1) == len(order):
                print(
                    f"[alt-prm-lora] ep1 grp {gpos+1}/{len(order)} elapsed={time.time()-t_ep:.1f}s peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB",
                    flush=True,
                )

        peft_model.save_pretrained(str(lora_dir))
        t_meta = {
            "base_model": "RLHFlow/Llama3.1-8B-PRM-Deepseek-Data",
            "run_name": "lora_alt_prm_proto1_ep1",
            "exclude_source": "beyondaime",
            "n_traces": len(tr_recs),
            "n_groups": len(groups),
            "trainable_params": n_tr_p,
            "total_params": n_all_p,
            "train_loss_mean": round(running_loss / max(1, len(groups)) * grad_accum, 4),
            "train_elapsed_s": round(time.time() - t_ep, 2),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        }
        (lora_dir / "train_timing_meta.json").write_text(json.dumps(t_meta, indent=2), encoding="utf-8")
        print("[alt-prm-lora] SAVED ->", json.dumps(t_meta), flush=True)

        backbone.gradient_checkpointing = False
        peft_model.eval()
        # Score Protocol 1 blind beyondaime + frozen200 using adapted PEFT model
        # Filter Track 1 items to beyondaime only for s2b_p1_p
        with gzip.open(TRAIN_INPUTS_GZ, "rt", encoding="utf-8") as fh:
            raw_t1 = json.load(fh)
        b_items = [it for it in raw_t1["i"] if meta[it[0]]["source"] == "beyondaime"]
        b_gz = ALT_DIR / "beyondaime_blind_tmp.json.gz"
        b_gz.write_bytes(gzip.compress(json.dumps({"p": raw_t1["p"], "i": b_items}).encode("utf-8")))
        _score_bundle(peft_model, b_gz, s2b_p1_p, max_len=4096, is_stage2b=True)
        b_gz.unlink(missing_ok=True)
        _score_bundle(peft_model, FROZEN_INPUTS_GZ, s2b_f2_p, max_len=4096, is_stage2b=True)
        del peft_model, opt, sched
    else:
        print("[alt-prm-lora] adapter already exists; scoring if needed...", flush=True)
        from peft import PeftModel

        peft_model = PeftModel.from_pretrained(base, str(lora_dir)).eval()
        with TRAIN_META_JSONL.open("r", encoding="utf-8") as fh:
            meta = {d["trace_key"]: d for d in (json.loads(l) for l in fh if l.strip())}
        with gzip.open(TRAIN_INPUTS_GZ, "rt", encoding="utf-8") as fh:
            raw_t1 = json.load(fh)
        b_items = [it for it in raw_t1["i"] if meta[it[0]]["source"] == "beyondaime"]
        b_gz = ALT_DIR / "beyondaime_blind_tmp.json.gz"
        b_gz.write_bytes(gzip.compress(json.dumps({"p": raw_t1["p"], "i": b_items}).encode("utf-8")))
        _score_bundle(peft_model, b_gz, s2b_p1_p, max_len=4096, is_stage2b=True)
        b_gz.unlink(missing_ok=True)
        _score_bundle(peft_model, FROZEN_INPUTS_GZ, s2b_f2_p, max_len=4096, is_stage2b=True)
        del peft_model

    del base, tok
    clean_temp_models()
    print("[alt-prm] COMPLETE & temp model cleaned!", flush=True)


def main() -> None:
    print(f"[init] GPU={torch.cuda.get_device_name(0)}", flush=True)
    run_qwen7b_judge()
    run_llama_alt_prm()
    print("[SPRINT P2+P4 COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
