"""Standalone Colab NVIDIA L4 (23 GiB) BF16 PRM Inference Server & Batch Scorer.

Zero repository imports required; copy this single file + ``lora_full310_ep1/``
(``adapter_model.safetensors`` and ``adapter_config.json``) to Colab.

Exact BF16 / max_len=4096 / head-tail truncation / PeftModel parity with
``scripts/autodl_score_wp14_blind.py`` and ``scripts/prepare_prm_bundle.py``.

Modes:
  1) --mode server    HTTP /health & /score endpoint for live online P1 routing
  2) --mode batch     Score gzipped PRM bundle (p_zs stage0 + p_adapt stage2b)
  3) --self-test      CPU-only unit & HTTP loopback verification (no GPU needed)
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse
import gzip
import hashlib
import http.server
import json
import math
import socketserver
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

STEP_SEP = "<extra_0>"
QWEN_REPO = "Qwen/Qwen2.5-Math-PRM-7B"
SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."


def clean_steps(txt: str) -> list[str]:
    """Segment reasoning text cleanly for PRM scoring (exact parity with prepare_prm_bundle.py)."""
    clean = str(txt or "").strip()
    if not clean:
        return []
    if len(clean) > 24000:
        clean = clean[:6000] + "\n\n" + clean[-18000:]
    raw = [c.strip() for c in clean.split("\n\n") if c.strip()]
    if len(raw) <= 1:
        raw = [c.strip() for c in clean.split("\n") if c.strip()]
    merged: list[str] = []
    for c in raw:
        if merged and len(c) < 30:
            merged[-1] = merged[-1] + "\n" + c
        else:
            merged.append(c)
    if len(merged) > 40:
        k = len(merged)
        step = k / 40.0
        merged = ["\n".join(merged[int(i * step) : int((i + 1) * step)]) for i in range(40)]
        merged = [m for m in merged if m.strip()]
    return merged


def _head_tail_truncate(ids: list[int], max_len: int) -> tuple[list[int], bool]:
    if len(ids) <= max_len:
        return ids, False
    hl = min(512, max_len // 4)
    return ids[:hl] + ids[-(max_len - hl) :], True


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _skipped_row(trace_key: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {
        "ep1_prob": 0.0,
        "ep1_margin": -40.0,
        "prm_min": 0.0,
        "prm_geo": 0.0,
        "prm_mean": 0.0,
        "prm_last": 0.0,
        "prm_prod": 0.0,
        "n_steps": 0,
        "n_tokens": 0,
        "token_truncated": False,
        "step_scores": [],
        "skipped": True,
        "latency_ms": 0.0,
    }
    if trace_key:
        out["trace_key"] = trace_key
    return out


class _LivePrmEngine:
    """Thread-safe GPU inference wrapper holding a single BF16 PeftModel."""

    def __init__(self, *, model: Any, tok: Any, max_len: int, lora_sha256: str, attn_impl: str, gpu_name: str) -> None:
        import torch
        import torch.nn.functional as F

        self.torch = torch
        self.F = F
        self.model = model
        self.tok = tok
        self.max_len = int(max_len)
        self.lora_sha256 = lora_sha256
        self.attn_impl = attn_impl
        self.gpu_name = gpu_name
        self.step_sep_id = tok.encode(STEP_SEP, add_special_tokens=False)[-1]
        self.lock = threading.Lock()
        self.total_scored = 0

    def score_one(self, *, problem: str, steps: list[str], trace_key: str = "", skip_prm: bool = False) -> dict[str, Any]:
        if skip_prm or (not steps):
            return _skipped_row(trace_key=trace_key)

        marked = STEP_SEP.join(steps) + STEP_SEP
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": problem},
            {"role": "assistant", "content": marked},
        ]
        conv_str = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        ids = self.tok.encode(conv_str, add_special_tokens=False)
        n_raw = len(ids)
        ids, trunc = _head_tail_truncate(ids, max_len=self.max_len)
        seps = [p for p, t in enumerate(ids) if t == self.step_sep_id]
        if not seps:
            if len(ids) >= 2:
                ids[-2] = self.step_sep_id
                seps = [len(ids) - 2]
            else:
                return _skipped_row(trace_key=trace_key)

        torch = self.torch
        F = self.F
        with self.lock:
            inp = torch.tensor(ids, dtype=torch.long).unsqueeze(0).cuda(non_blocking=True)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            with torch.inference_mode():
                out = self.model(input_ids=inp, use_cache=False, return_dict=True)
                logits = out[0] if isinstance(out, (tuple, list)) else (out.logits if hasattr(out, "logits") else out[0])
                lg = logits[0, seps].float()
                probs = F.softmax(lg, dim=-1)[:, 1].cpu().tolist()
                margins = (lg[:, 1] - lg[:, 0]).cpu().tolist()
            torch.cuda.synchronize()
            lat = (time.perf_counter() - ts) * 1000.0
            self.total_scored += 1

        m_last = float(margins[-1])
        if not (math.isfinite(m_last) and all(math.isfinite(float(x)) for x in probs)):
            raise RuntimeError(f"Non-finite PRM logits for {trace_key or 'trace'}: margin={m_last}")
        sc = [max(1e-6, min(1.0 - 1e-6, float(x))) for x in probs]
        ep1_prob = round(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, m_last)))), 6)
        row: dict[str, Any] = {
            "prm_min": round(min(sc), 6),
            "prm_geo": round(math.exp(sum(math.log(s) for s in sc) / len(sc)), 6),
            "prm_mean": round(sum(sc) / len(sc), 6),
            "prm_last": round(sc[-1], 6),
            "prm_prod": round(math.exp(sum(math.log(s) for s in sc)), 6),
            "n_steps": len(sc),
            "n_tokens": n_raw,
            "token_truncated": bool(trunc),
            "step_scores": [round(s, 4) for s in sc],
            "ep1_prob": ep1_prob,
            "ep1_margin": round(m_last, 6),
            "skipped": False,
            "latency_ms": round(lat, 2),
        }
        if trace_key:
            row["trace_key"] = trace_key
        return row

    def health_info(self) -> dict[str, Any]:
        torch = self.torch
        props = torch.cuda.get_device_properties(0)
        return {
            "ok": True,
            "gpu": self.gpu_name,
            "vram_total_gb": round(props.total_memory / (1024**3), 2),
            "vram_alloc_gb": round(torch.cuda.memory_allocated(0) / (1024**3), 2),
            "vram_peak_gb": round(torch.cuda.max_memory_allocated(0) / (1024**3), 2),
            "dtype": "bfloat16",
            "attn_impl": self.attn_impl,
            "max_len": self.max_len,
            "lora_sha256": self.lora_sha256,
            "total_scored": self.total_scored,
        }


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def _make_handler(
    *,
    health_fn: Callable[[], dict[str, Any]],
    score_fn: Callable[[str, list[str], str, bool], dict[str, Any]],
    auth_token: str,
) -> type[http.server.BaseHTTPRequestHandler]:
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/health":
                self._send_json(200, health_fn())
                return
            self._send_json(404, {"ok": False, "error": f"Unknown path: {self.path}"})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/score":
                self._send_json(404, {"ok": False, "error": f"Unknown path: {self.path}"})
                return
            if auth_token:
                hdr = str(self.headers.get("Authorization") or "")
                if hdr != f"Bearer {auth_token}":
                    self._send_json(401, {"ok": False, "error": "Unauthorized"})
                    return
            try:
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))
            except Exception as exc:  # noqa: BLE001
                self._send_json(400, {"ok": False, "error": f"Invalid JSON: {exc}"})
                return

            try:
                t0 = time.perf_counter()
                if isinstance(payload.get("items"), list):
                    results = []
                    for it in payload["items"]:
                        steps = it.get("steps")
                        if not isinstance(steps, list):
                            steps = clean_steps(str(it.get("response_text") or ""))
                        results.append(
                            score_fn(
                                str(it.get("problem") or ""),
                                [str(s) for s in steps],
                                str(it.get("trace_key") or ""),
                                bool(it.get("skip_prm", False)),
                            )
                        )
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "results": results,
                            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        },
                    )
                    return

                steps = payload.get("steps")
                if not isinstance(steps, list):
                    steps = clean_steps(str(payload.get("response_text") or ""))
                res = score_fn(
                    str(payload.get("problem") or ""),
                    [str(s) for s in steps],
                    str(payload.get("trace_key") or ""),
                    bool(payload.get("skip_prm", False)),
                )
                self._send_json(200, {"ok": True, **res})
            except Exception as exc:  # noqa: BLE001
                self._send_json(500, {"ok": False, "error": str(exc)})

    return _Handler


def _get_attn_impl() -> str:
    try:
        import flash_attn  # noqa: F401

        return "flash_attention_2"
    except ImportError:
        return "sdpa"


def _resolve_model_dir(local_dir: Path, repo_id: str) -> str:
    from huggingface_hub import snapshot_download

    marker = local_dir / ".download_complete"
    if marker.exists():
        return str(local_dir)
    path = snapshot_download(repo_id, local_dir=str(local_dir), max_workers=4)
    marker.write_text("ok\n", encoding="utf-8")
    return path


def _score_batch_file(
    model: Any,
    tok: Any,
    gz_path: Path,
    out_path: Path,
    *,
    max_len: int,
    is_s2b: bool,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
        raw = json.load(fh)
    probs_map: dict[str, str] = raw["p"]
    items: list[Any] = raw["i"]

    step_sep_id = tok.encode(STEP_SEP, add_special_tokens=False)[-1]
    done: set[str] = set()
    if out_path.exists():
        done = {str(json.loads(l)["trace_key"]) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()}
        if len(done) == len(items):
            lats = [float(json.loads(l)["latency_ms"]) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            return {"n": len(lats), "mean_ms": round(sum(lats) / max(1, len(lats)), 2)}

    t0 = time.time()
    lats: list[float] = []
    with out_path.open("a", encoding="utf-8") as fout:
        for idx, (tk, pid, steps) in enumerate(items):
            if tk in done:
                continue
            marked = STEP_SEP.join(steps) + STEP_SEP
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": probs_map[pid]},
                {"role": "assistant", "content": marked},
            ]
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
                out = model(input_ids=inp, use_cache=False, return_dict=True)
                logits = out[0] if isinstance(out, (tuple, list)) else (out.logits if hasattr(out, "logits") else out[0])
                lg = logits[0, seps].float()
                probs = F.softmax(lg, dim=-1)[:, 1].cpu().tolist()
                margins = (lg[:, 1] - lg[:, 0]).cpu().tolist()
            torch.cuda.synchronize()
            lat = (time.perf_counter() - ts) * 1000.0
            lats.append(lat)

            m_last = float(margins[-1])
            if not (math.isfinite(m_last) and all(math.isfinite(float(x)) for x in probs)):
                raise RuntimeError(f"Non-finite PRM logits for {tk}: margin={m_last}")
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
                row["ep1_prob"] = round(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, m_last)))), 6)
                row["ep1_margin"] = round(m_last, 6)
            fout.write(json.dumps(row) + "\n")
            if (idx + 1) % 200 == 0 or (idx + 1) == len(items):
                fout.flush()
                print(f"[{out_path.name}] {idx + 1}/{len(items)} elapsed={time.time() - t0:.1f}s", flush=True)

    all_lats = [float(json.loads(l)["latency_ms"]) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {"n": len(all_lats), "mean_ms": round(sum(all_lats) / max(1, len(all_lats)), 2)}


def _run_self_test() -> None:
    """CPU-only verification of clean_steps, truncation, HTTP /health + /score + auth."""
    steps = clean_steps(
        "Step 1: Let us evaluate the expression carefully so that x equals 2.\n\n"
        "Step 2: Adding 2 and 2 gives 4, so the final answer is \\boxed{4}."
    )
    assert len(steps) == 2
    merged_short = clean_steps("Step 1: compute the main algebraic identity thoroughly.\n\n\\boxed{4}")
    assert len(merged_short) == 1
    assert clean_steps("") == []
    long_steps = clean_steps("\n\n".join(f"Paragraph {i}: intermediate algebra line with enough characters." for i in range(60)))
    assert len(long_steps) <= 40

    ids = list(range(6000))
    trunc_ids, is_trunc = _head_tail_truncate(ids, max_len=4096)
    assert is_trunc and len(trunc_ids) == 4096 and trunc_ids[:512] == ids[:512] and trunc_ids[-1] == 5999

    def _mock_health() -> dict[str, Any]:
        return {"ok": True, "gpu": "CPU_MOCK", "max_len": 4096}

    def _mock_score(problem: str, st: list[str], trace_key: str, skip_prm: bool) -> dict[str, Any]:
        if skip_prm or not st:
            return _skipped_row(trace_key=trace_key)
        return {
            "trace_key": trace_key,
            "ep1_prob": 0.875,
            "ep1_margin": 1.94591,
            "prm_last": 0.875,
            "prm_min": 0.8,
            "prm_mean": 0.85,
            "n_steps": len(st),
            "n_tokens": 128,
            "token_truncated": False,
            "skipped": False,
            "latency_ms": 1.2,
        }

    token = "test_secret_token"
    handler = _make_handler(health_fn=_mock_health, score_fn=_mock_score, auth_token=token)
    srv = _ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
            h_obj = json.loads(resp.read().decode("utf-8"))
        assert h_obj["ok"] and h_obj["gpu"] == "CPU_MOCK"

        # Verify 401 on missing bearer token
        req_unauth = urllib.request.Request(
            f"http://127.0.0.1:{port}/score",
            data=json.dumps({"problem": "1+1?", "response_text": "2"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        got_401 = False
        try:
            urllib.request.urlopen(req_unauth, timeout=5)
        except urllib.error.HTTPError as he:
            got_401 = he.code == 401
        assert got_401

        # Verify batch scoring with auth token + skip_prm handling
        req_ok = urllib.request.Request(
            f"http://127.0.0.1:{port}/score",
            data=json.dumps(
                {
                    "items": [
                        {"trace_key": "t0", "problem": "1+1?", "response_text": "Step A: 1+1=2.\n\n\\boxed{2}"},
                        {"trace_key": "t1", "problem": "1+1?", "response_text": "", "skip_prm": True},
                    ]
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
            method="POST",
        )
        with urllib.request.urlopen(req_ok, timeout=5) as resp:
            res_obj = json.loads(resp.read().decode("utf-8"))
        assert res_obj["ok"] and len(res_obj["results"]) == 2
        assert res_obj["results"][0]["ep1_prob"] == 0.875 and res_obj["results"][1]["skipped"] is True
    finally:
        srv.shutdown()
        srv.server_close()
    print("[colab-prm] --self-test PASSED (steps, truncation, HTTP /health, /score, auth 401, batch)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab L4 BF16 PRM server and batch scorer.")
    parser.add_argument("--mode", choices=("server", "batch"), default="server")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--auth-token", default=os.environ.get("PRM_AUTH_TOKEN", ""))
    parser.add_argument("--lora-dir", type=Path, default=Path("/content/lora_full310_ep1"))
    parser.add_argument("--models-root", type=Path, default=Path("/content/models"))
    parser.add_argument("--max-len", type=int, default=4096)
    parser.add_argument("--input-gz", type=Path, default=Path("/content/blind120_prm_inputs.json.gz"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/scores"))
    parser.add_argument("--prefix", default="blind120")
    parser.add_argument("--stage2b-only", action="store_true", help="Skip base stage0 pass and run only LoRA stage2b scoring")
    args = parser.parse_args()

    if args.self_test:
        _run_self_test()
        return

    import torch
    from peft import PeftModel
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    weights_p = args.lora_dir / "adapter_model.safetensors"
    if not weights_p.exists():
        raise FileNotFoundError(f"Missing LoRA weights: {weights_p}")
    lora_sha = _sha256_file(weights_p)
    attn_impl = _get_attn_impl()
    gpu_name = torch.cuda.get_device_name(0)
    args.models_root.mkdir(parents=True, exist_ok=True)
    qwen_dir = _resolve_model_dir(args.models_root / "Qwen2.5-Math-PRM-7B", QWEN_REPO)
    print(f"[colab-prm] Loading {QWEN_REPO} on {gpu_name} (attn={attn_impl}, max_len={args.max_len})...", flush=True)
    tok = AutoTokenizer.from_pretrained(qwen_dir, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(qwen_dir, trust_remote_code=True)
    if getattr(cfg, "pad_token_id", None) is None:
        cfg.pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else getattr(cfg, "eos_token_id", 151643)
    base_model = AutoModel.from_pretrained(
        qwen_dir, config=cfg, torch_dtype=torch.bfloat16, attn_implementation=attn_impl, trust_remote_code=True
    ).cuda().eval()

    if args.mode == "batch":
        args.out_dir.mkdir(parents=True, exist_ok=True)
        s0_stat = None
        if not args.stage2b_only:
            base_engine = _LivePrmEngine(
                model=base_model,
                tok=tok,
                max_len=args.max_len,
                lora_sha256="stage0_base",
                attn_impl=attn_impl,
                gpu_name=gpu_name,
            )
            g0 = base_engine.score_one(problem="Find x: 2x=4.", steps=["Divide by 2: x=2.", "\\boxed{2}"], trace_key="s0_good")
            b0 = base_engine.score_one(problem="Find x: 2x=4.", steps=["Multiply by 2: x=8.", "\\boxed{8}"], trace_key="s0_bad")
            if not (math.isfinite(g0["ep1_margin"]) and math.isfinite(b0["ep1_margin"]) and g0["ep1_margin"] > b0["ep1_margin"]):
                raise RuntimeError(f"Stage0 PRM sanity check failed: good={g0} bad={b0}")
            print(f"[colab-prm] Stage0 Sanity OK: good_m={g0['ep1_margin']:.3f} bad_m={b0['ep1_margin']:.3f}", flush=True)
            s0_stat = _score_batch_file(
                base_model, tok, args.input_gz, args.out_dir / f"{args.prefix}_stage0_scores.jsonl", max_len=args.max_len, is_s2b=False
            )
        s2b_model = PeftModel.from_pretrained(base_model, str(args.lora_dir)).cuda().eval()
        engine = _LivePrmEngine(model=s2b_model, tok=tok, max_len=args.max_len, lora_sha256=lora_sha, attn_impl=attn_impl, gpu_name=gpu_name)
        g_sc = engine.score_one(problem="Find x: 2x=4.", steps=["Divide by 2: x=2.", "\\boxed{2}"], trace_key="sanity_good")
        b_sc = engine.score_one(problem="Find x: 2x=4.", steps=["Multiply by 2: x=8.", "\\boxed{8}"], trace_key="sanity_bad")
        if not (math.isfinite(g_sc["ep1_margin"]) and math.isfinite(b_sc["ep1_margin"]) and g_sc["ep1_margin"] > b_sc["ep1_margin"]):
            raise RuntimeError(f"Batch PRM sanity check failed (possible NaN/transformers mismatch): good={g_sc} bad={b_sc}")
        print(f"[colab-prm] Sanity OK: good_m={g_sc['ep1_margin']:.3f} bad_m={b_sc['ep1_margin']:.3f}", flush=True)
        s2b_stat = _score_batch_file(
            s2b_model, tok, args.input_gz, args.out_dir / f"{args.prefix}_stage2b_scores.jsonl", max_len=args.max_len, is_s2b=True
        )
        summary = {
            "gpu": gpu_name,
            "lora_sha256": lora_sha,
            "vram_peak_gb": round(torch.cuda.max_memory_allocated(0) / (1024**3), 2),
            "stage0_p_zs": s0_stat,
            "stage2b_p_adapt": s2b_stat,
        }
        (args.out_dir / f"{args.prefix}_timing_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print("[colab-prm] BATCH COMPLETE:", json.dumps(summary), flush=True)
        return

    s2b_model = PeftModel.from_pretrained(base_model, str(args.lora_dir)).cuda().eval()
    engine = _LivePrmEngine(
        model=s2b_model, tok=tok, max_len=args.max_len, lora_sha256=lora_sha, attn_impl=attn_impl, gpu_name=gpu_name
    )
    # Warm up CUDA allocator once
    warm = engine.score_one(problem="What is 2+2?", steps=["2 + 2 = 4.", "\\boxed{4}"], trace_key="warmup")
    print(f"[colab-prm] Warmup OK ({warm['latency_ms']:.1f}ms), {json.dumps(engine.health_info())}", flush=True)

    handler = _make_handler(health_fn=engine.health_info, score_fn=lambda p, st, tk, sk: engine.score_one(problem=p, steps=st, trace_key=tk, skip_prm=sk), auth_token=args.auth_token)
    srv = _ThreadingHTTPServer((args.host, args.port), handler)
    print(f"[colab-prm] LISTENING on http://{args.host}:{args.port} (auth={'on' if args.auth_token else 'off'})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
