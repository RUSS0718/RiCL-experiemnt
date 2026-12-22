"""Standalone Colab runner for BF16 PRM scoring on WP21 Reserve 80 (2,560 anchor traces).

Executed via ``colab_run_script`` after uploading:
  - /content/colab_l4_prm_service.py
  - /content/lora_full310_ep1/adapter_model.safetensors
  - /content/lora_full310_ep1/adapter_config.json
  - /content/reserve80_prm_inputs.json.gz

CRITICAL: Installs transformers==4.51.3 via pip BEFORE launching the batch scorer
in a clean subprocess so pre-installed transformers 5.x is NEVER imported.
Supports checkpoint resume by trace_key across Colab segments.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

EXPECTED_LORA_SHA256 = "af8239b2ecc60aee9db3d2d2b6accc97cdc9f08a263f72f8011637d2cd8c9687"
WORK_DIR = Path("/content")
SERVICE_SCRIPT = WORK_DIR / "colab_l4_prm_service.py"
LORA_DIR = WORK_DIR / "lora_full310_ep1"
WEIGHTS_PATH = LORA_DIR / "adapter_model.safetensors"
MODELS_ROOT = WORK_DIR / "models"
INPUT_GZ = WORK_DIR / "reserve80_prm_inputs.json.gz"
OUT_DIR = WORK_DIR / "scores"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    for req in (SERVICE_SCRIPT, WEIGHTS_PATH, LORA_DIR / "adapter_config.json", INPUT_GZ):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required Colab file: {req}")

    actual_lora_sha = _sha256_file(WEIGHTS_PATH)
    if actual_lora_sha != EXPECTED_LORA_SHA256:
        raise RuntimeError(f"LoRA SHA-256 mismatch: {actual_lora_sha} != {EXPECTED_LORA_SHA256}")

    # Pin transformers==4.51.3 cleanly BEFORE importing transformers in any scoring process
    print("[colab-runner] Installing transformers==4.51.3 + peft/accelerate/safetensors...", flush=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "transformers==4.51.3",
            "peft>=0.22.0",
            "accelerate>=0.34.0",
            "safetensors",
        ],
        check=True,
    )

    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import transformers, torch; "
                "assert transformers.__version__ == '4.51.3', f'Got {transformers.__version__}'; "
                "assert torch.cuda.is_available(), 'CUDA GPU unavailable'; "
                "print('[colab-runner] Verified transformers==4.51.3, GPU=', torch.cuda.get_device_name(0))"
            ),
        ],
        check=True,
    )
    subprocess.run([sys.executable, str(SERVICE_SCRIPT), "--self-test"], check=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            str(SERVICE_SCRIPT),
            "--mode",
            "batch",
            "--lora-dir",
            str(LORA_DIR),
            "--models-root",
            str(MODELS_ROOT),
            "--max-len",
            "4096",
            "--input-gz",
            str(INPUT_GZ),
            "--out-dir",
            str(OUT_DIR),
            "--prefix",
            "reserve80",
        ],
        check=True,
    )

    with gzip.open(INPUT_GZ, "rt", encoding="utf-8") as fh:
        expected_n = len(json.load(fh)["i"])

    for fname, req_field in (("reserve80_stage0_scores.jsonl", "prm_last"), ("reserve80_stage2b_scores.jsonl", "ep1_prob")):
        fpath = OUT_DIR / fname
        lines = [line for line in fpath.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(lines) != expected_n:
            raise RuntimeError(f"Score count mismatch for {fname}: {len(lines)} != {expected_n}")
        seen_keys: set[str] = set()
        for line in lines:
            obj = json.loads(line)
            tk = str(obj["trace_key"])
            if tk in seen_keys:
                raise RuntimeError(f"Duplicate trace_key in {fname}: {tk}")
            seen_keys.add(tk)
            val = float(obj[req_field])
            if (not math.isfinite(val)) or val < 0.0 or val > 1.0:
                raise RuntimeError(f"Invalid {req_field} in {fname} for {tk}: {val}")

    summary = json.loads((OUT_DIR / "reserve80_timing_summary.json").read_text(encoding="utf-8"))
    print(f"[colab-runner] VERIFIED ALL {expected_n} SCORES COMPLETE: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
