"""Colab GPU runner: point Track 1 / A5 scripts at local vLLM with chunked resume + wall guard."""

from __future__ import annotations

import json
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

WORKSPACE = Path("/content/workspace")
BUNDLE_TAR = Path("/content/ricl_bundle.tar.gz")
RUNTIME_DIR = WORKSPACE / "Challenge-Cup-2026"
EXP_DIR = WORKSPACE / "RiCL_experiment"


def _ensure_workspace() -> None:
    if not (RUNTIME_DIR / "ricl_runtime").is_dir() and BUNDLE_TAR.is_file():
        WORKSPACE.mkdir(parents=True, exist_ok=True)
        with tarfile.open(BUNDLE_TAR, "r:gz") as tar:
            tar.extractall(WORKSPACE, filter="data")


def _verify_vllm(model: str, port: int) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"http://127.0.0.1:{port}/v1/models", timeout=5.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    models = [item.get("id", "") for item in data.get("data", []) if isinstance(item, dict)]
    if model not in models:
        raise RuntimeError(f"vLLM 127.0.0.1:{port} is not serving {model}; available={models}")


def main() -> int:
    _ensure_workspace()
    model = os.environ.get("VLLM_MODEL", "Qwen/Qwen3-8B").strip()
    port = int(os.environ.get("VLLM_PORT", "8000"))
    _verify_vllm(model, port)

    rev_file = RUNTIME_DIR / "RUNTIME_REV"
    rev = os.environ.get("RICL_RUNTIME_REV") or (
        rev_file.read_text(encoding="utf-8").strip() if rev_file.is_file() else ""
    )
    os.environ["BASE_URL"] = f"http://127.0.0.1:{port}/v1"
    os.environ["MODEL"] = model
    # Use a high-entropy local sentinel (chat_completions.py rejects echoed API_KEY substrings).
    os.environ["API_KEY"] = os.environ.get("VLLM_API_KEY", "vllm-local-key-9f8e7d6c")
    os.environ["RICL_RUNTIME_REV"] = rev

    sys.path.insert(0, str(RUNTIME_DIR))
    sys.path.insert(0, str(EXP_DIR / "src"))

    mode = os.environ.get("RUNNER_MODE", "phase_c").strip()
    dataset_name = os.environ.get("DATASET_NAME", "track1-dev30-v2").strip()
    dataset_dir = EXP_DIR / "data" / dataset_name
    output_dir = Path(os.environ.get("OUTPUT_DIR", f"/content/runs/{dataset_name}"))
    max_wall_s = float(os.environ.get("MAX_WALL_S", "450"))
    max_workers = int(os.environ.get("MAX_WORKERS", "8"))
    token_limit = int(os.environ.get("TOKEN_LIMIT", "32768"))
    request_limit = int(os.environ.get("REQUEST_LIMIT", "8"))
    max_tokens = int(os.environ.get("MAX_TOKENS", "8192"))
    reasoning_effort = os.environ.get("REASONING_EFFORT", "high").strip()
    conditions = [c.strip() for c in os.environ.get("CONDITIONS", "B1,RiCL_v0.2").split(",") if c.strip()]

    if mode == "phase_c":
        from ricl_experiment.track1_phase_c import run_phase_c

        summary = run_phase_c(
            RUNTIME_DIR,
            dataset_dir,
            None,
            output_dir,
            base_url=os.environ["BASE_URL"],
            model=model,
            conditions=conditions,
            token_limit=token_limit,
            request_limit=request_limit,
            cost_limit_usd="0.25",
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            max_workers=max_workers,
            resume=True,
            max_wall_seconds=max_wall_s,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return 0

    if mode == "b1sc":
        from ricl_experiment.track1_phase_c import run_b1_sc_runtime

        summary = run_b1_sc_runtime(
            RUNTIME_DIR,
            dataset_dir,
            output_dir,
            base_url=os.environ["BASE_URL"],
            model=model,
            n_rollouts=int(os.environ.get("N_ROLLOUTS", "3")),
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            token_limit=token_limit,
            cost_limit_usd="0.25",
            max_workers=max_workers,
            resume=True,
            max_wall_seconds=max_wall_s,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return 0

    if mode == "a5_ccl":
        from ricl_experiment.ccl_replay import run_a5_colab_stage

        summary = run_a5_colab_stage(
            runtime_dir=RUNTIME_DIR,
            dataset_dir=dataset_dir,
            output_dir=output_dir,
            base_url=os.environ["BASE_URL"],
            model=model,
            stage=os.environ.get("A5_STAGE", "harvest"),
            max_workers=max_workers,
            max_wall_seconds=max_wall_s,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return 0

    raise ValueError(f"Unsupported RUNNER_MODE: {mode}")


if __name__ == "__main__":
    raise SystemExit(main())
