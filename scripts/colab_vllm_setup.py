"""Colab GPU setup script: unpack workspace tarball, ensure dependencies, and start local vLLM Server."""

from __future__ import annotations

import importlib.util
import inspect
import json
import os
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

WORKSPACE = Path("/content/workspace")
BUNDLE_TAR = Path("/content/ricl_bundle.tar.gz")
VLLM_LOG = Path("/content/vllm.log")


def _extract_bundle() -> None:
    if not BUNDLE_TAR.is_file():
        return
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    with tarfile.open(BUNDLE_TAR, "r:gz") as tar:
        kw = {"filter": "data"} if "filter" in inspect.signature(tar.extractall).parameters else {}
        tar.extractall(WORKSPACE, **kw)
    print(f"Extracted {BUNDLE_TAR} -> {WORKSPACE}")


def _ensure_packages() -> None:
    needed: list[str] = []
    for mod, pkg in (
        ("vllm", "vllm"),
        ("sympy", "sympy"),
        ("scipy", "scipy"),
        ("matplotlib", "matplotlib"),
        ("pydantic", "pydantic"),
        ("pandas", "pandas"),
    ):
        if importlib.util.find_spec(mod) is None:
            needed.append(pkg)
    if needed:
        print(f"Installing missing packages: {needed}", flush=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", *needed],
            check=True,
        )


def _serving_models(port: int) -> list[str]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://127.0.0.1:{port}/v1/models", timeout=3.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [item.get("id", "") for item in data.get("data", []) if isinstance(item, dict)]
    except (urllib.error.URLError, OSError, json.JSONDecodeError):
        return []


VLLM_PID = Path("/content/vllm.pid")


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _ensure_vllm_server(model: str, port: int, max_model_len: int, gpu_util: float) -> None:
    if model in _serving_models(port):
        print(f"vLLM already serving {model} on 127.0.0.1:{port}", flush=True)
        return

    already_starting = False
    if VLLM_PID.is_file():
        try:
            pid = int(VLLM_PID.read_text(encoding="utf-8").strip())
            already_starting = _pid_alive(pid)
        except ValueError:
            already_starting = False

    if not already_starting:
        cmd = [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            model,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--max-model-len",
            str(max_model_len),
            "--gpu-memory-utilization",
            str(gpu_util),
            "--enable-prefix-caching",
            "--dtype",
            "auto",
        ]
        print(f"Starting vLLM server: {' '.join(cmd)}", flush=True)
        log_fh = VLLM_LOG.open("ab")
        proc = subprocess.Popen(
            cmd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
        VLLM_PID.write_text(str(proc.pid), encoding="utf-8")
    else:
        print(f"Waiting for existing vLLM process on 127.0.0.1:{port}", flush=True)

    deadline = time.monotonic() + 420.0
    while time.monotonic() < deadline:
        models = _serving_models(port)
        if model in models:
            print(f"vLLM ready on 127.0.0.1:{port}, models={models}", flush=True)
            return
        time.sleep(3.0)

    tail = VLLM_LOG.read_text(encoding="utf-8", errors="replace")[-3000:] if VLLM_LOG.is_file() else ""
    raise RuntimeError(f"vLLM failed to serve {model} within 420s.\nLog tail:\n{tail}")


def main() -> int:
    model = os.environ.get("VLLM_MODEL", "Qwen/Qwen3-8B").strip()
    port = int(os.environ.get("VLLM_PORT", "8000"))
    max_model_len = int(os.environ.get("VLLM_MAX_MODEL_LEN", "32768"))
    gpu_util = float(os.environ.get("VLLM_GPU_UTIL", "0.90"))
    _extract_bundle()
    _ensure_packages()
    _ensure_vllm_server(model, port, max_model_len, gpu_util)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
