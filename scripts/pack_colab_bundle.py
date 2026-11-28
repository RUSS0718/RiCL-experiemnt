"""Pack Challenge-Cup-2026 + RiCL_experiment + dataset into a clean tarball for Colab GPU."""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import tarfile
from pathlib import Path


def _add_path(tar: tarfile.TarFile, src: Path, arcname: str) -> None:
    for item in sorted(src.rglob("*")):
        if "__pycache__" in item.parts or ".pytest_cache" in item.parts or item.suffix == ".pyc":
            continue
        rel = item.relative_to(src)
        tar.add(item, arcname=f"{arcname}/{rel.as_posix()}")


def pack_bundle(
    *,
    runtime_dir: Path,
    exp_dir: Path,
    dataset_dir: Path,
    output_tar: Path,
    limit_problems: int | None = None,
) -> dict[str, str | int]:
    """Create a reproducible tarball with pinned runtime SHA and optional problem subset."""
    runtime_dir = runtime_dir.resolve()
    exp_dir = exp_dir.resolve()
    dataset_dir = dataset_dir.resolve()
    output_tar = output_tar.resolve()
    output_tar.parent.mkdir(parents=True, exist_ok=True)

    rev = subprocess.check_output(
        ["git", "-C", str(runtime_dir), "rev-parse", "HEAD"], text=True
    ).strip()

    with tarfile.open(output_tar, "w:gz") as tar:
        _add_path(tar, runtime_dir / "ricl_runtime", "Challenge-Cup-2026/ricl_runtime")
        rev_bytes = (rev + "\n").encode("utf-8")
        info = tarfile.TarInfo("Challenge-Cup-2026/RUNTIME_REV")
        info.size = len(rev_bytes)
        tar.addfile(info, io.BytesIO(rev_bytes))

        _add_path(tar, exp_dir / "src", "RiCL_experiment/src")
        _add_path(tar, exp_dir / "scripts", "RiCL_experiment/scripts")

        probs_file = dataset_dir / "problems.jsonl"
        ak_file = dataset_dir / "answer_key.jsonl"
        prob_lines = [l for l in probs_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        ak_lines = [l for l in ak_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        if limit_problems is not None:
            prob_lines = prob_lines[:limit_problems]
            keep_ids = {json.loads(l)["problem_id"] for l in prob_lines}
            ak_lines = [l for l in ak_lines if json.loads(l)["problem_id"] in keep_ids]

        ds_arc = f"RiCL_experiment/data/{dataset_dir.name}"
        for name, lines in (("problems.jsonl", prob_lines), ("answer_key.jsonl", ak_lines)):
            data = ("\n".join(lines) + "\n").encode("utf-8")
            ti = tarfile.TarInfo(f"{ds_arc}/{name}")
            ti.size = len(data)
            tar.addfile(ti, io.BytesIO(data))
        for extra in ("manifest.json", "metadata.json"):
            p = dataset_dir / extra
            if p.is_file():
                tar.add(p, arcname=f"{ds_arc}/{extra}")

    return {
        "output_tar": str(output_tar),
        "size_bytes": output_tar.stat().st_size,
        "runtime_rev": rev,
        "dataset_arc": ds_arc,
        "problem_count": len(prob_lines),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", type=Path, default=Path(r"D:\project\工程化MathAgent\Challenge-Cup-2026"))
    parser.add_argument("--exp-dir", type=Path, default=Path(r"D:\project\RiCL_experiment"))
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-tar", type=Path, default=Path("artifacts/colab_bundle.tar.gz"))
    parser.add_argument("--limit-problems", type=int, default=None)
    args = parser.parse_args()
    report = pack_bundle(
        runtime_dir=args.runtime_dir,
        exp_dir=args.exp_dir,
        dataset_dir=args.dataset_dir,
        output_tar=args.output_tar,
        limit_problems=args.limit_problems,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
