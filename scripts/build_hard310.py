"""CLI to freeze the 310-problem hard benchmark split (data/track3-hard310)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ricl_experiment.datasets.hard310 import build_hard310_split


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/track3-hard310"))
    parser.add_argument("--omni-quota", type=int, default=150)
    parser.add_argument("--dedup-threshold", type=float, default=0.97)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    manifest = build_hard310_split(
        repo_root,
        args.output_dir,
        omni_quota=args.omni_quota,
        dedup_threshold=args.dedup_threshold,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
