"""Provenance- and version-gated context asset extraction and auditing for Direction B."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class AssetItem:
    asset_id: str
    kind: str  # "file_fact" | "error_trace" | "public_test_result" | "failed_attempt"
    summary: str
    applicable_files: list[str]
    env_version: int
    file_versions: dict[str, int]
    step: int
    validity: str = "current"  # "current" | "stale" | "unknown"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_assets_from_history(history: list[dict[str, Any]]) -> list[AssetItem]:
    """Build structured context assets from observable tool observations."""
    assets: list[AssetItem] = []
    for idx, ev in enumerate(history):
        atype = str(ev.get("action_type") or "")
        ok = bool(ev.get("ok", False))
        out = str(ev.get("output") or "")[:360]
        fvers = dict(ev.get("file_versions") or {})
        step = int(ev.get("step") or idx + 1)

        if atype == "read_file":
            rel = str((ev.get("action_payload") or {}).get("path") or "solution.py")
            assets.append(
                AssetItem(
                    asset_id=f"asset_{idx}_{atype}",
                    kind="file_fact",
                    summary=f"[step {step}] Read {rel} (v{fvers.get(rel, 1)}): {out[:220]}",
                    applicable_files=[rel],
                    env_version=step,
                    file_versions=fvers,
                    step=step,
                )
            )
        elif atype == "run_public_check":
            assets.append(
                AssetItem(
                    asset_id=f"asset_{idx}_{atype}",
                    kind="public_test_result" if ok else "error_trace",
                    summary=f"[step {step}] public_check ok={ok} (sol_v{fvers.get('solution.py', 1)}): {out[:240]}",
                    applicable_files=["solution.py", "public_check.py"],
                    env_version=step,
                    file_versions=fvers,
                    step=step,
                )
            )
        elif atype == "write_file":
            rel = str((ev.get("action_payload") or {}).get("path") or "solution.py")
            assets.append(
                AssetItem(
                    asset_id=f"asset_{idx}_{atype}",
                    kind="failed_attempt" if not ok else "file_fact",
                    summary=f"[step {step}] Write {rel} -> v{fvers.get(rel, 1)} (ok={ok})",
                    applicable_files=[rel],
                    env_version=step,
                    file_versions=fvers,
                    step=step,
                )
            )
    return assets


def audit_assets_against_versions(
    assets: list[AssetItem],
    target_file_versions: dict[str, int],
) -> list[AssetItem]:
    """Mark assets as stale if any referenced file changed version relative to target workspace."""
    out: list[AssetItem] = []
    for a in assets:
        item = AssetItem(**asdict(a))
        stale = False
        for rel in item.applicable_files:
            captured_v = item.file_versions.get(rel)
            curr_v = target_file_versions.get(rel)
            if captured_v is not None and curr_v is not None and captured_v != curr_v:
                stale = True
                break
        if stale:
            item.validity = "stale"
        elif item.kind == "failed_attempt":
            item.validity = "stale"
        else:
            item.validity = "current"
        out.append(item)
    return out


def select_assets_for_arm(
    *,
    arm: str,
    assets: list[AssetItem],
    target_file_versions: dict[str, int],
    seed: int,
    max_items: int = 4,
) -> tuple[list[AssetItem], dict[str, Any]]:
    """Select context assets according to MSB2 arm policy and record provenance stats."""
    audited = audit_assets_against_versions(assets, target_file_versions)
    n_avail = len(audited)
    n_stale = sum(1 for a in audited if a.validity == "stale")

    if arm == "B2-0":
        selected: list[AssetItem] = []
    elif arm == "B2-All":
        selected = audited[-max_items:]
    elif arm == "B2-Rand":
        rng = random.Random(seed)
        k = min(max_items, n_avail)
        selected = rng.sample(audited, k) if k > 0 else []
    elif arm == "B2-Recent":
        # Recency filter without provenance/version check
        selected = audited[-max_items:]
    elif arm == "B2-Sel":
        # Keep only current/valid observations (prefer spec.md/error_trace matching current version);
        # drop stale file summaries and failed attempts.
        valid = [a for a in audited if a.validity == "current"]
        selected = valid[-max_items:]
    else:
        selected = audited[-max_items:]

    audit = {
        "available": n_avail,
        "stale": n_stale,
        "selected": len(selected),
        "selected_ids": [a.asset_id for a in selected],
        "selected_stale_count": sum(1 for a in selected if a.validity == "stale"),
    }
    return selected, audit
