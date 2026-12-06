"""Minimal shared state schema and provenance-enforced view projection (G0.1)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

EvidenceKind = Literal["raw_observation", "claim", "hypothesis"]
EvidenceValidity = Literal["current", "stale", "unknown"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def stable_hash(obj: Any) -> str:
    """Compute a deterministic SHA-256 hex digest for JSON-serializable objects."""
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass
class Observation:
    step: int
    actor_id: str
    action_type: str
    action_payload: dict[str, Any]
    output: str
    ok: bool
    env_version: int
    created_at: str = field(default_factory=utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceItem:
    id: str
    kind: EvidenceKind
    payload: Any
    source_actor: str
    source_action: str
    parents: list[str]
    env_version: int
    created_at: str = field(default_factory=utc_now_iso)
    visibility: str = "shared"  # "private:<actor>" | "shared" | "quarantined"
    validity: EvidenceValidity = "current"
    evidence_grade: str = "unverified"  # "executable_verified" | "env_observed" | "model_proposed"
    ancestor_group_id: str | None = None
    applicable_files: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Candidate:
    candidate_id: str
    actor_id: str
    content: str
    action_family: str = ""
    parents: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Checkpoint:
    checkpoint_id: str
    task_id: str
    env_hash: str
    public_context_hash: str
    env_snapshot_or_replay_recipe: str
    step: int
    remaining_budget: dict[str, Any]
    state_schema_version: str = "vnext-state-v1"
    file_versions: dict[str, int] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class InterventionEvent:
    event_id: str
    step: int
    action: str
    reason: str
    checkpoint_id: str | None = None
    policy_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)


@dataclass
class SharedState:
    task_id: str
    episode_id: str
    state_version: int
    public_task: dict[str, Any]
    observation_log: list[Observation] = field(default_factory=list)
    evidence: dict[str, EvidenceItem] = field(default_factory=dict)
    candidates: list[Candidate] = field(default_factory=list)
    checkpoints: dict[str, Checkpoint] = field(default_factory=dict)
    budget: dict[str, Any] = field(default_factory=dict)
    controller_events: list[InterventionEvent] = field(default_factory=list)
    file_versions: dict[str, int] = field(default_factory=dict)

    def public_context_hash(self) -> str:
        return stable_hash(
            {
                "task_id": self.task_id,
                "public_task": self.public_task,
                "state_version": self.state_version,
            }
        )

    def mark_file_modified(self, rel_path: str) -> int:
        """Increment file version and invalidate stale evidence items referencing that file."""
        new_ver = self.file_versions.get(rel_path, 0) + 1
        self.file_versions[rel_path] = new_ver
        self.state_version += 1
        for item in self.evidence.values():
            if item.validity == "current" and (
                rel_path in item.applicable_files or item.env_version < self.state_version
            ):
                if item.kind != "raw_observation" or rel_path in item.applicable_files:
                    item.validity = "stale"
        return new_ver


# Forbidden keys that must never appear in solver/controller public views.
FORBIDDEN_LEAK_KEYS = frozenset(
    {
        "gold",
        "answer_key",
        "canonical_solution",
        "hidden_tests",
        "hidden_eval",
        "reference_patch",
        "y_true",
        "Y_true",
        "oracle_label",
    }
)


def _strip_forbidden(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: _strip_forbidden(v)
            for k, v in obj.items()
            if k not in FORBIDDEN_LEAK_KEYS
        }
    if isinstance(obj, list):
        return [_strip_forbidden(x) for x in obj]
    return obj


def project_view(state: SharedState, policy: str, actor_id: str) -> dict[str, Any]:
    """Generate a strictly permission-scoped public view for an actor.

    Policies:
      - "independent": No shared evidence or peer candidates from other actors.
      - "raw_only": Shared raw_observation items + actor's own private items; no peer hypotheses.
      - "provenance_aware": Shared raw_observation + corroborated/unquarantined hypotheses + own items.
      - "full_shared": All non-quarantined shared items + own private items.
    """
    if policy not in {"independent", "raw_only", "provenance_aware", "full_shared"}:
        raise ValueError(f"Unknown visibility policy: {policy}")

    visible_evidence: list[dict[str, Any]] = []
    seen_ancestors: set[str] = set()

    for item in state.evidence.values():
        is_own = item.source_actor == actor_id or item.visibility == f"private:{actor_id}"
        if item.visibility == "quarantined" and not is_own:
            continue
        if policy == "independent":
            if not is_own:
                continue
        elif policy == "raw_only":
            if not is_own and item.kind != "raw_observation":
                continue
        elif policy == "provenance_aware":
            if not is_own:
                if item.visibility != "shared":
                    continue
                if item.kind == "hypothesis":
                    # Single-source uncorroborated hypotheses remain held unless corroborated
                    # or explicitly released under provenance policy.
                    if item.evidence_grade == "held_single_source":
                        continue
                    anc = item.ancestor_group_id or item.id
                    if anc in seen_ancestors:
                        continue
                    seen_ancestors.add(anc)
        elif policy == "full_shared":
            if not is_own and item.visibility != "shared":
                continue

        visible_evidence.append(item.to_dict())

    if policy == "independent":
        visible_obs = [
            o.to_dict() for o in state.observation_log if o.actor_id == actor_id
        ]
        visible_cands = [
            asdict(c) for c in state.candidates if c.actor_id == actor_id
        ]
    else:
        visible_obs = [o.to_dict() for o in state.observation_log]
        visible_cands = [asdict(c) for c in state.candidates]

    return _strip_forbidden(
        {
            "task_id": state.task_id,
            "episode_id": state.episode_id,
            "state_version": state.state_version,
            "actor_id": actor_id,
            "visibility_policy": policy,
            "public_task": state.public_task,
            "observations": visible_obs,
            "evidence": visible_evidence,
            "candidates": visible_cands,
            "file_versions": dict(state.file_versions),
        }
    )
