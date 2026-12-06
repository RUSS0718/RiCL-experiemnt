"""Stage C0: No-Gold counterfactual skill violation attribution & evidence-guided scope evolution."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .benchmarks import GoldRecord, PublicTask
from .guards import extract_pre_prompt_features, inspect_db_meta
from .prompts import build_solver_prompt
from .providers import LLMClient
from .relation_checker import RelationReport, RichSchemaDBCache, run_relation_checks
from .skill_bank import Skill
from .sql_sandbox import evaluate_execution_match, execute_sql_readonly, extract_sql


@dataclass
class AttributionOutcome:
    """Result of comparing do(S=0) vs do(S=1) relation checks on the same frozen task."""

    skill_id: str
    task_id: str
    status_do_s0: str
    status_do_s1: str
    attribution: str  # "skill_introduced_violation" | "skill_resolved_violation" | "shared_violation_unattributed" | "uninformative"
    violated_relations_added: tuple[str, ...]
    evidence_summary: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def attribute_skill_violation(
    *,
    skill_id: str,
    task_id: str,
    rep_s0: RelationReport,
    rep_s1: RelationReport,
) -> AttributionOutcome:
    """Attribute a local semantic relation violation to mounting skill S without gold access."""
    v0 = set(rep_s0.violated_checks)
    v1 = set(rep_s1.violated_checks)
    added = tuple(sorted(v1 - v0))
    resolved = tuple(sorted(v0 - v1))

    if added and rep_s0.status != "unknown":
        attr = "skill_introduced_violation"
        ev = f"do(S=0) status={rep_s0.status}; do(S=1) introduced violation {added}"
    elif resolved and rep_s1.status == "consistent":
        attr = "skill_resolved_violation"
        ev = f"do(S=0) violated {resolved}; do(S=1) resolved violation cleanly"
    elif v0 & v1:
        attr = "shared_violation_unattributed"
        ev = f"both do(S=0) and do(S=1) violated {sorted(v0 & v1)}"
    else:
        attr = "uninformative"
        ev = f"do(S=0)={rep_s0.status}, do(S=1)={rep_s1.status}; no skill-specific violation delta"

    return AttributionOutcome(
        skill_id=skill_id,
        task_id=task_id,
        status_do_s0=rep_s0.status,
        status_do_s1=rep_s1.status,
        attribution=attr,
        violated_relations_added=added,
        evidence_summary=ev,
    )


@dataclass
class SkillScopeState:
    """Evidence-guided scope boundary for one Skill updated purely from no-gold counterexamples."""

    skill_id: str
    excluded_db_feature_pairs: list[tuple[str, str]] = field(default_factory=list)
    excluded_features: list[str] = field(default_factory=list)
    support_events: int = 0
    violation_events: int = 0
    counterexamples: list[dict[str, Any]] = field(default_factory=list)

    def allows(self, task: PublicTask, schema_meta: dict[str, Any]) -> tuple[bool, str]:
        """Pre-prompt decision evaluated strictly BEFORE loading `skill.instruction` into prompt."""
        feats = extract_pre_prompt_features(task, schema_meta)
        for db_id, feat in self.excluded_db_feature_pairs:
            if task.db_id == db_id and feats.get(feat, False):
                return False, f"excluded_db_feature:{db_id}+{feat}"
        for feat in self.excluded_features:
            if feats.get(feat, False):
                return False, f"excluded_feature:{feat}"
        return True, "allowed"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class NoGoldScopeBank:
    """Manages per-skill evidence-guided scope evolution (zero gold labels)."""

    def __init__(self, skills: list[Skill]) -> None:
        self.skills: dict[str, Skill] = {s.skill_id: s for s in skills}
        self.scopes: dict[str, SkillScopeState] = {s.skill_id: SkillScopeState(skill_id=s.skill_id) for s in skills}

    def select_for_task(self, candidates: list[Skill], task: PublicTask, schema_meta: dict[str, Any]) -> tuple[list[Skill], dict[str, str]]:
        """Filter retrieved candidate skills using current pre-prompt evidence-guided scopes."""
        kept: list[Skill] = []
        decisions: dict[str, str] = {}
        for sk in candidates:
            st = self.scopes.setdefault(sk.skill_id, SkillScopeState(skill_id=sk.skill_id))
            ok, reason = st.allows(task, schema_meta)
            decisions[sk.skill_id] = reason
            if ok:
                kept.append(sk)
        return kept, decisions

    def update_from_attribution(
        self,
        *,
        task: PublicTask,
        schema_meta: dict[str, Any],
        outcome: AttributionOutcome,
    ) -> list[str]:
        """Refine skill scope when counterfactual relation checks attribute a violation to the skill."""
        st = self.scopes.setdefault(outcome.skill_id, SkillScopeState(skill_id=outcome.skill_id))
        if outcome.attribution == "skill_resolved_violation":
            st.support_events += 1
            return []
        if outcome.attribution != "skill_introduced_violation":
            return []

        st.violation_events += 1
        st.counterexamples.append(outcome.to_dict())
        feats = extract_pre_prompt_features(task, schema_meta)
        added_rules: list[str] = []

        # Map violated relation type -> discriminating pre-prompt task feature so useful contexts survive
        rel_str = " ".join(outcome.violated_relations_added)
        if "R1_" in rel_str:
            feat = "asks_count" if feats.get("asks_count") else ("multi_table_db" if feats.get("multi_table_db") else "")
        else:
            feat = "has_negation_or_excl" if feats.get("has_negation_or_excl") else ("has_nullable_cols" if feats.get("has_nullable_cols") else "")

        if feat:
            pair = (task.db_id, feat)
            if pair not in st.excluded_db_feature_pairs:
                st.excluded_db_feature_pairs.append(pair)
                added_rules.append(f"exclude({task.db_id}+{feat})")
        return added_rules

    def snapshot(self) -> dict[str, Any]:
        return {sid: st.to_dict() for sid, st in sorted(self.scopes.items())}


def run_stage_c0_smoke(
    *,
    client: LLMClient,
    tasks: list[PublicTask],
    gold_by_id: dict[str, GoldRecord],
    skills: list[Skill],
    out_dir: Path,
) -> dict[str, Any]:
    """Run 10-task Stage C0 pipeline smoke strictly to verify wiring, tri-state checks, and scope update."""
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "stage_c0_smoke.jsonl"
    scope_bank = NoGoldScopeBank(skills)
    schema_cache = RichSchemaDBCache()
    db_meta_cache: dict[str, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []

    try:
        for idx, task in enumerate(tasks):
            if task.db_id not in db_meta_cache:
                db_meta_cache[task.db_id] = inspect_db_meta(Path(task.db_path))
            meta = db_meta_cache[task.db_id]
            skill = skills[idx % len(skills)] if skills else None
            allowed, gate_decisions = (
                scope_bank.select_for_task([skill], task, meta) if skill is not None else ([], {})
            )

            p0 = build_solver_prompt(task, skills=None)
            r0 = client.complete(
                p0,
                max_tokens=4096,
                temperature=0.0,
                stage="stage_c0_smoke",
                arm="do_s0",
                engine="relation_scope",
                task_id=task.task_id,
                role="solver",
            )
            sql0 = extract_sql(r0.text)
            ex0 = execute_sql_readonly(Path(task.db_path), sql0)
            rep0 = run_relation_checks(Path(task.db_path), task=task, sql=sql0, orig_res=ex0, schema_cache=schema_cache)

            # Evaluate skill condition only if pre-prompt scope permits (always paired for smoke audit)
            mount_skills = [skill] if (skill is not None and allowed) else None
            p1 = build_solver_prompt(task, skills=mount_skills)
            r1 = client.complete(
                p1,
                max_tokens=4096,
                temperature=0.0,
                stage="stage_c0_smoke",
                arm="do_s1",
                engine="relation_scope",
                task_id=task.task_id,
                role="solver",
            )
            sql1 = extract_sql(r1.text)
            ex1 = execute_sql_readonly(Path(task.db_path), sql1)
            rep1 = run_relation_checks(Path(task.db_path), task=task, sql=sql1, orig_res=ex1, schema_cache=schema_cache)

            added_rules: list[str] = []
            attr_dict: dict[str, Any] = {}
            if skill is not None and mount_skills is not None:
                outcome = attribute_skill_violation(
                    skill_id=skill.skill_id,
                    task_id=task.task_id,
                    rep_s0=rep0,
                    rep_s1=rep1,
                )
                attr_dict = outcome.to_dict()
                added_rules = scope_bank.update_from_attribution(
                    task=task, schema_meta=meta, outcome=outcome
                )

            gold_res = execute_sql_readonly(Path(task.db_path), gold_by_id[task.task_id].gold_sql)
            rec = {
                "task_id": task.task_id,
                "db_id": task.db_id,
                "skill_id": skill.skill_id if skill else "",
                "scope_allowed": bool(allowed),
                "gate_decisions": gate_decisions,
                "s0_status": rep0.status,
                "s1_status": rep1.status,
                "s0_y": 1 if evaluate_execution_match(ex0, gold_res) else 0,
                "s1_y": 1 if evaluate_execution_match(ex1, gold_res) else 0,
                "attribution": attr_dict,
                "added_scope_rules": added_rules,
                "s0_relation_report": rep0.to_dict(),
                "s1_relation_report": rep1.to_dict(),
            }
            records.append(rec)

        trace_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
        (out_dir / "stage_c0_smoke_scopes.json").write_text(
            json.dumps(scope_bank.snapshot(), indent=2), encoding="utf-8"
        )
        return {
            "n_tasks": len(records),
            "trace_path": str(trace_path),
            "s0_statuses": {k: sum(1 for r in records if r["s0_status"] == k) for k in ("violated", "consistent", "unknown")},
            "s1_statuses": {k: sum(1 for r in records if r["s1_status"] == k) for k in ("violated", "consistent", "unknown")},
            "attributions": {
                r["attribution"]["attribution"]: sum(
                    1 for x in records if x.get("attribution", {}).get("attribution") == r["attribution"]["attribution"]
                )
                for r in records
                if r.get("attribution")
            },
            "scope_rules_added": sum(len(r["added_scope_rules"]) for r in records),
        }
    finally:
        schema_cache.close()
