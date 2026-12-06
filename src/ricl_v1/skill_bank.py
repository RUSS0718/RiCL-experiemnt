"""Modular Skill Bank (Q-Utility MemRL/Skill-V style) and Curated Playbook (ACE/DC style)."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .benchmarks import PublicTask

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS = frozenset(
    {
        "the", "a", "an", "of", "in", "on", "at", "for", "to", "from", "with", "and", "or", "is",
        "are", "was", "were", "what", "which", "who", "whom", "how", "many", "much", "list",
        "find", "give", "show", "tell", "number", "count", "sql", "sqlite", "query", "table",
        "column", "when", "where", "than", "that", "this", "there", "have", "has", "by", "as",
    }
)


def _tokenize(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in _STOPWORDS}


@dataclass
class Skill:
    """One modular natural-language skill card with Q-utility tracking."""

    skill_id: str
    title: str
    domain_scope: str
    trigger_condition: str
    instruction: str
    anti_pattern: str = ""
    keywords: list[str] = field(default_factory=list)
    q_value: float = 0.55
    uses: int = 0
    proxy_successes: int = 0
    proxy_failures: int = 0
    status: str = "active"  # "active" | "pruned"
    created_at_step: int = 0
    source_task_id: str = ""
    source_arm: str = ""
    origin_type: str = "failure_repair"  # "failure_repair" | "success_distill"
    last_updated_step: int = 0

    def signature_tokens(self) -> set[str]:
        parts = [
            self.title,
            self.trigger_condition,
            self.instruction,
            self.anti_pattern,
            " ".join(self.keywords),
        ]
        return _tokenize(" ".join(parts))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Skill:
        return cls(**data)


class SkillBank:
    """Q-Utility skill library supporting retrieval, Q-updates, pruning, and deduplication."""

    def __init__(
        self,
        *,
        max_active: int = 40,
        alpha: float = 0.35,
        prune_min_uses: int = 3,
        prune_q_threshold: float = 0.40,
        use_q_threshold: float = 0.30,
        dedup_jaccard: float = 0.68,
    ) -> None:
        self.max_active = max_active
        self.alpha = alpha
        self.prune_min_uses = prune_min_uses
        self.prune_q_threshold = prune_q_threshold
        self.use_q_threshold = use_q_threshold
        self.dedup_jaccard = dedup_jaccard
        self.skills: dict[str, Skill] = {}
        self._next_id = 1
        self.total_admitted = 0
        self.total_pruned = 0

    def next_skill_id(self) -> str:
        sid = f"sk_{self._next_id:03d}"
        self._next_id += 1
        return sid

    def active_skills(self) -> list[Skill]:
        return [s for s in self.skills.values() if s.status == "active"]

    def pruned_skills(self) -> list[Skill]:
        return [s for s in self.skills.values() if s.status == "pruned"]

    def _task_tokens(self, task: PublicTask) -> set[str]:
        return _tokenize(f"{task.db_id} {task.question} {task.evidence}")

    def similarity(self, task: PublicTask, skill: Skill) -> float:
        q_toks = self._task_tokens(task)
        s_toks = skill.signature_tokens()
        if not q_toks or not s_toks:
            return 0.0
        overlap = len(q_toks & s_toks)
        cos = overlap / math.sqrt(len(q_toks) * len(s_toks))
        domain_bonus = 0.20 if skill.domain_scope == task.db_id else (0.08 if skill.domain_scope == "general" else -0.15)
        return max(0.0, cos + domain_bonus)

    def max_similarity(self, task: PublicTask) -> float:
        actives = [s for s in self.active_skills() if s.domain_scope in {"general", task.db_id}]
        if not actives:
            return 0.0
        return max(self.similarity(task, s) for s in actives)

    def retrieve(self, task: PublicTask, *, top_k: int = 3, min_score: float = 0.08) -> list[Skill]:
        """Retrieve top-k active skills matching task domain/context and Q >= use_q_threshold."""
        scored: list[tuple[float, Skill]] = []
        for sk in self.active_skills():
            if sk.q_value < self.use_q_threshold:
                continue
            if sk.domain_scope not in {"general", task.db_id}:
                continue
            sim = self.similarity(task, sk)
            if sim < min_score:
                continue
            # Combined retrieval score: relevance + Q-utility weighting
            score = 0.65 * sim + 0.35 * sk.q_value
            scored.append((score, sk))
        scored.sort(key=lambda item: (-item[0], -item[1].q_value, item[1].skill_id))
        return [sk for _, sk in scored[:top_k]]

    def update_from_outcome(self, skill_ids: list[str], reward: int, *, step: int) -> list[str]:
        """Update Q-values and prune underperforming skills; return newly pruned IDs."""
        newly_pruned: list[str] = []
        r = float(1 if reward else 0)
        for sid in skill_ids:
            sk = self.skills.get(sid)
            if sk is None or sk.status != "active":
                continue
            sk.uses += 1
            if reward:
                sk.proxy_successes += 1
            else:
                sk.proxy_failures += 1
            sk.q_value = round((1.0 - self.alpha) * sk.q_value + self.alpha * r, 4)
            sk.last_updated_step = step
            if sk.uses >= self.prune_min_uses and sk.q_value < self.prune_q_threshold:
                sk.status = "pruned"
                self.total_pruned += 1
                newly_pruned.append(sid)
        return newly_pruned

    def admit(self, skill: Skill) -> tuple[bool, str]:
        """Admit a candidate skill if non-duplicate; evict lowest-Q if over max_active."""
        cand_toks = skill.signature_tokens()
        for existing in self.active_skills():
            if existing.domain_scope != skill.domain_scope and "general" not in {
                existing.domain_scope,
                skill.domain_scope,
            }:
                continue
            ex_toks = existing.signature_tokens()
            union = len(cand_toks | ex_toks)
            if union > 0 and len(cand_toks & ex_toks) / union >= self.dedup_jaccard:
                return False, f"duplicate_of:{existing.skill_id}"

        actives = self.active_skills()
        if len(actives) >= self.max_active:
            victim = min(actives, key=lambda s: (s.q_value, -s.uses, s.created_at_step))
            victim.status = "pruned"
            self.total_pruned += 1

        self.skills[skill.skill_id] = skill
        self.total_admitted += 1
        return True, "admitted"

    def snapshot(self) -> dict[str, Any]:
        return {
            "next_id": self._next_id,
            "total_admitted": self.total_admitted,
            "total_pruned": self.total_pruned,
            "skills": [s.to_dict() for s in self.skills.values()],
        }

    @classmethod
    def from_snapshot(cls, snap: dict[str, Any], **kwargs: Any) -> SkillBank:
        bank = cls(**kwargs)
        bank._next_id = int(snap.get("next_id", 1))
        bank.total_admitted = int(snap.get("total_admitted", 0))
        bank.total_pruned = int(snap.get("total_pruned", 0))
        for raw in snap.get("skills", []):
            sk = Skill.from_dict(raw)
            bank.skills[sk.skill_id] = sk
        return bank


@dataclass
class PlaybookBullet:
    """One bullet rule in the ACE/Dynamic-Cheatsheet Playbook."""

    bullet_id: str
    section: str
    domain_scope: str
    text: str
    status: str = "active"
    created_at_step: int = 0
    last_updated_step: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PlaybookBank:
    """Curated Playbook supporting delta ADD/UPDATE/REMOVE edits up to max_bullets."""

    def __init__(self, *, max_bullets: int = 24) -> None:
        self.max_bullets = max_bullets
        self.bullets: dict[str, PlaybookBullet] = {}
        self._next_id = 1
        self.total_added = 0
        self.total_removed = 0

    def active_bullets(self, db_id: str | None = None) -> list[PlaybookBullet]:
        actives = [b for b in self.bullets.values() if b.status == "active"]
        if db_id is None:
            return actives
        return [b for b in actives if b.domain_scope in {"general", db_id}]

    def apply_edits(self, edits: list[dict[str, Any]], *, step: int) -> dict[str, int]:
        counts = Counter()
        for ed in edits[:3]:
            if not isinstance(ed, dict):
                continue
            op = str(ed.get("op") or "").upper().strip()
            bid = str(ed.get("bullet_id") or "").strip()
            section = str(ed.get("section") or "SQLite Functions & Types").strip()
            scope = str(ed.get("domain_scope") or "general").strip()
            text = str(ed.get("text") or "").strip()[:260]
            if op == "REMOVE" and bid in self.bullets and self.bullets[bid].status == "active":
                self.bullets[bid].status = "removed"
                self.bullets[bid].last_updated_step = step
                self.total_removed += 1
                counts["removed"] += 1
            elif op == "UPDATE" and bid in self.bullets and self.bullets[bid].status == "active" and text:
                self.bullets[bid].text = text
                self.bullets[bid].section = section
                self.bullets[bid].domain_scope = scope
                self.bullets[bid].last_updated_step = step
                counts["updated"] += 1
            elif op == "ADD" and text:
                # Simple text duplicate guard
                toks = _tokenize(text)
                dup = False
                for ex in self.active_bullets():
                    ex_toks = _tokenize(ex.text)
                    union = len(toks | ex_toks)
                    if union > 0 and len(toks & ex_toks) / union >= 0.72:
                        dup = True
                        break
                if dup:
                    continue
                actives = self.active_bullets()
                if len(actives) >= self.max_bullets:
                    oldest = min(actives, key=lambda b: b.last_updated_step)
                    oldest.status = "removed"
                    self.total_removed += 1
                    counts["removed"] += 1
                new_id = f"pb_{self._next_id:03d}"
                self._next_id += 1
                self.bullets[new_id] = PlaybookBullet(
                    bullet_id=new_id,
                    section=section,
                    domain_scope=scope,
                    text=text,
                    status="active",
                    created_at_step=step,
                    last_updated_step=step,
                )
                self.total_added += 1
                counts["added"] += 1
        return dict(counts)

    def snapshot(self) -> dict[str, Any]:
        return {
            "next_id": self._next_id,
            "total_added": self.total_added,
            "total_removed": self.total_removed,
            "bullets": [b.to_dict() for b in self.bullets.values()],
        }

    @classmethod
    def from_snapshot(cls, snap: dict[str, Any], *, max_bullets: int = 24) -> PlaybookBank:
        bank = cls(max_bullets=max_bullets)
        bank._next_id = int(snap.get("next_id", 1))
        bank.total_added = int(snap.get("total_added", 0))
        bank.total_removed = int(snap.get("total_removed", 0))
        for raw in snap.get("bullets", []):
            b = PlaybookBullet(**raw)
            bank.bullets[b.bullet_id] = b
        return bank
