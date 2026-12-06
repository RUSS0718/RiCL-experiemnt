"""Offline tests for Q-Utility / Playbook evolution and zero-oracle-leakage guarantees."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from ricl_v1.benchmarks import GoldRecord, PublicTask
from ricl_v1.evolution import run_ms1_arm, run_ms3_baselines
from ricl_v1.providers import ChatReply
from ricl_v1.skill_bank import PlaybookBank, Skill, SkillBank


class _FakeClient:
    """Offline mock client recording every serialized prompt to verify zero gold leakage."""

    def __init__(self, responses: list[str]) -> None:
        self.model = "fake-flash"
        self._responses = list(responses)
        self.prompts: list[tuple[str, str]] = []

    def complete(self, prompt: str, *, role: str = "solver", **kwargs) -> ChatReply:
        del kwargs
        self.prompts.append((role, prompt))
        text = self._responses.pop(0) if self._responses else "```sql\nSELECT 1\n```"
        return ChatReply(text=text, model=self.model, input_tokens=50, output_tokens=20, total_tokens=70)


def test_skill_bank_q_update_and_pruning() -> None:
    bank = SkillBank(prune_min_uses=3, prune_q_threshold=0.40)
    sk = Skill(
        skill_id=bank.next_skill_id(),
        title="Use DISTINCT on joins",
        domain_scope="general",
        trigger_condition="When joining 1-to-N tables",
        instruction="Check join cardinality before counting.",
        keywords=["join", "distinct", "count"],
        q_value=0.55,
    )
    ok, _ = bank.admit(sk)
    assert ok
    # Three consecutive failures should drive Q below 0.40 and prune it
    for step in (1, 2, 3):
        pruned = bank.update_from_outcome([sk.skill_id], reward=0, step=step)
    assert pruned == [sk.skill_id]
    assert bank.skills[sk.skill_id].status == "pruned"
    assert bank.total_pruned == 1


def test_playbook_delta_edits() -> None:
    pb = PlaybookBank(max_bullets=2)
    pb.apply_edits(
        [
            {"op": "ADD", "section": "Nulls & Edge Cases", "domain_scope": "general", "text": "Guard NOT IN subqueries with IS NOT NULL"},
            {"op": "ADD", "section": "Joins & Cardinality", "domain_scope": "db1", "text": "Use COUNT(DISTINCT id) on 1-to-N joins"},
        ],
        step=1,
    )
    assert len(pb.active_bullets()) == 2
    assert len(pb.active_bullets("db2")) == 1
    pb.apply_edits([{"op": "REMOVE", "bullet_id": "pb_001"}], step=2)
    assert len(pb.active_bullets()) == 1


def test_proxy_arms_never_see_gold_sql(tmp_path: Path) -> None:
    db = tmp_path / "mini.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, val INTEGER)")
    conn.executemany("INSERT INTO t VALUES (?, ?)", [(1, 10), (2, 20)])
    conn.commit()
    conn.close()

    tasks = [
        PublicTask(
            task_id="t1",
            question_id=1,
            db_id="mini",
            question="Count rows with val > 5",
            evidence="",
            difficulty="moderate",
            db_path=str(db),
            schema_prompt="Table t (id, val)",
        ),
    ]
    gold_secret = "SELECT COUNT(*) /* SECRET_GOLD_MARKER */ FROM t WHERE val > 5"
    gold = {"t1": GoldRecord(task_id="t1", question_id=1, db_id="mini", gold_sql=gold_secret, difficulty="moderate")}

    # Proxy-Exec: 1st SQL fails -> triggers reflector -> precommit repair passes V=1
    client = _FakeClient(
        [
            "```sql\nSELECT * FROM nonexistent_table\n```",
            json.dumps(
                {
                    "title": "Verify table names",
                    "domain_scope": "mini",
                    "trigger_condition": "Always",
                    "instruction": "Only query tables in schema.",
                    "anti_pattern": "Do not hallucinate table names.",
                    "keywords": ["table", "schema"],
                    "repaired_sql": "SELECT COUNT(*) FROM t",
                }
            ),
        ]
    )
    summary = run_ms1_arm(
        client=client,
        tasks=tasks,
        gold_by_id=gold,
        arm="proxy_exec",
        engine="q_utility",
        out_dir=tmp_path / "ms1",
        resume=False,
    )
    assert summary["total_admitted"] == 1
    # Verify ZERO prompts sent to model ever contained gold_secret!
    for role, prompt in client.prompts:
        assert "SECRET_GOLD_MARKER" not in prompt, f"Oracle leaked into {role} prompt!"


def test_label_only_oracle_never_leaks_gold_sql(tmp_path: Path) -> None:
    db = tmp_path / "mini2.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, val INTEGER)")
    conn.executemany("INSERT INTO t VALUES (?, ?)", [(1, 10), (2, 20)])
    conn.commit()
    conn.close()

    tasks = [
        PublicTask(
            task_id="t1",
            question_id=1,
            db_id="mini2",
            question="Count rows with val > 5",
            evidence="",
            difficulty="moderate",
            db_path=str(db),
            schema_prompt="Table t (id, val)",
        ),
    ]
    gold = {"t1": GoldRecord(task_id="t1", question_id=1, db_id="mini2", gold_sql="SELECT COUNT(*) /* SECRET_GOLD */ FROM t WHERE val > 5", difficulty="moderate")}

    # Model produces wrong but V=1 SQL ("SELECT id FROM t" -> V=1, Y=0)
    client = _FakeClient(["```sql\nSELECT id FROM t\n```", json.dumps({"title": "Check filter", "instruction": "Count all rows matching filter.", "repaired_sql": "SELECT COUNT(*) FROM t WHERE val > 5"})])
    summary = run_ms1_arm(
        client=client,
        tasks=tasks,
        gold_by_id=gold,
        arm="oracle",
        engine="q_utility",
        out_dir=tmp_path / "ms1_label_only",
        resume=False,
        oracle_mode="label_only",
    )
    assert summary["oracle_mode"] == "label_only"
    for role, prompt in client.prompts:
        assert "SECRET_GOLD" not in prompt, f"label_only leaked gold SQL to {role}!"


def test_ms3_baselines_preserves_sc_context_mode(tmp_path: Path) -> None:
    db = tmp_path / "mini3.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, val INTEGER)")
    conn.execute("INSERT INTO t VALUES (1, 10)")
    conn.commit()
    conn.close()

    from ricl_v1.sql_sandbox import execute_sql_readonly

    task = PublicTask("t1", 1, "mini3", "Count rows", "", "simple", str(db), "Table t (id, val)")
    ex = execute_sql_readonly(db, "SELECT COUNT(*) FROM t")
    sk = Skill("sk_1", "Distinct rule", "general", "Count", "CUSTOM_SKILL_MARKER_123")
    client = _FakeClient(["```sql\nSELECT COUNT(*) FROM t\n```", "```sql\nSELECT COUNT(*) FROM t\n```"])
    out_path = run_ms3_baselines(
        client=client,
        items=[
            {
                "item_uid": "u_with_skill",
                "task": task,
                "sql": "SELECT COUNT(*) FROM t",
                "exec_res": ex,
                "y_true": 1,
                "source_arm": "proxy_exec",
                "skill_id": "sk_1",
                "skills": [sk],
                "judge_hat": 1,
                "judge_conf": 5,
            }
        ],
        out_dir=tmp_path / "ms3",
        resume=False,
        max_workers=1,
    )
    row = json.loads(out_path.read_text(encoding="utf-8").strip())
    assert row["sc_context_mode"] == "same_context_with_skills"
    assert row["skill_ids_context"] == ["sk_1"]
    assert any("CUSTOM_SKILL_MARKER_123" in p for role, p in client.prompts if role.startswith("sc_sample"))
