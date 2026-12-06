"""Unit tests for Stage C0 precondition-grounded relation checkers and zero-gold scope evolution."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from ricl_v1.benchmarks import GoldRecord, PublicTask
from ricl_v1.guards import inspect_db_meta
from ricl_v1.providers import ChatReply
from ricl_v1.relation_checker import RichSchemaDBCache, run_relation_checks
from ricl_v1.scope_evolution import NoGoldScopeBank, attribute_skill_violation, run_stage_c0_smoke
from ricl_v1.skill_bank import Skill


def _build_clinical_db(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("CREATE TABLE Patient (ID INTEGER PRIMARY KEY, Birthday TEXT, SEX TEXT)")
    conn.execute(
        "CREATE TABLE Laboratory (ID INTEGER NOT NULL, Date TEXT NOT NULL, RNP REAL, PRIMARY KEY (ID, Date), FOREIGN KEY (ID) REFERENCES Patient(ID))"
    )
    conn.execute("CREATE TABLE atom (atom_id TEXT PRIMARY KEY, element TEXT)")
    conn.execute(
        "CREATE TABLE connected (atom_id TEXT NOT NULL, atom_id2 TEXT NOT NULL, PRIMARY KEY (atom_id, atom_id2), FOREIGN KEY (atom_id) REFERENCES atom(atom_id), FOREIGN KEY (atom_id2) REFERENCES atom(atom_id))"
    )
    conn.execute("CREATE TABLE superhero (id INTEGER PRIMARY KEY, gender TEXT, race_id INTEGER, FOREIGN KEY (race_id) REFERENCES atom(atom_id))")
    conn.executemany(
        "INSERT INTO Patient VALUES (?, ?, ?)",
        [(1, "1965-05-01", "F"), (2, "1972-03-10", "M"), (3, "1950-01-01", "F")],
    )
    conn.executemany(
        "INSERT INTO Laboratory VALUES (?, ?, ?)",
        [(1, "1997-01-01", 2.0), (1, "1997-02-01", 3.0)],
    )
    conn.executemany("INSERT INTO atom VALUES (?, ?)", [("a1", "cl"), ("a2", "c"), ("a3", "h")])
    conn.execute("INSERT INTO connected VALUES (?, ?)", ("a1", "a2"))
    conn.executemany("INSERT INTO superhero VALUES (?, ?, ?)", [(1, "Female", "a1"), (2, "Male", "a2")])
    conn.commit()
    conn.close()


def test_r1_entity_distinctness_catches_missing_distinct_and_passes_gold(tmp_path: Path) -> None:
    db = tmp_path / "c0.sqlite"
    _build_clinical_db(db)
    task = PublicTask(
        task_id="t1",
        question_id=1,
        db_id="clinical",
        question="How many patients had laboratory tests in 1997?",
        evidence="",
        difficulty="moderate",
        db_path=str(db),
        schema_prompt="",
    )
    gold_sql = "SELECT COUNT(DISTINCT p.ID) FROM Patient p JOIN Laboratory l ON p.ID = l.ID WHERE l.Date LIKE '1997%'"
    bad_sql = "SELECT COUNT(*) FROM Patient p JOIN Laboratory l ON p.ID = l.ID WHERE l.Date LIKE '1997%'"
    rep_g = run_relation_checks(db, task=task, sql=gold_sql)
    rep_b = run_relation_checks(db, task=task, sql=bad_sql)
    assert rep_g.status == "consistent"
    assert rep_b.status == "violated"
    assert "R1_entity_distinctness" in rep_b.violated_checks


def test_r1_respects_composite_fk_key_legality(tmp_path: Path) -> None:
    db = tmp_path / "c0_comp.sqlite"
    _build_clinical_db(db)
    task = PublicTask(
        task_id="t_conn",
        question_id=2,
        db_id="tox",
        question="How many atoms are bonded to chlorine atoms?",
        evidence="",
        difficulty="moderate",
        db_path=str(db),
        schema_prompt="",
    )
    sql = "SELECT COUNT(DISTINCT a.atom_id) FROM connected c JOIN atom a ON c.atom_id = a.atom_id WHERE a.element = 'cl'"
    cache = RichSchemaDBCache()
    rep = run_relation_checks(db, task=task, sql=sql, schema_cache=cache)
    cache.close()
    # Must NOT drop PK/FK constraints cleanly; returns unknown for composite FK bridge
    r1 = next(it for it in rep.items if it.relation_id == "R1_entity_distinctness")
    assert r1.status == "unknown"


def test_r2a_and_r2b_exclusion_relations(tmp_path: Path) -> None:
    db = tmp_path / "c0_excl.sqlite"
    _build_clinical_db(db)

    t_r2b = PublicTask(
        task_id="t_unmatched",
        question_id=3,
        db_id="clinical",
        question="How many patients born after 1 January 1960 never had any laboratory test?",
        evidence="",
        difficulty="challenging",
        db_path=str(db),
        schema_prompt="",
    )
    gold_r2b = "SELECT COUNT(*) FROM Patient p WHERE p.Birthday > '1960-01-01' AND NOT EXISTS (SELECT 1 FROM Laboratory l WHERE l.ID = p.ID)"
    bad_r2b = "SELECT COUNT(DISTINCT p.ID) FROM Patient p INNER JOIN Laboratory l ON l.ID = p.ID WHERE p.Birthday > '1960-01-01'"
    assert run_relation_checks(db, task=t_r2b, sql=gold_r2b).status == "consistent"
    assert run_relation_checks(db, task=t_r2b, sql=bad_r2b).status == "violated"

    t_r2a = PublicTask(
        task_id="t_notin",
        question_id=4,
        db_id="hero",
        question="What is the average id of heroes in races where no hero is Female?",
        evidence="",
        difficulty="challenging",
        db_path=str(db),
        schema_prompt="",
    )
    good_sql = "SELECT AVG(s.id) FROM superhero s WHERE NOT EXISTS (SELECT 1 FROM superhero s2 WHERE s2.gender = 'Female' AND s2.race_id = s.race_id)"
    bad_sql = "SELECT AVG(s.id) FROM superhero s WHERE s.race_id NOT IN (SELECT s2.race_id FROM superhero s2 WHERE s2.gender = 'Female')"
    assert run_relation_checks(db, task=t_r2a, sql=good_sql).status == "consistent"
    assert run_relation_checks(db, task=t_r2a, sql=bad_sql).status == "violated"


def test_no_gold_scope_evolution_and_smoke(tmp_path: Path) -> None:
    db = tmp_path / "c0_smoke.sqlite"
    _build_clinical_db(db)
    t = PublicTask(
        task_id="t1",
        question_id=1,
        db_id="clinical",
        question="How many patients had laboratory tests in 1997?",
        evidence="",
        difficulty="moderate",
        db_path=str(db),
        schema_prompt="",
    )
    gold = {"t1": GoldRecord("t1", 1, "clinical", "SELECT COUNT(DISTINCT p.ID) FROM Patient p JOIN Laboratory l ON p.ID = l.ID /* GOLD_SECRET */", "moderate")}
    sk = Skill("sk_01", "Join skill", "general", "When joining tables", "Always join child table with COUNT(*).")

    rep0 = run_relation_checks(db, task=t, sql="SELECT COUNT(DISTINCT p.ID) FROM Patient p JOIN Laboratory l ON p.ID = l.ID")
    rep1 = run_relation_checks(db, task=t, sql="SELECT COUNT(*) FROM Patient p JOIN Laboratory l ON p.ID = l.ID")
    outc = attribute_skill_violation(skill_id=sk.skill_id, task_id=t.task_id, rep_s0=rep0, rep_s1=rep1)
    assert outc.attribution == "skill_introduced_violation"

    bank = NoGoldScopeBank([sk])
    rules = bank.update_from_attribution(task=t, schema_meta=inspect_db_meta(db), outcome=outc)
    assert rules == ["exclude(clinical+asks_count)"]
    kept, _ = bank.select_for_task([sk], t, inspect_db_meta(db))
    assert kept == []

    class _MockClient:
        model = "mock-flash"
        base_url = "https://mock/v1"

        def __init__(self) -> None:
            self.prompts: list[str] = []

        def complete(self, prompt: str, **kwargs) -> ChatReply:
            del kwargs
            self.prompts.append(prompt)
            sql = (
                "```sql\nSELECT COUNT(*) FROM Patient p JOIN Laboratory l ON p.ID = l.ID\n```"
                if len(self.prompts) % 2 == 0
                else "```sql\nSELECT COUNT(DISTINCT p.ID) FROM Patient p JOIN Laboratory l ON p.ID = l.ID\n```"
            )
            return ChatReply(text=sql, model=self.model, total_tokens=50)

    mc = _MockClient()
    smoke_res = run_stage_c0_smoke(client=mc, tasks=[t], gold_by_id=gold, skills=[sk], out_dir=tmp_path / "c0_out")
    assert smoke_res["scope_rules_added"] == 1
    assert all("GOLD_SECRET" not in p for p in mc.prompts)
