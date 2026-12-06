"""Unit tests for BIRD split isolation, zero gold leakage, and schema rendering."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from ricl_v1.benchmarks import load_gold_records, load_public_stream, prepare_bird_dev_stream


def _make_fake_bird(root: Path) -> None:
    dbs = ("db_a", "db_b", "db_c")
    rows = []
    qid = 1
    db_root = root / "minidev" / "MINIDEV" / "dev_databases"
    for db_id in dbs:
        d = db_root / db_id
        d.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(d / f"{db_id}.sqlite")
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, label TEXT, val INTEGER)")
        conn.executemany("INSERT INTO items VALUES (?, ?, ?)", [(1, "x", 10), (2, "y", 20)])
        conn.commit()
        conn.close()
        for i in range(10):
            diff = "simple" if i < 3 else ("moderate" if i < 7 else "challenging")
            rows.append(
                {
                    "question_id": qid,
                    "db_id": db_id,
                    "question": f"Count items in {db_id} #{i}?",
                    "evidence": "",
                    "SQL": f"SELECT COUNT(*) FROM items WHERE val >= {i}",
                    "difficulty": diff,
                }
            )
            qid += 1
    (root / "mini_dev_sqlite.json").write_text(json.dumps(rows), encoding="utf-8")


def test_prepare_bird_dev_stream_isolation(tmp_path: Path, monkeypatch) -> None:
    # Build 500 fake rows across 3 DBs so prepare_bird_dev_stream's 500-row invariant holds cleanly
    bird_root = tmp_path / "bird"
    bird_root.mkdir()
    db_root = bird_root / "minidev" / "MINIDEV" / "dev_databases"
    dbs = ("db_a", "db_b", "db_c", "db_d")
    rows = []
    qid = 1
    for db_id in dbs:
        d = db_root / db_id
        d.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(d / f"{db_id}.sqlite")
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, label TEXT, val INTEGER)")
        conn.executemany("INSERT INTO items VALUES (?, ?, ?)", [(1, "x", 10), (2, "y", 20)])
        conn.commit()
        conn.close()
        for i in range(125):
            rows.append(
                {
                    "question_id": qid,
                    "db_id": db_id,
                    "question": f"Count items in {db_id} #{i}?",
                    "evidence": "hint",
                    "SQL": f"SELECT COUNT(*) FROM items WHERE val >= {i % 10}",
                    "difficulty": "moderate" if i % 2 == 0 else "challenging",
                }
            )
            qid += 1
    (bird_root / "mini_dev_sqlite.json").write_text(json.dumps(rows), encoding="utf-8")

    split_dir = tmp_path / "split"
    manifest = prepare_bird_dev_stream(
        bird_root=bird_root,
        out_dir=split_dir,
        selected_dbs=("db_a", "db_b", "db_c"),
        per_db_count=4,
    )
    assert manifest["dev_count"] == 12
    assert manifest["heldout_count"] == 488
    assert not (set(manifest["dev_question_ids"]) & set(manifest["heldout_question_ids"]))

    pub = load_public_stream(split_dir)
    alt = load_public_stream(split_dir, alt_order=True)
    assert len(pub) == 12
    assert {t.task_id for t in pub} == {t.task_id for t in alt}
    assert [t.task_id for t in pub] != [t.task_id for t in alt]
    # PublicTask must not expose gold SQL anywhere
    for t in pub:
        assert not hasattr(t, "gold_sql")
        assert "SELECT COUNT(*)" not in t.schema_prompt
        assert "Table `items`" in t.schema_prompt

    gold = load_gold_records(split_dir)
    assert len(gold) == 12
    assert all(g.gold_sql.startswith("SELECT COUNT(*)") for g in gold.values())
