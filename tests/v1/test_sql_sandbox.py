"""Unit tests for read-only SQLite sandbox, SQL extraction, and unordered evaluation."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from ricl_v1.sql_sandbox import (
    evaluate_execution_match,
    execute_sql_readonly,
    extract_sql,
    validate_read_only_sql,
)


def _create_sample_db(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, score INTEGER)")
    conn.executemany(
        "INSERT INTO users VALUES (?, ?, ?)",
        [(1, "Alice", 10), (2, "Bob", 20), (3, "Carol", 20)],
    )
    conn.commit()
    conn.close()


def test_extract_sql_variants() -> None:
    assert extract_sql("Here is the query:\n```sql\nSELECT 1;\n```\nDone.") == "SELECT 1"
    assert extract_sql("<sql>WITH x AS (SELECT 2) SELECT * FROM x;</sql>") == "WITH x AS (SELECT 2) SELECT * FROM x"
    assert extract_sql("Analysis:\nSELECT name FROM users") == "SELECT name FROM users"


def test_read_only_validation_blocks_writes() -> None:
    assert validate_read_only_sql("SELECT * FROM users")[0]
    assert validate_read_only_sql("SELECT REPLACE(name, 'a', 'b') FROM users")[0]
    assert validate_read_only_sql("WITH t AS (SELECT 1) SELECT * FROM t")[0]
    assert not validate_read_only_sql("DELETE FROM users")[0]
    assert not validate_read_only_sql("REPLACE INTO users VALUES (1, 'x', 0)")[0]
    assert not validate_read_only_sql("SELECT 1; DROP TABLE users")[0]
    # String literal containing keyword should not trigger false reject
    assert validate_read_only_sql("SELECT 'DELETE' AS action FROM users")[0]


def test_execute_and_unordered_match(tmp_path: Path) -> None:
    db = tmp_path / "test.sqlite"
    _create_sample_db(db)

    r_gold = execute_sql_readonly(db, "SELECT name, score FROM users ORDER BY id ASC")
    r_perm = execute_sql_readonly(db, "SELECT name, 1.0 * score FROM users ORDER BY id DESC")
    assert r_gold.ok and r_gold.v_exec == 1
    assert evaluate_execution_match(r_perm, r_gold)

    # Empty result -> ok=True, non_empty=False, v_exec=0 (decoupled from crash)
    r_empty = execute_sql_readonly(db, "SELECT name FROM users WHERE score > 999")
    r_empty_gold = execute_sql_readonly(db, "SELECT name FROM users WHERE id = -1")
    assert r_empty.ok and not r_empty.non_empty and r_empty.v_exec == 0
    assert not evaluate_execution_match(r_empty, r_gold)
    assert evaluate_execution_match(r_empty, r_empty_gold)

    # Duplicate row inflation caught by multiset match
    r_dup = execute_sql_readonly(db, "SELECT u1.name, u1.score FROM users u1 JOIN users u2")
    assert not evaluate_execution_match(r_dup, r_gold, multiset=True)
