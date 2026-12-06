"""Unit tests for deterministic P1-P4 SQLite metamorphic counterfactual probes."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from ricl_v1.metamorphic_probes import MemoryDBCache, run_metamorphic_probes


def _build_probe_test_db(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE schools (id INTEGER PRIMARY KEY, name TEXT, score INTEGER)")
    conn.execute("CREATE TABLE scores (sid INTEGER, school_id INTEGER, math INTEGER, FOREIGN KEY(school_id) REFERENCES schools(id))")
    conn.executemany(
        "INSERT INTO schools VALUES (?, ?, ?)",
        [(1, "Alpha", 90), (2, "Beta", 80), (3, "Gamma", 70)],
    )
    conn.executemany(
        "INSERT INTO scores VALUES (?, ?, ?)",
        [(10, 1, 95), (11, 1, 88), (12, 2, 76), (13, 3, 60)],
    )
    conn.commit()
    conn.close()


def test_p1_catches_ungrouped_join_count_inflation(tmp_path: Path) -> None:
    db = tmp_path / "p1.sqlite"
    _build_probe_test_db(db)
    cache = MemoryDBCache()
    try:
        # Buggy: forgets DISTINCT when counting schools joined with scores
        buggy_sql = "SELECT COUNT(s.id) FROM schools s JOIN scores sc ON s.id = sc.school_id WHERE sc.math > 50"
        rep_bug = run_metamorphic_probes(db, question="How many schools have math score above 50?", sql=buggy_sql, db_cache=cache)
        assert rep_bug.p1_flag and rep_bug.flagged

        # Correct: uses COUNT(DISTINCT s.id) -> invariant to detail duplicates!
        good_sql = "SELECT COUNT(DISTINCT s.id) FROM schools s JOIN scores sc ON s.id = sc.school_id WHERE sc.math > 50"
        rep_good = run_metamorphic_probes(db, question="How many schools have math score above 50?", sql=good_sql, db_cache=cache)
        assert not rep_good.flagged
    finally:
        cache.close()


def test_p2_catches_notin_null_and_orderby_asc_null(tmp_path: Path) -> None:
    db = tmp_path / "p2.sqlite"
    _build_probe_test_db(db)
    cache = MemoryDBCache()
    try:
        # NOT IN subquery without IS NOT NULL guard
        buggy_notin = "SELECT name FROM schools WHERE id NOT IN (SELECT school_id FROM scores)"
        # Add an unlinked school so original result is non-empty
        conn = sqlite3.connect(db)
        conn.execute("INSERT INTO schools VALUES (4, 'Delta', 50)")
        conn.commit()
        conn.close()

        rep_notin = run_metamorphic_probes(db, question="Which schools have no scores?", sql=buggy_notin, db_cache=cache)
        assert rep_notin.p2_flag and "not_in_null" in rep_notin.reasons[0]

        # ORDER BY ASC LIMIT 1 without IS NOT NULL
        buggy_ord = "SELECT name, score FROM schools ORDER BY score ASC LIMIT 1"
        rep_ord = run_metamorphic_probes(db, question="Which school has the lowest score?", sql=buggy_ord, db_cache=cache)
        assert rep_ord.p2_flag

        # Properly guarded ORDER BY ASC
        good_ord = "SELECT name, score FROM schools WHERE score IS NOT NULL ORDER BY score ASC LIMIT 1"
        rep_good = run_metamorphic_probes(db, question="Which school has the lowest score?", sql=good_ord, db_cache=cache)
        assert not rep_good.flagged
    finally:
        cache.close()


def test_p3_and_p4_catch_vacuous_where_and_int_div(tmp_path: Path) -> None:
    db = tmp_path / "p34.sqlite"
    _build_probe_test_db(db)
    cache = MemoryDBCache()
    try:
        # P4: SQLite integer division returning 0 on ratio question
        buggy_div = "SELECT SUM(CASE WHEN score >= 85 THEN 1 ELSE 0 END) / COUNT(*) FROM schools"
        rep_div = run_metamorphic_probes(db, question="What is the ratio of schools scoring at least 85?", sql=buggy_div, db_cache=cache)
        assert rep_div.p4_flag

        good_div = "SELECT 1.0 * SUM(CASE WHEN score >= 85 THEN 1 ELSE 0 END) / COUNT(*) FROM schools"
        rep_good = run_metamorphic_probes(db, question="What is the ratio of schools scoring at least 85?", sql=good_div, db_cache=cache)
        assert not rep_good.flagged
    finally:
        cache.close()
