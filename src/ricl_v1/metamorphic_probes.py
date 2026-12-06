"""Deterministic, label-free, millisecond-level SQLite Metamorphic Counterfactual Probes (P1-P4)."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic
from typing import Any

from .sql_sandbox import SqlExecResult, execute_sql_on_connection, execute_sql_readonly

_TABLE_REF_RE = re.compile(
    r"\b(?:FROM|JOIN)\s+(`[^`]+`|\"[^\"]+\"|\[[^\]]+\]|[\w\.]+)(?:\s+(?:AS\s+)?(\w+))?",
    re.IGNORECASE,
)
_SQL_KEYWORDS_FOR_ALIAS = frozenset(
    {"on", "using", "where", "join", "inner", "left", "right", "full", "cross", "outer", "natural", "group", "order", "having", "limit", "union", "intersect", "except", "set"}
)
_WHERE_CLAUSE_RE = re.compile(
    r"\bWHERE\b(.*?)(?:\bGROUP\s+BY\b|\bHAVING\b|\bORDER\s+BY\b|\bLIMIT\b|\bUNION\b|\bINTERSECT\b|\bEXCEPT\b|$)",
    re.IGNORECASE | re.DOTALL,
)
_ORDER_BY_RE = re.compile(r"\bORDER\s+BY\b(.*?)(?:\bLIMIT\b|$)", re.IGNORECASE | re.DOTALL)
_NOT_IN_SUBQUERY_RE = re.compile(r"(\w+|`[^`]+`)\s+NOT\s+IN\s*\(\s*SELECT\b(.*?)\)", re.IGNORECASE | re.DOTALL)
_COALESCE_ZERO_RE = re.compile(r"\b(?:COALESCE|IFNULL)\s*\(\s*([^,()]+?)\s*,\s*0(?:\.0+)?\s*\)", re.IGNORECASE)
_INT_DIV_RE = re.compile(r"([\w`\"\)\.]+)\s*/\s*([\w`\"\(\.]+)")

_RATIO_CUES = ("ratio", "rate", "percentage", "percent", "proportion", "share", "fraction")
_COUNT_ENTITY_CUES = ("how many", "number of", "count of", "distinct", "unique", "percentage", "percent", "ratio", "share")
_FILTER_CUES = ("above", "below", "at least", "more than", "less than", "greater than", "between", "only", "exclude")


@dataclass(frozen=True)
class ProbeReport:
    """Output of deterministic P1-P4 metamorphic counterfactual probing (zero gold access)."""

    p1_flag: bool
    p2_flag: bool
    p3_flag: bool
    p4_flag: bool
    p1_score: float
    p2_score: float
    p3_score: float
    p4_score: float
    risk_score: float
    flagged: bool
    reasons: tuple[str, ...]
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["reasons"] = list(self.reasons)
        return data


@dataclass
class TableSchema:
    name: str
    columns: list[str]
    pk_columns: list[str]
    fk_targets: list[tuple[str, str, str]]  # (from_col, to_table, to_col)
    row_count: int


class MemoryDBCache:
    """Cache master in-memory SQLite clones so each probe executes in milliseconds."""

    def __init__(self) -> None:
        self._masters: dict[str, sqlite3.Connection] = {}
        self._schemas: dict[str, dict[str, TableSchema]] = {}

    def close(self) -> None:
        for conn in self._masters.values():
            conn.close()
        self._masters.clear()
        self._schemas.clear()

    def _ensure_loaded(self, db_path: Path) -> tuple[sqlite3.Connection, dict[str, TableSchema]]:
        key = str(db_path.resolve())
        if key not in self._masters:
            disk_uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
            src = sqlite3.connect(disk_uri, uri=True)
            mem = sqlite3.connect(":memory:")
            src.backup(mem)
            src.close()
            self._masters[key] = mem
            self._schemas[key] = _introspect_schema(mem)
        return self._masters[key], self._schemas[key]

    def clone_writable(self, db_path: Path) -> tuple[sqlite3.Connection, dict[str, TableSchema]]:
        master, schema = self._ensure_loaded(db_path)
        clone = sqlite3.connect(":memory:")
        master.backup(clone)
        return clone, schema


def _introspect_schema(conn: sqlite3.Connection) -> dict[str, TableSchema]:
    tables = [
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    ]
    out: dict[str, TableSchema] = {}
    for t in tables:
        cols_info = conn.execute(f'PRAGMA table_info("{t}")').fetchall()
        cols = [c[1] for c in cols_info]
        pks = [c[1] for c in cols_info if c[5]]
        fks = [(fk[3], fk[2], fk[4]) for fk in conn.execute(f'PRAGMA foreign_key_list("{t}")').fetchall()]
        cnt = conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
        out[t.lower()] = TableSchema(
            name=t, columns=cols, pk_columns=pks, fk_targets=fks, row_count=int(cnt)
        )
    return out


def _strip_ident(raw: str) -> str:
    return raw.strip().strip("`\"[]").strip()


def _extract_referenced_tables(sql: str, schema: dict[str, TableSchema]) -> list[tuple[TableSchema, str]]:
    """Return ordered list of (TableSchema, alias_or_name) referenced in SQL FROM/JOIN."""
    found: list[tuple[TableSchema, str]] = []
    seen_aliases: set[str] = set()
    # Direct FROM/JOIN regex matches
    for m in _TABLE_REF_RE.finditer(sql):
        raw_tbl = _strip_ident(m.group(1)).split(".")[-1].lower()
        alias_raw = _strip_ident(m.group(2) or "")
        alias = "" if alias_raw.lower() in _SQL_KEYWORDS_FOR_ALIAS else alias_raw
        if raw_tbl in schema:
            key = f"{raw_tbl}:{alias.lower()}"
            if key not in seen_aliases:
                seen_aliases.add(key)
                found.append((schema[raw_tbl], alias or schema[raw_tbl].name))
    # Fallback: scan known table names as word boundaries
    if not found:
        lower_sql = sql.lower()
        for tlow, tmeta in schema.items():
            if re.search(rf"(?<!\w){re.escape(tlow)}(?!\w)", lower_sql):
                found.append((tmeta, tmeta.name))
    return found


def _recreate_table_without_unique(conn: sqlite3.Connection, table: TableSchema) -> None:
    """Drop PK/UNIQUE indexes on an in-memory probe table copy so duplicate rows can be inserted."""
    tmp = f"__ricl_tmp_{table.name}"
    cols_quoted = ", ".join(f'"{c}"' for c in table.columns)
    conn.execute(f'CREATE TABLE "{tmp}" AS SELECT {cols_quoted} FROM "{table.name}"')
    conn.execute(f'DROP TABLE "{table.name}"')
    conn.execute(f'ALTER TABLE "{tmp}" RENAME TO "{table.name}"')


def _probe_p1_granularity(
    conn_factory: Any,
    db_path: Path,
    question: str,
    sql: str,
    orig_res: SqlExecResult,
    schema: dict[str, TableSchema],
    ref_tables: list[tuple[TableSchema, str]],
) -> tuple[bool, float, list[str]]:
    """P1: Granularity & Duplicate Fan-out Probe do(dup_rows)."""
    if not orig_res.ok or orig_res.v_exec == 0 or not ref_tables:
        return False, 0.0, []

    q_low = question.lower()
    sql_unquoted = re.sub(r"`[^`]*`|'[^']*'|\"[^\"]*\"", " ", sql)
    sql_low = sql_unquoted.lower()
    reasons: list[str] = []
    score = 0.0

    has_distinct = bool(re.search(r"\bSELECT\s+DISTINCT\b", sql_unquoted, re.IGNORECASE))
    has_group_by = bool(re.search(r"\bGROUP\s+BY\b", sql_unquoted, re.IGNORECASE))
    has_count_nodistinct = bool(re.search(r"\bCOUNT\s*\(\s*(?!DISTINCT\b)", sql_unquoted, re.IGNORECASE))
    has_sum_avg = bool(re.search(r"\b(?:SUM|AVG)\s*\(", sql_unquoted, re.IGNORECASE))

    # Multi-table join fan-out check
    if len(ref_tables) >= 2:
        # Identify an N-side detail table that has a real 1:N foreign key pointing to ANOTHER referenced table
        ref_names = {t.name.lower() for t, _ in ref_tables}
        fk_pairs = [
            (t, fk[0], fk[1].lower())
            for t, _ in ref_tables
            for fk in t.fk_targets
            if fk[1].lower() in ref_names
            and fk[1].lower() != t.name.lower()
            and not (len(t.pk_columns) == 1 and t.pk_columns[0].lower() == fk[0].lower())
        ]
        # Also include self-join or detail table when explicit 1:N FK links exist
        for child_tbl, _fk_col, parent_name in fk_pairs:
            # Find alias of parent_name in ref_tables
            parent_aliases = {al.lower() for t, al in ref_tables if t.name.lower() == parent_name} | {parent_name}
            # Check if COUNT(...) directly targets a column of parent table (e.g., COUNT(s.id))
            cnt_targets_parent = any(
                re.search(rf"\bCOUNT\s*\(\s*{re.escape(pa)}\.", sql_unquoted, re.IGNORECASE)
                for pa in parent_aliases
            )
            # Check if question mentions child table explicitly vs parent/entity
            q_head_match = re.search(
                r"(?:how many|number of|count of|percentage of|share of|proportion of)\s+([^?.!,;]{1,60})",
                q_low,
            )
            q_head = q_head_match.group(1) if q_head_match else ""
            parent_stem = parent_name.rstrip("s")
            child_stem = child_tbl.name.rstrip("s").lower()
            noun_is_parent = (parent_stem in q_head or parent_name in q_head) or (
                parent_stem in q_low and child_stem not in q_low
            )
            noun_is_child = child_stem in q_low or child_tbl.name.lower() in q_low
            # Also check GROUP BY on parent column with COUNT(*) when child is an unmentioned bridge/join table
            group_by_parent = (
                has_group_by
                and "count(*)" in sql_low
                and not noun_is_child
                and any(
                    re.search(rf"\bGROUP\s+BY\b.*?\b{re.escape(pa)}\.", sql_unquoted, re.IGNORECASE | re.DOTALL)
                    for pa in parent_aliases
                )
            )
            ratio_over_join = (
                any(cue in q_low for cue in ("percentage", "percent", "ratio", "share", "proportion"))
                and "sum(" in sql_low
                and "count(" in sql_low
                and not has_group_by
                and not noun_is_child
            )
            should_probe_p1 = cnt_targets_parent or group_by_parent or ratio_over_join or (noun_is_parent and not noun_is_child)
            if child_tbl.row_count > 0 and should_probe_p1 and child_tbl.row_count <= 100_000:
                pconn = conn_factory()
                try:
                    _recreate_table_without_unique(pconn, child_tbl)
                    cols_q = ", ".join(f'"{c}"' for c in child_tbl.columns)
                    # Duplicate every 2nd row across the entire child table so both WHERE-matched
                    # subsets and numerator/denominator ratios feel realistic 1-to-N skew!
                    pconn.execute(
                        f'INSERT INTO "{child_tbl.name}" ({cols_q}) '
                        f'SELECT {cols_q} FROM "{child_tbl.name}" WHERE rowid % 2 = 0'
                    )
                    pconn.commit()
                    pert_res = execute_sql_on_connection(pconn, sql)
                    if (
                        has_count_nodistinct
                        and (not has_group_by or group_by_parent)
                        and (any(cue in q_low for cue in _COUNT_ENTITY_CUES) or group_by_parent)
                        and pert_res.ok
                        and pert_res.rows != orig_res.rows
                    ):
                        score = max(score, 0.45)
                        reasons.append("P1:count_inflated_by_join_detail_duplicates")
                    elif (
                        ratio_over_join
                        and pert_res.ok
                        and pert_res.rows != orig_res.rows
                    ):
                        score = max(score, 0.45)
                        reasons.append("P1:ratio_skewed_by_join_fanout")
                    if (
                        has_sum_avg
                        and not has_group_by
                        and pert_res.ok
                        and pert_res.rows != orig_res.rows
                        and ("distinct" in q_low or "each" in q_low or "per " in q_low)
                    ):
                        score = max(score, 0.35)
                        reasons.append("P1:agg_sensitive_to_child_join_fanout")
                except sqlite3.Error:
                    pass
                finally:
                    pconn.close()
                if score >= 0.35:
                    break

        # Check SELECT DISTINCT masking massive join blowup (only on numeric/non-listing queries)
        if (
            has_distinct
            and not has_group_by
            and "count(" not in sql_low
            and not any(w in q_low for w in ("list ", "which ", "what are", "names of", "distinct", "unique"))
        ):
            pconn = conn_factory()
            try:
                no_dist_sql = re.sub(r"\bSELECT\s+DISTINCT\b", "SELECT", sql, count=1, flags=re.IGNORECASE)
                nd_res = execute_sql_on_connection(pconn, no_dist_sql)
                if nd_res.ok and orig_res.row_count > 0:
                    ratio = nd_res.row_count / max(1, orig_res.row_count)
                    if ratio >= 6.0 and orig_res.row_count <= 2 and len(orig_res.columns) == 1:
                        score = max(score, 0.35)
                        reasons.append(f"P1:distinct_masks_{ratio:.1f}x_join_collapse")
            except sqlite3.Error:
                pass
            finally:
                pconn.close()

    return score >= 0.35, round(score, 4), reasons


def _probe_p2_null_boundary(
    conn_factory: Any,
    sql: str,
    orig_res: SqlExecResult,
    schema: dict[str, TableSchema],
    ref_tables: list[tuple[TableSchema, str]],
) -> tuple[bool, float, list[str]]:
    """P2: Null & Missing-Value Boundary Probe do(inject_null)."""
    if not orig_res.ok or orig_res.v_exec == 0 or not ref_tables:
        return False, 0.0, []

    reasons: list[str] = []
    score = 0.0

    # P2a: NOT IN (SELECT ...) without IS NOT NULL guard
    m_notin = _NOT_IN_SUBQUERY_RE.search(sql)
    if m_notin and "is not null" not in m_notin.group(2).lower():
        # Find table in subquery and inject a NULL in its projected column
        sub_sql = "SELECT " + m_notin.group(2)
        sub_refs = _extract_referenced_tables(sub_sql, schema)
        if sub_refs:
            tbl = sub_refs[0][0]
            # Find projected column token after SELECT
            proj_match = re.match(r"^\s*(?:DISTINCT\s+)?(?:[\w`\"]+\.)?([`\"]?\w+[`\"]?)", m_notin.group(2), re.IGNORECASE)
            if proj_match:
                col_cand = _strip_ident(proj_match.group(1))
                col_real = next((c for c in tbl.columns if c.lower() == col_cand.lower()), None)
                if col_real:
                    pconn = conn_factory()
                    try:
                        _recreate_table_without_unique(pconn, tbl)
                        pconn.execute(f'UPDATE "{tbl.name}" SET "{col_real}" = NULL WHERE rowid = (SELECT MIN(rowid) FROM "{tbl.name}")')
                        pconn.commit()
                        pert = execute_sql_on_connection(pconn, sql)
                        if pert.ok and pert.row_count == 0 and orig_res.row_count > 0:
                            score = max(score, 0.55)
                            reasons.append("P2a:not_in_null_trap_collapses_to_empty")
                    except sqlite3.Error:
                        pass
                    finally:
                        pconn.close()

    # P2b: ORDER BY col ASC LIMIT k (outer or subquery) without IS NOT NULL / non-empty guard
    for m_ord in re.finditer(r"\bORDER\s+BY\b(.*?)\bLIMIT\s+\d+", sql, re.IGNORECASE | re.DOTALL):
        ord_expr = m_ord.group(1).strip().split(",")[0].strip()
        is_desc = bool(re.search(r"\bDESC\b", ord_expr, re.IGNORECASE))
        if is_desc:
            continue
        cand_tokens = [_strip_ident(t) for t in re.findall(r"(?:[\w`\"]+\.)?([`\"]?\w+[`\"]?)", ord_expr)]
        matched = False
        for tbl, _ in ref_tables:
            for tok in cand_tokens:
                col_real = next((c for c in tbl.columns if c.lower() == tok.lower()), None)
                if not col_real:
                    continue
                has_null_guard = bool(re.search(rf"{re.escape(col_real)}[`\"\s]*IS\s+NOT\s+NULL", sql, re.IGNORECASE))
                has_empty_guard = bool(re.search(rf"{re.escape(col_real)}[`\"\s]*(?:<>|!=)\s*''", sql, re.IGNORECASE))
                if not has_null_guard or not has_empty_guard:
                    pconn = conn_factory()
                    try:
                        _recreate_table_without_unique(pconn, tbl)
                        if not has_null_guard:
                            pconn.execute(
                                f'UPDATE "{tbl.name}" SET "{col_real}" = NULL '
                                f'WHERE rowid = (SELECT MAX(rowid) FROM "{tbl.name}")'
                            )
                            pconn.commit()
                            pert = execute_sql_on_connection(pconn, sql)
                            if pert.ok and pert.rows and (
                                any(cell is None for cell in pert.rows[0])
                                or (pert.rows[0] != orig_res.rows[0] and pert.rows[0] not in orig_res.rows)
                            ):
                                score = max(score, 0.45)
                                reasons.append("P2b:order_by_asc_null_sorts_first")
                        if not has_empty_guard and score < 0.35:
                            # If DB already has '' in col_real, test whether removing '' changes top rank!
                            has_existing_empty = pconn.execute(
                                f'SELECT 1 FROM "{tbl.name}" WHERE "{col_real}" = \'\' LIMIT 1'
                            ).fetchone()
                            if has_existing_empty:
                                pconn.execute(
                                    f'UPDATE "{tbl.name}" SET "{col_real}" = NULL WHERE "{col_real}" = \'\''
                                )
                                pconn.commit()
                                pert2 = execute_sql_on_connection(pconn, sql)
                                if pert2.ok and pert2.rows != orig_res.rows:
                                    score = max(score, 0.45)
                                    reasons.append("P2b:order_by_asc_ranks_empty_string_first")
                            else:
                                sample_val = pconn.execute(
                                    f'SELECT "{col_real}" FROM "{tbl.name}" WHERE "{col_real}" IS NOT NULL LIMIT 1'
                                ).fetchone()
                                if sample_val and isinstance(sample_val[0], str):
                                    pconn.execute(
                                        f'UPDATE "{tbl.name}" SET "{col_real}" = \'\' '
                                        f'WHERE rowid = (SELECT MAX(rowid) FROM "{tbl.name}")'
                                    )
                                    pconn.commit()
                                    pert2 = execute_sql_on_connection(pconn, sql)
                                    if pert2.ok and pert2.rows and pert2.rows[0] != orig_res.rows[0] and pert2.rows[0] not in orig_res.rows:
                                        score = max(score, 0.40)
                                        reasons.append("P2b:order_by_asc_empty_str_sorts_first")
                    except sqlite3.Error:
                        pass
                    finally:
                        pconn.close()
                    matched = True
                    break
            if matched:
                break
        if matched:
            break

    # P2c: COALESCE(col, 0) / IFNULL(col, 0) distortion in AVG/MIN/comparison
    m_coal = _COALESCE_ZERO_RE.search(sql)
    if m_coal and re.search(r"\b(?:AVG|MIN)\s*\(|<=|<", sql, re.IGNORECASE):
        col_tok = _strip_ident(m_coal.group(1).split(".")[-1])
        for tbl, _ in ref_tables:
            col_real = next((c for c in tbl.columns if c.lower() == col_tok.lower()), None)
            if col_real:
                pconn = conn_factory()
                try:
                    _recreate_table_without_unique(pconn, tbl)
                    pconn.execute(
                        f'UPDATE "{tbl.name}" SET "{col_real}" = NULL WHERE rowid IN (SELECT rowid FROM "{tbl.name}" LIMIT 15)'
                    )
                    pconn.commit()
                    pert = execute_sql_on_connection(pconn, sql)
                    if pert.ok and pert.rows != orig_res.rows:
                        score = max(score, 0.45)
                        reasons.append("P2c:coalesce_zero_distorts_nulls")
                except sqlite3.Error:
                    pass
                finally:
                    pconn.close()
                break

    return score >= 0.35, round(score, 4), reasons


def _probe_p3_predicate_sensitivity(
    conn_factory: Any,
    question: str,
    sql: str,
    orig_res: SqlExecResult,
    ref_tables: list[tuple[TableSchema, str]],
) -> tuple[bool, float, list[str]]:
    """P3: Predicate Causal Sensitivity Probe do(drop_target_rows)."""
    if not orig_res.ok or orig_res.v_exec == 0 or not ref_tables:
        return False, 0.0, []

    reasons: list[str] = []
    score = 0.0
    q_low = question.lower()
    m_where = _WHERE_CLAUSE_RE.search(sql)

    if m_where:
        where_body = m_where.group(1).strip()
        # Only test single-table or primary-table direct equality/comparison delete if simple enough
        main_tbl, main_alias = ref_tables[0]
        # Replace alias prefix if needed when deleting from single main table
        # Safely attempt deleting rows matching simple single-table predicates on main_tbl
        pconn = conn_factory()
        try:
            # Find referenced columns in main_tbl that appear in WHERE
            matched_cols = [
                c
                for c in main_tbl.columns
                if re.search(rf"(?<!\w){re.escape(c)}(?!\w)", where_body, re.IGNORECASE)
            ]
            if matched_cols and len(ref_tables) == 1:
                del_sql = f'DELETE FROM "{main_tbl.name}" WHERE rowid IN (SELECT "{main_alias}".rowid FROM "{main_tbl.name}" AS "{main_alias}" WHERE {where_body})'
                try:
                    pconn.execute(del_sql)
                    deleted = pconn.total_changes
                    pconn.commit()
                    if deleted > 0:
                        pert = execute_sql_on_connection(pconn, sql)
                        if pert.ok and pert.v_exec == 1 and pert.result_signature() == orig_res.result_signature():
                            score = max(score, 0.50)
                            reasons.append("P3:output_invariant_after_deleting_where_matches")
                except sqlite3.Error:
                    pass
        finally:
            pconn.close()
    else:
        # No WHERE clause at all despite question specifying explicit filter constraints
        has_numeric = bool(re.search(r"\b\d{2,4}\b", question))
        has_filter_cue = any(cue in q_low for cue in _FILTER_CUES)
        has_having = bool(re.search(r"\bHAVING\b", sql, re.IGNORECASE))
        if (has_numeric or has_filter_cue) and not has_having and "case when" not in sql.lower():
            score = max(score, 0.35)
            reasons.append("P3:missing_where_despite_explicit_question_constraint")

    return score >= 0.35, round(score, 4), reasons


def _probe_p4_structural_invariants(
    conn_factory: Any,
    question: str,
    sql: str,
    orig_res: SqlExecResult,
    ref_tables: list[tuple[TableSchema, str]],
) -> tuple[bool, float, list[str]]:
    """P4: Structural & Arithmetic Invariants (integer division truncation, join blowup, empty table)."""
    if not orig_res.ok or orig_res.v_exec == 0:
        return False, 0.0, []

    reasons: list[str] = []
    score = 0.0
    q_low = question.lower()
    sql_low = sql.lower()

    # P4a: SQLite integer division truncation on ratio/rate/percentage questions
    # Strip quoted identifiers & literals before checking for arithmetic '/' operator
    sql_no_quotes = re.sub(r"`[^`]*`|'[^']*'|\"[^\"]*\"", " ", sql)
    asks_ratio = any(cue in q_low for cue in _RATIO_CUES)
    if asks_ratio and "/" in sql_no_quotes:
        has_float_cast = bool(
            re.search(r"1\.0\s*\*|\*\s*1\.0|CAST\s*\(.*?\s+AS\s+(?:REAL|FLOAT|DOUBLE|DECIMAL|NUMERIC)", sql, re.IGNORECASE)
        )
        if not has_float_cast:
            # Check whether returned numeric cells are integer 0 or truncated ints!
            flat_nums = [
                cell
                for row in orig_res.rows
                for cell in row
                if isinstance(cell, (int, float)) and not isinstance(cell, bool)
            ]
            if flat_nums and all(isinstance(v, int) or float(v).is_integer() for v in flat_nums):
                if any(v == 0 for v in flat_nums):
                    score = max(score, 0.60)
                    reasons.append("P4a:sqlite_integer_division_yields_zero_on_ratio")
                else:
                    score = max(score, 0.35)
                    reasons.append("P4a:sqlite_integer_division_without_float_cast")

    # P4b: Intermediate join cardinality explosion without GROUP BY (including WHERE clause!)
    if len(ref_tables) >= 2 and not re.search(r"\bGROUP\s+BY\b", sql_low) and not sql_low.lstrip().startswith("with "):
        m_from = re.search(
            r"\bFROM\b(.*?)(?:\bGROUP\s+BY\b|\bHAVING\b|\bORDER\s+BY\b|\bLIMIT\b|\bUNION\b|\bINTERSECT\b|\bEXCEPT\b|$)",
            sql,
            re.IGNORECASE | re.DOTALL,
        )
        if m_from:
            max_tbl_rows = max(t.row_count for t, _ in ref_tables)
            pconn = conn_factory()
            try:
                cnt_sql = f"SELECT COUNT(*) FROM {m_from.group(1).strip()}"
                cnt_res = execute_sql_on_connection(pconn, cnt_sql, timeout_s=1.5)
                if cnt_res.ok and cnt_res.rows:
                    join_rows = int(cnt_res.rows[0][0])
                    if max_tbl_rows >= 20 and join_rows > max(5000, 10 * max_tbl_rows) and join_rows > 50 * max(1, orig_res.row_count):
                        score = max(score, 0.45)
                        reasons.append(f"P4b:join_cardinality_explosion_{join_rows}_vs_{max_tbl_rows}")
            except sqlite3.Error:
                pass
            finally:
                pconn.close()

    # P4c: All-NULL aggregate output row (e.g. ((None,),))
    if orig_res.row_count == 1 and orig_res.rows and all(cell is None for cell in orig_res.rows[0]):
        score = max(score, 0.55)
        reasons.append("P4c:all_null_aggregate_result")

    return score >= 0.35, round(score, 4), reasons


def run_metamorphic_probes(
    db_path: Path,
    *,
    question: str,
    sql: str,
    orig_res: SqlExecResult | None = None,
    db_cache: MemoryDBCache | None = None,
) -> ProbeReport:
    """Run deterministic P1-P4 SQLite metamorphic counterfactual probes (zero gold access)."""
    t0 = monotonic()
    if orig_res is None:
        orig_res = execute_sql_readonly(db_path, sql)
    if not orig_res.ok or orig_res.v_exec == 0:
        return ProbeReport(
            p1_flag=False,
            p2_flag=False,
            p3_flag=False,
            p4_flag=False,
            p1_score=0.0,
            p2_score=0.0,
            p3_score=0.0,
            p4_score=0.0,
            risk_score=1.0,
            flagged=True,
            reasons=("exec_failed_or_empty",),
            elapsed_ms=round((monotonic() - t0) * 1000.0, 2),
        )

    own_cache = db_cache is None
    cache = db_cache if db_cache is not None else MemoryDBCache()
    try:
        _, schema = cache._ensure_loaded(db_path)
        ref_tables = _extract_referenced_tables(sql, schema)

        def _factory() -> sqlite3.Connection:
            c, _ = cache.clone_writable(db_path)
            return c

        p1_f, p1_s, p1_r = _probe_p1_granularity(_factory, db_path, question, sql, orig_res, schema, ref_tables)
        p2_f, p2_s, p2_r = _probe_p2_null_boundary(_factory, sql, orig_res, schema, ref_tables)
        p3_f, p3_s, p3_r = _probe_p3_predicate_sensitivity(_factory, question, sql, orig_res, ref_tables)
        p4_f, p4_s, p4_r = _probe_p4_structural_invariants(_factory, question, sql, orig_res, ref_tables)

        reasons = tuple(p1_r + p2_r + p3_r + p4_r)
        # Bounded probabilistic combination of individual probe risk signals
        combined = 1.0 - (1.0 - p1_s) * (1.0 - p2_s) * (1.0 - p3_s) * (1.0 - p4_s)
        risk = round(min(1.0, max(0.0, combined)), 4)
        flagged = any((p1_f, p2_f, p3_f, p4_f)) or risk >= 0.35
        return ProbeReport(
            p1_flag=p1_f,
            p2_flag=p2_f,
            p3_flag=p3_f,
            p4_flag=p4_f,
            p1_score=p1_s,
            p2_score=p2_s,
            p3_score=p3_s,
            p4_score=p4_s,
            risk_score=risk,
            flagged=flagged,
            reasons=reasons,
            elapsed_ms=round((monotonic() - t0) * 1000.0, 2),
        )
    finally:
        if own_cache:
            cache.close()
