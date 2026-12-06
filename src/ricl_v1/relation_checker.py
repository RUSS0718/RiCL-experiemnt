"""Stage C0: Precondition-grounded, schema-legal semantic relation checkers (Entity-Count & NULL/Exclusion).

All relation checks are inferred strictly from task specifications (`PublicTask`) and read-only
SQLite schema constraints (`PRAGMA table_info`, `foreign_key_list`, `index_list`), NEVER from
gold SQL or gold labels. All database mutations execute on cloned `:memory:` connections with
``PRAGMA foreign_keys = ON`` and full constraint enforcement (never dropping PK/UNIQUE/FK keys).
Outputs are strictly tri-state: ``violated`` | ``consistent`` | ``unknown``.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import monotonic
from typing import Any, Literal

from .benchmarks import PublicTask
from .sql_sandbox import SqlExecResult, execute_sql_on_connection, execute_sql_readonly

VerdictStatus = Literal["violated", "consistent", "unknown"]

_COUNT_QUESTION_RE = re.compile(
    r"\b(?:how\s+many(?!\s*[?.!,;]|$)|number\s+of|count\s+of|total\s+number\s+of|give\s+me\s+the\s+count|patient\s+count)\b",
    re.IGNORECASE,
)
_AGG_OR_RANK_DISQUALIFIER_RE = re.compile(
    r"\b(?:average|arithmetic\s+mean|mean\s+(?:of|number|count|score|weight|age|time|expense)|avg|sum\s+of|total\s+(?:cost|amount|spent|score|points)|percentage|percent|ratio|proportion|share\s+of|fraction|larger|largest\s+number|smaller|smallest\s+number|and\s+by\s+how\s+many|difference\s+between)\b",
    re.IGNORECASE,
)
_ZERO_CHILD_EXCLUSION_RE = re.compile(
    r"\b(?:never\s+had|never-examined|never\s+been\s+examined|no\s+laboratory|no\s+examination|without\s+(?:any|enrolled|a)|contain(?:ing)?\s+no|with\s+no\s+(?:lab|test|exam|member|power|atom|bond|record)|including\s+[^.]{0,80}\bno\s+(?:lab|record|test|power))\b",
    re.IGNORECASE,
)
_MISSING_ATTR_RE = re.compile(
    r"\b(?:not\s+recorded|no\s+sex\s+recorded|missing|is\s+null|known\s+full\s+name)\b",
    re.IGNORECASE,
)
_NEG_CLAUSE_RE = re.compile(
    r"\b(?:not|never|without|except|exclude|neither|no|nor)\b",
    re.IGNORECASE,
)
_TABLE_REF_RE = re.compile(
    r"\b(?:FROM|JOIN)\s+(`[^`]+`|\"[^\"]+\"|\[[^\]]+\]|[\w\.]+)",
    re.IGNORECASE,
)
_NOT_IN_RE = re.compile(r"\bNOT\s+IN\s*\(\s*SELECT\b", re.IGNORECASE)
_FIXED_SINGLE_ENTITY_RE = re.compile(
    r"\b(?:CDS\s+code\s+\d+|molecule\s+[A-Z0-9_]+|atom\s+[A-Z0-9_]+|with\s+ID\s+\d+)\b",
    re.IGNORECASE,
)

# Domain-aligned noun aliases mapped to schema table names (extendable without code forks)
_ENTITY_NOUN_HINTS: dict[str, tuple[str, ...]] = {
    "patient": ("patient", "patients"),
    "examination": ("examination", "examinations", "exam", "exams"),
    "laboratory": ("lab", "labs", "laboratory", "test", "tests", "antibody", "result", "results"),
    "schools": ("school", "schools"),
    "satscores": ("sat", "test taker", "test takers"),
    "frpm": ("frpm", "meal", "meals", "lunch"),
    "drivers": ("driver", "drivers", "runner-up", "runners-up", "winner", "winners"),
    "races": ("race", "races", "grand prix", "grands prix"),
    "constructors": ("constructor", "constructors", "team", "teams"),
    "results": ("race finish", "finish", "finishes"),
    "pitstops": ("pit stop", "pit stops"),
    "qualifying": ("qualifying",),
    "member": ("member", "members", "person", "people"),
    "major": ("major", "majors", "field of study", "fields of study"),
    "event": ("event", "events", "meeting", "meetings"),
    "expense": ("expense", "expenses", "purchase", "purchases", "item", "items"),
    "attendance": ("attendance", "attended"),
    "superhero": ("hero", "heroes", "superhero", "superheroes", "character", "characters"),
    "superpower": ("power", "powers", "superpower", "superpowers"),
    "hero_power": ("superpower", "superpowers", "power", "powers"),
    "publisher": ("publisher", "publishers"),
    "race": ("race", "races", "species"),
    "molecule": ("molecule", "molecules", "compound", "compounds"),
    "atom": ("atom", "atoms"),
    "bond": ("bond", "bonds"),
}


@dataclass
class RichColumn:
    name: str
    col_type: str
    notnull: bool
    default_val: Any
    pk_pos: int


@dataclass
class RichTableSchema:
    name: str
    columns: list[RichColumn]
    pk_columns: list[str]
    fk_targets: list[tuple[str, str, str]]  # (from_col, to_table, to_col)
    unique_sets: list[tuple[str, ...]]
    row_count: int

    def col_map(self) -> dict[str, RichColumn]:
        return {c.name.lower(): c for c in self.columns}


@dataclass(frozen=True)
class RelationCheckItem:
    """Single precondition-grounded relation check outcome."""

    relation_id: str
    family: str  # "entity_count" | "null_exclusion"
    status: VerdictStatus
    precondition_summary: str
    mutation_summary: str
    expected_relation: str
    observed_delta: str
    witness: dict[str, Any] = field(default_factory=dict)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RelationReport:
    """Aggregated tri-state verification report for one task + candidate SQL."""

    status: VerdictStatus  # "violated" if any check violated; "consistent" if >=1 consistent & 0 violated; else "unknown"
    applicable_checks: int
    violated_checks: tuple[str, ...]
    consistent_checks: tuple[str, ...]
    unknown_reasons: tuple[str, ...]
    items: tuple[RelationCheckItem, ...]
    elapsed_ms: float

    @property
    def flagged(self) -> bool:
        return self.status == "violated"

    @property
    def risk_score(self) -> float:
        if self.status == "violated":
            return 1.0
        if self.status == "unknown":
            return 0.5
        return 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "applicable_checks": self.applicable_checks,
            "violated_checks": list(self.violated_checks),
            "consistent_checks": list(self.consistent_checks),
            "unknown_reasons": list(self.unknown_reasons),
            "items": [it.to_dict() for it in self.items],
            "elapsed_ms": self.elapsed_ms,
        }


class RichSchemaDBCache:
    """Master `:memory:` SQLite cache with full PK/FK/UNIQUE/NOT NULL introspection."""

    def __init__(self) -> None:
        self._masters: dict[str, sqlite3.Connection] = {}
        self._schemas: dict[str, dict[str, RichTableSchema]] = {}

    def close(self) -> None:
        for conn in self._masters.values():
            conn.close()
        self._masters.clear()
        self._schemas.clear()

    def get_schema(self, db_path: Path) -> dict[str, RichTableSchema]:
        self._ensure_loaded(db_path)
        return self._schemas[str(db_path.resolve())]

    def _ensure_loaded(self, db_path: Path) -> tuple[sqlite3.Connection, dict[str, RichTableSchema]]:
        key = str(db_path.resolve())
        if key not in self._masters:
            disk_uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
            src = sqlite3.connect(disk_uri, uri=True)
            mem = sqlite3.connect(":memory:")
            src.backup(mem)
            src.close()
            self._masters[key] = mem
            self._schemas[key] = _introspect_rich_schema(mem)
        return self._masters[key], self._schemas[key]

    def clone_writable(self, db_path: Path) -> tuple[sqlite3.Connection, dict[str, RichTableSchema]]:
        master, schema = self._ensure_loaded(db_path)
        clone = sqlite3.connect(":memory:")
        master.backup(clone)
        clone.execute("PRAGMA foreign_keys = ON")
        return clone, schema


def _introspect_rich_schema(conn: sqlite3.Connection) -> dict[str, RichTableSchema]:
    tables = [
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    ]
    out: dict[str, RichTableSchema] = {}
    for t in tables:
        info = conn.execute(f'PRAGMA table_info("{t}")').fetchall()
        cols = [
            RichColumn(
                name=str(r[1]),
                col_type=str(r[2] or "").upper(),
                notnull=bool(r[3]),
                default_val=r[4],
                pk_pos=int(r[5]),
            )
            for r in info
        ]
        pks = [c.name for c in sorted((c for c in cols if c.pk_pos > 0), key=lambda x: x.pk_pos)]
        fks = [(str(fk[3]), str(fk[2]), str(fk[4])) for fk in conn.execute(f'PRAGMA foreign_key_list("{t}")').fetchall()]
        uniques: list[tuple[str, ...]] = []
        for idx in conn.execute(f'PRAGMA index_list("{t}")').fetchall():
            if int(idx[2]) == 1:
                idx_name = str(idx[1]).replace('"', '""')
                icols = [
                    str(ir[2])
                    for ir in sorted(
                        conn.execute(f'PRAGMA index_info("{idx_name}")').fetchall(), key=lambda x: int(x[0])
                    )
                    if ir[2] is not None
                ]
                if icols:
                    uniques.append(tuple(icols))
        if pks and tuple(pks) not in uniques:
            uniques.append(tuple(pks))
        cnt = int(conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0])
        out[t.lower()] = RichTableSchema(
            name=t,
            columns=cols,
            pk_columns=pks,
            fk_targets=fks,
            unique_sets=uniques,
            row_count=cnt,
        )
    return out


def _q_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _table_mentioned_in_question(table_name: str, q_low: str) -> bool:
    t_low = table_name.lower()
    if re.search(rf"\b{re.escape(t_low)}s?\b", q_low):
        return True
    for hint in _ENTITY_NOUN_HINTS.get(t_low, ()):
        if re.search(rf"\b{re.escape(hint)}\b", q_low):
            return True
    return False


def _asked_entity_table(question: str, schema: dict[str, RichTableSchema]) -> RichTableSchema | None:
    """Identify the primary counted entity table directly inside the question's count/exclusion noun phrase."""
    q_low = question.lower()
    # Extract tight local noun phrases immediately following count / exclusion quantifiers
    windows = re.findall(
        r"\b(?:how\s+many|number\s+of|count\s+of|total\s+number\s+of|which\s+distinct|with\s+no|without\s+any|never\s+had\s+(?:a|an)?)\s+([^?.!,;]{1,55})",
        q_low,
    )
    if not windows:
        windows = [q_low]
    best: tuple[int, RichTableSchema] | None = None
    for win in windows:
        # Stop at relative clauses/verbs that shift from subject noun to conditioning noun (e.g. "atoms bonded to X")
        subj_phrase = re.split(r"\b(?:are|were|who|that|which|in|for|from|bonded\s+to|carried\s+by|have|had|with)\b", win, maxsplit=1)[0]
        check_span = subj_phrase.strip() or win
        for t_low, tmeta in schema.items():
            hints = list(_ENTITY_NOUN_HINTS.get(t_low, (t_low, f"{t_low}s")))
            for h in hints:
                m_h = re.search(rf"\b{re.escape(h)}\b", check_span)
                if m_h:
                    cand = (m_h.start(), tmeta)
                    if best is None or cand[0] < best[0]:
                        best = cand
    return best[1] if best else None


def _referenced_tables(sql: str, schema: dict[str, RichTableSchema]) -> list[RichTableSchema]:
    found: list[RichTableSchema] = []
    seen: set[str] = set()
    for m in _TABLE_REF_RE.finditer(sql):
        tlow = m.group(1).strip().strip("`\"[]").split(".")[-1].lower()
        if tlow in schema and tlow not in seen:
            seen.add(tlow)
            found.append(schema[tlow])
    if not found:
        low = sql.lower()
        for tlow, tmeta in schema.items():
            if re.search(rf"(?<!\w){re.escape(tlow)}(?!\w)", low):
                found.append(tmeta)
    return found


_MONTH_MAP: dict[str, int] = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}


def _extract_date_bounds(question: str, evidence: str) -> list[tuple[str, str]]:
    """Extract conservative `(op, YYYY-MM-DD)` date constraints from natural language."""
    text = f"{question} {evidence}"
    out: list[tuple[str, str]] = []
    # Match "after/since/before 1 January 1960" or "after 1980-01-01"
    for m in re.finditer(
        r"\b(after|since|before)\s+(?:(\d{1,2})\s+([a-z]+)\s+(\d{4})|(\d{4}-\d{2}-\d{2})|(\d{2})/(\d{2})/(\d{4}))",
        text,
        re.IGNORECASE,
    ):
        prep = m.group(1).lower()
        op = ">" if prep in {"after", "since"} else "<"
        if m.group(2) and m.group(3) and m.group(4):
            mo = _MONTH_MAP.get(m.group(3).lower())
            if mo:
                out.append((op, f"{int(m.group(4)):04d}-{mo:02d}-{int(m.group(2)):02d}"))
        elif m.group(5):
            out.append((op, m.group(5)))
        elif m.group(6) and m.group(7) and m.group(8):
            out.append((op, f"{int(m.group(8)):04d}-{int(m.group(6)):02d}-{int(m.group(7)):02d}"))
    return out


def _extract_question_literals(question: str, evidence: str) -> list[str]:
    """Extract conservative domain literals (quoted tokens, date ISO, standalone years) from question + evidence."""
    text = f"{question} {evidence}"
    lits: list[str] = []
    lits.extend(re.findall(r"'([^']{1,40})'|\"([^\"]{1,40})\"", text))
    flat: list[str] = []
    for a, b in lits:
        val = (a or b).strip()
        if val:
            flat.append(val)
    for _, iso in _extract_date_bounds(question, evidence):
        flat.append(iso)
    # Only extract bare YYYY years when NOT part of a parsed 'DD Month YYYY' date phrase
    cleaned = re.sub(r"\b\d{1,2}\s+(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{4}\b", "", text, flags=re.IGNORECASE)
    flat.extend(re.findall(r"\b(?:19|20)\d\d(?:-\d\d-\d\d)?\b", cleaned))
    out: list[str] = []
    for v in flat:
        if v not in out:
            out.append(v)
    return out


def _next_pk_value(conn: sqlite3.Connection, tbl: RichTableSchema, col_name: str, base_val: Any, offset: int) -> Any:
    """Synthesize a fresh unused PK / UNIQUE value respecting SQLite column type and format."""
    q_t = _q_ident(tbl.name)
    q_c = _q_ident(col_name)
    col_meta = tbl.col_map().get(col_name.lower())
    ctype = col_meta.col_type if col_meta else ""
    if isinstance(base_val, int) or "INT" in ctype:
        mx = conn.execute(f"SELECT COALESCE(MAX({q_c}), 0) FROM {q_t} WHERE typeof({q_c})='integer'").fetchone()[0]
        return int(mx) + offset + 100
    sval = str(base_val or "clone")
    date_m = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", sval)
    if date_m:
        yr, mo, dy = int(date_m.group(1)), int(date_m.group(2)), int(date_m.group(3))
        for d_try in range(1, 29):
            if d_try == dy:
                continue
            cand = f"{yr:04d}-{mo:02d}-{d_try:02d}"
            exists = conn.execute(f"SELECT 1 FROM {q_t} WHERE {q_c} = ?", (cand,)).fetchone()
            if exists is None:
                return cand
    return f"{sval[:40]}__clone_{offset}"


def _pick_witness_child_row(
    conn: sqlite3.Connection,
    child: RichTableSchema,
    fk_col: str,
    schema: dict[str, RichTableSchema],
    literals: list[str],
    date_bounds: list[tuple[str, str]] | None = None,
) -> tuple[list[Any] | None, Any]:
    """Select an existing Child row whose parent has >=1 child and best matches question/FK-parent literals."""
    q_c = _q_ident(child.name)
    q_fk = _q_ident(fk_col)
    fk_idx = next(i for i, c in enumerate(child.columns) if c.name == fk_col)
    date_col_idxs = [i for i, c in enumerate(child.columns) if "date" in c.name.lower() or "dob" in c.name.lower() or "year" in c.name.lower()]
    if not literals and not date_bounds:
        rows = conn.execute(f"SELECT * FROM {q_c} WHERE {q_fk} IS NOT NULL LIMIT 200").fetchall()
        if not rows:
            return None, None
        r0 = list(rows[0])
        return r0, r0[fk_idx]

    # Collect matching parent keys across up to 5000 rows from FK target tables matching question literals
    matching_parent_vals: dict[str, set[Any]] = {}
    for fc, to_tbl, to_col in child.fk_targets:
        tmeta = schema.get(to_tbl.lower())
        if tmeta is None:
            continue
        p_rows = conn.execute(f"SELECT * FROM {_q_ident(tmeta.name)} LIMIT 5000").fetchall()
        tc_idx = next((i for i, c in enumerate(tmeta.columns) if c.name == to_col), None)
        if tc_idx is None:
            continue
        matched_ids: set[Any] = set()
        for pr in p_rows:
            p_str = " ".join(str(x) for x in pr if x is not None).lower()
            if any(re.search(rf"(?<!\w){re.escape(lit.lower())}(?!\w)", p_str) for lit in literals):
                matched_ids.add(pr[tc_idx])
        if matched_ids:
            matching_parent_vals[fc] = matched_ids

    rows: list[Any] = []
    # Query Child rows constrained by ALL matched FK filters (e.g., races.name='Italian Grand Prix' in `results`)
    where_clauses: list[str] = [f"{q_fk} IS NOT NULL"]
    params: list[Any] = []
    for fc, m_ids in matching_parent_vals.items():
        if m_ids:
            sample_pks = list(m_ids)[:80]
            ph = ", ".join("?" for _ in sample_pks)
            where_clauses.append(f"{_q_ident(fc)} IN ({ph})")
            params.extend(sample_pks)
    if len(where_clauses) > 1:
        rows = conn.execute(
            f"SELECT * FROM {q_c} WHERE {' AND '.join(where_clauses)} LIMIT 400",
            params,
        ).fetchall()
        if not rows and fk_col in matching_parent_vals and matching_parent_vals[fk_col]:
            sample_pks = list(matching_parent_vals[fk_col])[:80]
            ph = ", ".join("?" for _ in sample_pks)
            rows = conn.execute(
                f"SELECT * FROM {q_c} WHERE {q_fk} IN ({ph}) LIMIT 400",
                sample_pks,
            ).fetchall()
    if not rows:
        rows = conn.execute(f"SELECT * FROM {q_c} WHERE {q_fk} IS NOT NULL LIMIT 4000").fetchall()
    if not rows:
        return None, None

    col_idx_map = {c.name: i for i, c in enumerate(child.columns)}
    best_score = -1
    best_row = list(rows[0])
    for row in rows:
        row_str = " ".join(str(x) for x in row if x is not None).lower()
        sc = sum(1 for lit in literals if lit.lower() in row_str)
        for fc, m_ids in matching_parent_vals.items():
            if fc in col_idx_map and row[col_idx_map[fc]] in m_ids:
                sc += 3
        for op, d_iso in (date_bounds or []):
            for di in date_col_idxs:
                val = str(row[di] or "")
                if re.match(r"^\d{4}-\d{2}-\d{2}", val) and ((op == ">" and val > d_iso) or (op == "<" and val < d_iso)):
                    sc += 3
        if sc > best_score:
            best_score = sc
            best_row = list(row)
    return best_row, best_row[fk_idx]


def _legal_insert_child_clone(
    conn: sqlite3.Connection,
    child: RichTableSchema,
    fk_col: str,
    parent_val: Any,
    template_row: list[Any],
    *,
    offset: int = 1,
) -> tuple[bool, str]:
    """Insert a constraint-preserving clone of `template_row` for `parent_val` with FK enforcement."""
    new_row = list(template_row)
    col_names = [c.name for c in child.columns]
    name_to_idx = {c.name: i for i, c in enumerate(child.columns)}
    fk_target_map = {fc: (tt, tc) for fc, tt, tc in child.fk_targets}
    new_row[name_to_idx[fk_col]] = parent_val

    non_fk_pk_cols = [c for c in child.pk_columns if c != fk_col]
    for uc in child.unique_sets:
        if all(c == fk_col for c in uc):
            return False, f"unique_constraint_on_fk_only:{child.name}.{fk_col}"
        for c in uc:
            if c != fk_col and c not in non_fk_pk_cols:
                non_fk_pk_cols.append(c)

    if not child.pk_columns and not child.unique_sets:
        pass
    elif non_fk_pk_cols:
        target_col = non_fk_pk_cols[0]
        idx = name_to_idx[target_col]
        # Never mutate a PK column that is itself an FK to another table (e.g. `connected(atom_id, atom_id2)`),
        # because substituting a different target entity legitimately adds a new edge/entity.
        if target_col in fk_target_map:
            return False, f"composite_fk_key_cannot_clone:{child.name}.{target_col}"
        new_row[idx] = _next_pk_value(conn, child, target_col, new_row[idx], offset)
    else:
        return False, f"composite_key_cannot_clone_same_parent:{child.name}.{child.pk_columns}"

    placeholders = ", ".join("?" for _ in col_names)
    col_sql = ", ".join(_q_ident(c) for c in col_names)
    try:
        conn.execute(f"INSERT INTO {_q_ident(child.name)} ({col_sql}) VALUES ({placeholders})", new_row)
        return True, f"cloned {child.name} for {fk_col}={parent_val!r} (mutated={non_fk_pk_cols[:1]})"
    except sqlite3.Error as exc:
        return False, f"schema_constraint_rejected:{exc}"


def _extract_scalar_number(res: SqlExecResult) -> float | None:
    if not res.ok or len(res.rows) != 1 or len(res.columns) != 1:
        return None
    val = res.rows[0][0]
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return None


def _check_entity_distinctness(
    task: PublicTask,
    sql: str,
    orig_res: SqlExecResult,
    schema: dict[str, RichTableSchema],
    cache: RichSchemaDBCache,
    db_path: Path,
) -> RelationCheckItem:
    """Check R1: Parent entity count must remain invariant when legally cloning 1:N child rows."""
    q_low = task.question.lower()
    ev_low = task.evidence.lower()
    if not _COUNT_QUESTION_RE.search(q_low):
        return RelationCheckItem(
            "R1_entity_distinctness",
            "entity_count",
            "unknown",
            "question is not an entity count query",
            "none",
            "n/a",
            "n/a",
            reason="precondition_not_count",
        )
    if _AGG_OR_RANK_DISQUALIFIER_RE.search(f"{q_low} {ev_low}"):
        return RelationCheckItem(
            "R1_entity_distinctness",
            "entity_count",
            "unknown",
            "question contains ratio/average/sum/ranking/threshold aggregates",
            "none",
            "n/a",
            "n/a",
            reason="precondition_disqualified_aggregate",
        )

    scalar0 = _extract_scalar_number(orig_res)
    is_grouped_count = False
    if scalar0 is None:
        # Support grouped (key..., integer_count) queries when output is clean numeric counts without ranking/ties
        if (
            orig_res.ok
            and len(orig_res.rows) >= 1
            and len(orig_res.columns) >= 2
            and all(isinstance(r[-1], int) for r in orig_res.rows)
        ):
            is_grouped_count = True
        else:
            return RelationCheckItem(
                "R1_entity_distinctness",
                "entity_count",
                "unknown",
                "output is not a scalar or clean grouped integer count",
                "none",
                "n/a",
                "n/a",
                reason="precondition_non_scalar_output",
            )

    parent_tbl = _asked_entity_table(task.question, schema)
    if parent_tbl is None:
        return RelationCheckItem(
            "R1_entity_distinctness",
            "entity_count",
            "unknown",
            "could not ground counted parent entity table in schema",
            "none",
            "n/a",
            "n/a",
            reason="precondition_no_parent_table",
        )

    ref_tables = _referenced_tables(sql, schema)
    child_pair: tuple[RichTableSchema, str] | None = None
    for rt in ref_tables:
        if rt.name == parent_tbl.name:
            continue
        for fk_col, to_tbl, _to_col in rt.fk_targets:
            if to_tbl.lower() == parent_tbl.name.lower():
                child_pair = (rt, fk_col)
                break
        if child_pair is not None:
            break

    if child_pair is None:
        return RelationCheckItem(
            "R1_entity_distinctness",
            "entity_count",
            "unknown",
            f"query does not join a 1:N FK child of parent entity {parent_tbl.name}",
            "none",
            "n/a",
            "n/a",
            reason="precondition_no_child_join",
        )

    child_tbl, fk_col = child_pair
    literals = _extract_question_literals(task.question, task.evidence)
    date_bounds = _extract_date_bounds(task.question, task.evidence)
    clone, _ = cache.clone_writable(db_path)
    try:
        tmpl, p_val = _pick_witness_child_row(clone, child_tbl, fk_col, schema, literals, date_bounds)
        if tmpl is None:
            return RelationCheckItem(
                "R1_entity_distinctness",
                "entity_count",
                "unknown",
                f"no witness rows in {child_tbl.name}",
                "none",
                "n/a",
                "n/a",
                reason="no_witness_row",
            )
        inserted, mut_desc = _legal_insert_child_clone(clone, child_tbl, fk_col, p_val, tmpl, offset=1)
        if not inserted:
            return RelationCheckItem(
                "R1_entity_distinctness",
                "entity_count",
                "unknown",
                f"parent={parent_tbl.name}, child={child_tbl.name}",
                mut_desc,
                "n/a",
                "n/a",
                reason=mut_desc,
            )
        res1 = execute_sql_on_connection(clone, sql)
    finally:
        clone.close()

    if is_grouped_count:
        if not res1.ok:
            return RelationCheckItem(
                "R1_entity_distinctness",
                "entity_count",
                "violated",
                f"grouped entity count on `{parent_tbl.name}` via 1:N `{child_tbl.name}.{fk_col}`",
                mut_desc,
                "grouped counts unchanged",
                f"failed_after:{res1.error}",
                reason="query_failed_after_legal_child_clone",
            )
        sum0 = sum(int(r[-1]) for r in orig_res.rows)
        sum1 = sum(int(r[-1]) for r in res1.rows if isinstance(r[-1], int))
        if res1.row_count != orig_res.row_count or sum1 > sum0:
            return RelationCheckItem(
                "R1_entity_distinctness",
                "entity_count",
                "violated",
                f"grouped entity count on `{parent_tbl.name}` via 1:N `{child_tbl.name}.{fk_col}`",
                mut_desc,
                "row_count and group count sum unchanged",
                f"rows {orig_res.row_count}->{res1.row_count}, sum {sum0}->{sum1}",
                witness={"parent": parent_tbl.name, "child": child_tbl.name, "sum0": sum0, "sum1": sum1},
                reason="child_clone_inflated_grouped_count",
            )
        return RelationCheckItem(
            "R1_entity_distinctness",
            "entity_count",
            "consistent",
            f"grouped entity count on `{parent_tbl.name}` via 1:N `{child_tbl.name}.{fk_col}`",
            mut_desc,
            "grouped counts unchanged",
            "grouped counts invariant",
            reason="invariant_held_grouped",
        )

    scalar1 = _extract_scalar_number(res1)
    if scalar1 is None:
        return RelationCheckItem(
            "R1_entity_distinctness",
            "entity_count",
            "violated" if not res1.ok else "unknown",
            f"scalar count of parent={parent_tbl.name} via 1:N child={child_tbl.name}",
            mut_desc,
            "count unchanged (delta == 0)",
            f"before={scalar0}, after_err_or_shape={res1.error or res1.row_count}",
            witness={"parent": parent_tbl.name, "child": child_tbl.name, "before": scalar0},
            reason="query_failed_after_legal_child_clone",
        )

    delta = round(scalar1 - scalar0, 6)
    if delta > 1e-6:
        return RelationCheckItem(
            "R1_entity_distinctness",
            "entity_count",
            "violated",
            f"distinct parent entity `{parent_tbl.name}` count under 1:N `{child_tbl.name}.{fk_col}`",
            mut_desc,
            "delta == 0 (entity distinctness)",
            f"{scalar0} -> {scalar1} (delta=+{delta})",
            witness={"parent": parent_tbl.name, "child": child_tbl.name, "fk": fk_col, "before": scalar0, "after": scalar1},
            reason="child_clone_inflated_parent_count",
        )
    if delta < -1e-6:
        return RelationCheckItem(
            "R1_entity_distinctness",
            "entity_count",
            "violated",
            f"distinct parent entity `{parent_tbl.name}` count under 1:N `{child_tbl.name}.{fk_col}`",
            mut_desc,
            "delta >= 0",
            f"{scalar0} -> {scalar1} (delta={delta})",
            witness={"parent": parent_tbl.name, "child": child_tbl.name, "before": scalar0, "after": scalar1},
            reason="child_clone_shrank_parent_count",
        )
    return RelationCheckItem(
        "R1_entity_distinctness",
        "entity_count",
        "consistent",
        f"distinct parent entity `{parent_tbl.name}` count under 1:N `{child_tbl.name}.{fk_col}`",
        mut_desc,
        "delta == 0",
        "delta == 0",
        reason="invariant_held",
    )


def _check_not_in_null_collapse(
    task: PublicTask,
    sql: str,
    orig_res: SqlExecResult,
    schema: dict[str, RichTableSchema],
    cache: RichSchemaDBCache,
    db_path: Path,
) -> RelationCheckItem:
    """Check R2A: Legal NULL on referenced nullable non-PK column must not collapse positive result set to 0."""
    q_low = f"{task.question} {task.evidence}".lower()
    if not _NEG_CLAUSE_RE.search(q_low) and not _NOT_IN_RE.search(sql):
        return RelationCheckItem(
            "R2A_null_exclusion_collapse",
            "null_exclusion",
            "unknown",
            "no exclusion/negation semantics or NOT IN subquery",
            "none",
            "n/a",
            "n/a",
            reason="precondition_no_negation",
        )

    scalar0 = _extract_scalar_number(orig_res)
    if orig_res.row_count == 0 or (scalar0 is not None and scalar0 <= 0):
        return RelationCheckItem(
            "R2A_null_exclusion_collapse",
            "null_exclusion",
            "unknown",
            "baseline result already empty or zero",
            "none",
            "n/a",
            "n/a",
            reason="precondition_nonpositive_baseline",
        )

    ref_tables = _referenced_tables(sql, schema)
    candidate_targets: list[tuple[RichTableSchema, str]] = []
    sql_low = sql.lower()
    # Restrict nullable-FK poison check to entity tables with a PK (avoids PK-less BIRD raw junction tables)
    for tbl in ref_tables:
        if not tbl.pk_columns:
            continue
        fk_cols = [fc for fc, _tt, _tc in tbl.fk_targets]
        for c in tbl.columns:
            if not c.notnull and c.pk_pos == 0 and c.name in fk_cols and c.name.lower() in sql_low:
                candidate_targets.append((tbl, c.name))
        for c in tbl.columns:
            if not c.notnull and c.pk_pos == 0 and c.name in fk_cols and (tbl, c.name) not in candidate_targets:
                candidate_targets.append((tbl, c.name))
        for c in tbl.columns:
            if not c.notnull and c.pk_pos == 0 and c.name not in fk_cols and c.name.lower() in sql_low:
                candidate_targets.append((tbl, c.name))

    if not candidate_targets:
        return RelationCheckItem(
            "R2A_null_exclusion_collapse",
            "null_exclusion",
            "unknown",
            "no legal nullable non-PK columns in referenced tables",
            "none",
            "n/a",
            "n/a",
            reason="precondition_no_nullable_nonpk_col",
        )

    # Test top candidate nullable column(s) across diverse FK strata so NULL enters subqueries
    clone, _ = cache.clone_writable(db_path)
    mut_desc = "none"
    inserted_cnt = 0
    try:
        for tbl, col_name in candidate_targets[:2]:
            other_fks = [fc for fc, _, _ in tbl.fk_targets if fc != col_name]
            sample_rows: list[Any] = []
            if other_fks:
                # Sample across distinct FK values (e.g. gender_id=Male/Female) used in SQL if possible
                grp_col = next((fc for fc in other_fks if fc.lower() in sql_low), other_fks[0])
                sample_rows = clone.execute(
                    f"SELECT * FROM {_q_ident(tbl.name)} WHERE {_q_ident(grp_col)} IS NOT NULL GROUP BY {_q_ident(grp_col)} LIMIT 8"
                ).fetchall()
            if not sample_rows:
                rows = clone.execute(f"SELECT * FROM {_q_ident(tbl.name)} LIMIT 400").fetchall()
                if rows:
                    sample_rows = [rows[i] for i in sorted({0, len(rows) // 2, len(rows) - 1})]
            idx_map = {c.name: i for i, c in enumerate(tbl.columns)}
            for base_r in sample_rows[:5]:
                new_row = list(base_r)
                new_row[idx_map[col_name]] = None
                for pkc in tbl.pk_columns:
                    if pkc != col_name:
                        new_row[idx_map[pkc]] = _next_pk_value(clone, tbl, pkc, new_row[idx_map[pkc]], 7 + inserted_cnt)
                for uc in tbl.unique_sets:
                    for c in uc:
                        if c != col_name and c not in tbl.pk_columns:
                            new_row[idx_map[c]] = _next_pk_value(clone, tbl, c, new_row[idx_map[c]], 7 + inserted_cnt)
                cols_sql = ", ".join(_q_ident(c.name) for c in tbl.columns)
                qs = ", ".join("?" for _ in tbl.columns)
                try:
                    clone.execute(f"INSERT INTO {_q_ident(tbl.name)} ({cols_sql}) VALUES ({qs})", new_row)
                    mut_desc = f"inserted legal row(s) into {tbl.name} with {col_name}=NULL"
                    inserted_cnt += 1
                except sqlite3.Error:
                    continue
        if inserted_cnt == 0:
            return RelationCheckItem(
                "R2A_null_exclusion_collapse",
                "null_exclusion",
                "unknown",
                "could not insert legal NULL row without constraint conflict",
                "none",
                "n/a",
                "n/a",
                reason="schema_constraint_blocked_null_insert",
            )
        res1 = execute_sql_on_connection(clone, sql)
    finally:
        clone.close()

    scalar1 = _extract_scalar_number(res1)
    # Catch BOTH 0-row collapse AND scalar aggregate returning SQL NULL [(None,)] on NOT IN poison
    is_null_scalar_collapse = (
        orig_res.row_count == 1
        and len(orig_res.columns) == 1
        and orig_res.rows[0][0] is not None
        and res1.ok
        and res1.row_count == 1
        and res1.rows[0][0] is None
    )
    collapsed = (
        (not res1.ok)
        or (orig_res.row_count > 0 and res1.row_count == 0)
        or is_null_scalar_collapse
        or (scalar0 is not None and scalar0 >= 2 and scalar1 is not None and scalar1 == 0)
    )
    if collapsed:
        return RelationCheckItem(
            "R2A_null_exclusion_collapse",
            "null_exclusion",
            "violated",
            f"nullable non-PK witness under negation/exclusion semantics ({candidate_targets[0][0].name}.{candidate_targets[0][1]})",
            mut_desc,
            "unrelated entities preserved (no three-valued NULL collapse to 0)",
            f"rows {orig_res.row_count} -> {res1.row_count} (scalar {scalar0} -> {scalar1})",
            witness={"table": candidate_targets[0][0].name, "null_col": candidate_targets[0][1], "before_rows": orig_res.row_count, "after_rows": res1.row_count},
            reason="three_valued_null_collapse",
        )
    return RelationCheckItem(
        "R2A_null_exclusion_collapse",
        "null_exclusion",
        "consistent",
        "nullable non-PK witness under negation/exclusion semantics",
        mut_desc,
        "no three-valued NULL collapse",
        f"rows {orig_res.row_count} -> {res1.row_count}",
        reason="no_null_collapse",
    )


def _check_zero_child_parent_inclusion(
    task: PublicTask,
    sql: str,
    orig_res: SqlExecResult,
    schema: dict[str, RichTableSchema],
    cache: RichSchemaDBCache,
    db_path: Path,
) -> RelationCheckItem:
    """Check R2B: Unmatched/never-examined parent entities must be included when inserted with 0 child rows."""
    text = f"{task.question} {task.evidence}"
    if not _ZERO_CHILD_EXCLUSION_RE.search(text):
        return RelationCheckItem(
            "R2B_zero_child_parent_inclusion",
            "null_exclusion",
            "unknown",
            "no explicit zero-child parent inclusion specification",
            "none",
            "n/a",
            "n/a",
            reason="precondition_no_zero_child_spec",
        )
    if _FIXED_SINGLE_ENTITY_RE.search(text):
        return RelationCheckItem(
            "R2B_zero_child_parent_inclusion",
            "null_exclusion",
            "unknown",
            "fixed single entity ID query",
            "none",
            "n/a",
            "n/a",
            reason="precondition_single_fixed_entity",
        )
    scalar0 = _extract_scalar_number(orig_res)
    if scalar0 is None or scalar0 < 0:
        return RelationCheckItem(
            "R2B_zero_child_parent_inclusion",
            "null_exclusion",
            "unknown",
            "output is not a scalar aggregate",
            "none",
            "n/a",
            "n/a",
            reason="precondition_non_scalar_output",
        )

    parent_tbl = _asked_entity_table(task.question, schema)
    if parent_tbl is None or not parent_tbl.pk_columns:
        return RelationCheckItem(
            "R2B_zero_child_parent_inclusion",
            "null_exclusion",
            "unknown",
            "no identifiable parent table with PK",
            "none",
            "n/a",
            "n/a",
            reason="precondition_no_parent_pk",
        )

    # Confirm a referenced child table has an FK pointing to parent_tbl
    ref_tables = _referenced_tables(sql, schema)
    has_child = any(
        to_tbl.lower() == parent_tbl.name.lower()
        for rt in ref_tables
        if rt.name != parent_tbl.name
        for _, to_tbl, _ in rt.fk_targets
    )
    if not has_child:
        return RelationCheckItem(
            "R2B_zero_child_parent_inclusion",
            "null_exclusion",
            "unknown",
            f"query does not check a child table referencing {parent_tbl.name}",
            "none",
            "n/a",
            "n/a",
            reason="precondition_no_child_table_ref",
        )

    # Pick an existing parent template matching ALL detectable date bounds & literals
    literals = _extract_question_literals(task.question, task.evidence)
    date_bounds = _extract_date_bounds(task.question, task.evidence)
    clone, _ = cache.clone_writable(db_path)
    try:
        rows = clone.execute(f"SELECT * FROM {_q_ident(parent_tbl.name)} LIMIT 800").fetchall()
        if not rows:
            return RelationCheckItem(
                "R2B_zero_child_parent_inclusion",
                "null_exclusion",
                "unknown",
                f"empty parent table {parent_tbl.name}",
                "none",
                "n/a",
                "n/a",
                reason="empty_parent_table",
            )
        date_col_idxs = [
            i
            for i, c in enumerate(parent_tbl.columns)
            if "date" in c.name.lower() or "birth" in c.name.lower() or "dob" in c.name.lower()
        ]
        # Filter candidates that satisfy explicit date bounds if any date bound exists
        filtered_rows = []
        for r in rows:
            ok_db = True
            for op, d_iso in date_bounds:
                if date_col_idxs:
                    vals = [str(r[di] or "") for di in date_col_idxs if re.match(r"^\d{4}-\d{2}-\d{2}", str(r[di] or ""))]
                    if (op == ">" and not any(v > d_iso for v in vals)) or (op == "<" and not any(v < d_iso for v in vals)):
                        ok_db = False
            if ok_db:
                filtered_rows.append(r)

        if date_bounds and not filtered_rows:
            return RelationCheckItem(
                "R2B_zero_child_parent_inclusion",
                "null_exclusion",
                "unknown",
                f"no parent row satisfied explicit date bounds {date_bounds}",
                "none",
                "n/a",
                "n/a",
                reason="precondition_date_bound_unmatched",
            )
        pool = filtered_rows or rows
        non_date_lits = [l for l in literals if not any(l == db_iso for _, db_iso in date_bounds)]
        best_row = list(pool[0])
        best_sc = -1
        for r in pool:
            r_str = " ".join(str(x) for x in r if x is not None).lower()
            sc = sum(1 for lit in non_date_lits if lit.lower() in r_str)
            if sc > best_sc:
                best_sc = sc
                best_row = list(r)
        if non_date_lits and best_sc == 0:
            return RelationCheckItem(
                "R2B_zero_child_parent_inclusion",
                "null_exclusion",
                "unknown",
                f"no parent row satisfied extracted literals {non_date_lits}",
                "none",
                "n/a",
                "n/a",
                reason="precondition_literal_unmatched",
            )

        idx_map = {c.name: i for i, c in enumerate(parent_tbl.columns)}
        for pkc in parent_tbl.pk_columns:
            best_row[idx_map[pkc]] = _next_pk_value(clone, parent_tbl, pkc, best_row[idx_map[pkc]], 9)
        for uc in parent_tbl.unique_sets:
            for c in uc:
                if c not in parent_tbl.pk_columns:
                    best_row[idx_map[c]] = _next_pk_value(clone, parent_tbl, c, best_row[idx_map[c]], 9)
        cols_sql = ", ".join(_q_ident(c.name) for c in parent_tbl.columns)
        qs = ", ".join("?" for _ in parent_tbl.columns)
        try:
            clone.execute(f"INSERT INTO {_q_ident(parent_tbl.name)} ({cols_sql}) VALUES ({qs})", best_row)
        except sqlite3.Error as exc:
            return RelationCheckItem(
                "R2B_zero_child_parent_inclusion",
                "null_exclusion",
                "unknown",
                f"parent insert rejected by constraints: {exc}",
                "none",
                "n/a",
                "n/a",
                reason="schema_constraint_blocked_parent_insert",
            )
        mut_desc = f"inserted new `{parent_tbl.name}` parent matching literals={literals} with 0 child rows"
        res1 = execute_sql_on_connection(clone, sql)
    finally:
        clone.close()

    scalar1 = _extract_scalar_number(res1)
    if scalar1 is None:
        return RelationCheckItem(
            "R2B_zero_child_parent_inclusion",
            "null_exclusion",
            "unknown",
            f"unmatched parent inclusion on {parent_tbl.name}",
            mut_desc,
            "strictly increases",
            "non_scalar_after",
            reason="non_scalar_after",
        )

    is_pct = bool(re.search(r"\b(?:percentage|percent|ratio|proportion|share)\b", text, re.IGNORECASE))
    if is_pct:
        if 0.0 <= scalar0 < 100.0 and scalar1 <= scalar0:
            return RelationCheckItem(
                "R2B_zero_child_parent_inclusion",
                "null_exclusion",
                "violated",
                f"unmatched parent share on `{parent_tbl.name}`",
                mut_desc,
                "percentage strictly increases (> before)",
                f"{scalar0} -> {scalar1}",
                witness={"parent": parent_tbl.name, "before": scalar0, "after": scalar1},
                reason="zero_child_parent_dropped_in_share",
            )
        return RelationCheckItem(
            "R2B_zero_child_parent_inclusion",
            "null_exclusion",
            "consistent",
            f"unmatched parent share on `{parent_tbl.name}`",
            mut_desc,
            "percentage increases",
            f"{scalar0} -> {scalar1}",
            reason="share_increased",
        )

    # Pure count of zero-child / non-violating parents must increase by +1 (unless literal filters excluded template)
    if scalar1 <= scalar0:
        return RelationCheckItem(
            "R2B_zero_child_parent_inclusion",
            "null_exclusion",
            "violated",
            f"unmatched parent inclusion count on `{parent_tbl.name}`",
            mut_desc,
            "count increases by +1",
            f"{scalar0} -> {scalar1}",
            witness={"parent": parent_tbl.name, "before": scalar0, "after": scalar1},
            reason="zero_child_parent_dropped",
        )
    return RelationCheckItem(
        "R2B_zero_child_parent_inclusion",
        "null_exclusion",
        "consistent",
        f"unmatched parent inclusion count on `{parent_tbl.name}`",
        mut_desc,
        "count increases",
        f"{scalar0} -> {scalar1}",
        reason="unmatched_parent_included",
    )


def run_relation_checks(
    db_path: Path,
    *,
    task: PublicTask,
    sql: str,
    orig_res: SqlExecResult | None = None,
    schema_cache: RichSchemaDBCache | None = None,
) -> RelationReport:
    """Run Stage C0 precondition-grounded relation checks and emit tri-state verdict."""
    t0 = monotonic()
    if orig_res is None:
        orig_res = execute_sql_readonly(db_path, sql)
    if not orig_res.ok:
        return RelationReport(
            status="unknown",
            applicable_checks=0,
            violated_checks=(),
            consistent_checks=(),
            unknown_reasons=("sql_execution_failed",),
            items=(),
            elapsed_ms=round((monotonic() - t0) * 1000.0, 2),
        )

    owns = schema_cache is None
    cache = schema_cache or RichSchemaDBCache()
    try:
        schema = cache.get_schema(db_path)
        items = (
            _check_entity_distinctness(task, sql, orig_res, schema, cache, db_path),
            _check_not_in_null_collapse(task, sql, orig_res, schema, cache, db_path),
            _check_zero_child_parent_inclusion(task, sql, orig_res, schema, cache, db_path),
        )
        viol = tuple(it.relation_id for it in items if it.status == "violated")
        cons = tuple(it.relation_id for it in items if it.status == "consistent")
        unk = tuple(f"{it.relation_id}:{it.reason}" for it in items if it.status == "unknown")
        if viol:
            status: VerdictStatus = "violated"
        elif cons:
            status = "consistent"
        else:
            status = "unknown"
        return RelationReport(
            status=status,
            applicable_checks=len(viol) + len(cons),
            violated_checks=viol,
            consistent_checks=cons,
            unknown_reasons=unk,
            items=items,
            elapsed_ms=round((monotonic() - t0) * 1000.0, 2),
        )
    finally:
        if owns:
            cache.close()
