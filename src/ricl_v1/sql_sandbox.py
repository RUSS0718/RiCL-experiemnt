"""Read-only SQLite execution sandbox and official unordered execution-match evaluator."""

from __future__ import annotations

import hashlib
import math
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Any

_SQL_FENCE_RE = re.compile(r"```(?:sql|sqlite)?\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)
_SQL_TAG_RE = re.compile(r"<sql>\s*(.*?)\s*</sql>", re.IGNORECASE | re.DOTALL)
_FORBIDDEN_WRITE_RE = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|ATTACH|DETACH|VACUUM|PRAGMA|REINDEX)\b|\bREPLACE\s+INTO\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SqlExecResult:
    """Result of running a SQL query inside the read-only SQLite sandbox.

    Note: ``ok`` captures execution success (no syntax/runtime/timeout error), while
    ``non_empty`` captures whether ``len(columns) > 0 and len(rows) > 0``.
    ``v_exec`` is the strict composite signal ``int(ok and non_empty)`` used as
    single-sided proxy execution feedback; empty-set queries can therefore yield
    ``ok=True, v_exec=0, Y_true=1`` when gold also expects an empty set.
    """

    sql: str
    ok: bool
    v_exec: int
    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]
    preview_rows: tuple[tuple[Any, ...], ...]
    row_count: int
    error: str = ""
    elapsed_ms: float = 0.0
    non_empty: bool = False

    def result_signature(self) -> str:
        """Deterministic unordered multiset hash of the normalized result rows."""
        if not self.ok:
            return f"ERR:{self.error}"
        norm = sorted(_normalize_row(r) for r in self.rows)
        payload = repr(norm).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]


def _strip_sql_literals_and_comments(sql: str) -> str:
    """Remove SQL comments and string literals before read-only keyword checks."""
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            while i < n and sql[i] != "\n":
                i += 1
            out.append(" ")
            continue
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            i += 2
            while i + 1 < n and not (sql[i] == "*" and sql[i + 1] == "/"):
                i += 1
            i += 2
            out.append(" ")
            continue
        if ch in {"'", '"', "`"}:
            quote = ch
            i += 1
            while i < n:
                if sql[i] == quote:
                    if i + 1 < n and sql[i + 1] == quote:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append(" '' ")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def extract_sql(raw_text: str) -> str:
    """Extract the final SQL statement from model output."""
    if not raw_text or not raw_text.strip():
        return ""
    fences = _SQL_FENCE_RE.findall(raw_text)
    if fences:
        cand = fences[-1].strip()
    else:
        tags = _SQL_TAG_RE.findall(raw_text)
        if tags:
            cand = tags[-1].strip()
        else:
            # Find last SELECT or WITH query block.
            matches = list(re.finditer(r"(?is)\b(?:WITH|SELECT)\b", raw_text))
            if not matches:
                return raw_text.strip()
            cand = raw_text[matches[-1].start() :].strip()
    # Keep up to the first complete statement if multiple trailing explanations follow ';'
    cand = cand.strip()
    if cand.endswith(";"):
        cand = cand[:-1].strip()
    return cand


def validate_read_only_sql(sql: str) -> tuple[bool, str | None]:
    """Ensure SQL is a single read-only SELECT/WITH statement."""
    if not sql or not sql.strip():
        return False, "empty SQL query"
    stripped = _strip_sql_literals_and_comments(sql).strip()
    if not stripped:
        return False, "empty SQL query after stripping comments"
    # Reject stacked statements separated by semicolons.
    body = stripped[:-1].strip() if stripped.endswith(";") else stripped
    if ";" in body:
        return False, "multiple SQL statements are not allowed"
    if not re.match(r"^(?:WITH|SELECT)\b", body, re.IGNORECASE):
        return False, "only SELECT or WITH queries are permitted"
    m = _FORBIDDEN_WRITE_RE.search(body)
    if m:
        return False, f"forbidden SQL keyword in read-only sandbox: {m.group(1).upper()}"
    return True, None


def execute_sql_readonly(
    db_path: Path,
    sql: str,
    *,
    timeout_s: float = 5.0,
    max_rows: int = 5000,
) -> SqlExecResult:
    """Execute one SQL query on a read-only SQLite DB with strict wall-clock timeout."""
    clean_sql = sql.strip()
    valid, reason = validate_read_only_sql(clean_sql)
    if not valid:
        return SqlExecResult(
            sql=clean_sql,
            ok=False,
            v_exec=0,
            columns=(),
            rows=(),
            preview_rows=(),
            row_count=0,
            error=reason or "invalid SQL",
            elapsed_ms=0.0,
        )

    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    t0 = monotonic()
    timed_out = False

    def _progress_cb() -> int:
        nonlocal timed_out
        if monotonic() - t0 > timeout_s:
            timed_out = True
            return 1
        return 0

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=timeout_s)
        conn.set_progress_handler(_progress_cb, 10000)
        cur = conn.execute(clean_sql)
        cols = tuple(desc[0] for desc in (cur.description or ()))
        rows_raw = cur.fetchmany(max_rows + 1)
        truncated = len(rows_raw) > max_rows
        rows_kept = rows_raw[:max_rows]
        rows = tuple(tuple(cell for cell in row) for row in rows_kept)
        dt_ms = round((monotonic() - t0) * 1000.0, 2)
        non_empty = len(cols) > 0 and len(rows) > 0
        v_exec = 1 if non_empty else 0
        err_msg = "" if non_empty else "query executed cleanly but returned 0 rows"
        if truncated and non_empty:
            err_msg = ""
        return SqlExecResult(
            sql=clean_sql,
            ok=True,
            v_exec=v_exec,
            columns=cols,
            rows=rows,
            preview_rows=rows[:5],
            row_count=len(rows) if not truncated else max_rows + 1,
            error=err_msg,
            elapsed_ms=dt_ms,
            non_empty=non_empty,
        )
    except sqlite3.Error as exc:
        dt_ms = round((monotonic() - t0) * 1000.0, 2)
        msg = (
            f"query execution timed out after {timeout_s:.1f}s"
            if timed_out
            else f"sqlite3.Error: {exc}"
        )
        return SqlExecResult(
            sql=clean_sql,
            ok=False,
            v_exec=0,
            columns=(),
            rows=(),
            preview_rows=(),
            row_count=0,
            error=msg,
            elapsed_ms=dt_ms,
        )
    finally:
        if conn is not None:
            conn.close()


def execute_sql_on_connection(
    conn: sqlite3.Connection,
    sql: str,
    *,
    timeout_s: float = 3.0,
    max_rows: int = 5000,
) -> SqlExecResult:
    """Execute read-only SQL on an already-open SQLite connection (used for :memory: probes)."""
    clean_sql = sql.strip()
    valid, reason = validate_read_only_sql(clean_sql)
    if not valid:
        return SqlExecResult(
            sql=clean_sql,
            ok=False,
            v_exec=0,
            columns=(),
            rows=(),
            preview_rows=(),
            row_count=0,
            error=reason or "invalid SQL",
            elapsed_ms=0.0,
        )
    t0 = monotonic()
    timed_out = False

    def _progress_cb() -> int:
        nonlocal timed_out
        if monotonic() - t0 > timeout_s:
            timed_out = True
            return 1
        return 0

    try:
        conn.set_progress_handler(_progress_cb, 10000)
        cur = conn.execute(clean_sql)
        cols = tuple(desc[0] for desc in (cur.description or ()))
        rows_raw = cur.fetchmany(max_rows + 1)
        rows_kept = rows_raw[:max_rows]
        rows = tuple(tuple(cell for cell in row) for row in rows_kept)
        dt_ms = round((monotonic() - t0) * 1000.0, 2)
        non_empty = len(cols) > 0 and len(rows) > 0
        return SqlExecResult(
            sql=clean_sql,
            ok=True,
            v_exec=1 if non_empty else 0,
            columns=cols,
            rows=rows,
            preview_rows=rows[:5],
            row_count=len(rows),
            error="" if non_empty else "query returned 0 rows",
            elapsed_ms=dt_ms,
            non_empty=non_empty,
        )
    except sqlite3.Error as exc:
        dt_ms = round((monotonic() - t0) * 1000.0, 2)
        msg = f"query timed out ({timeout_s:.1f}s)" if timed_out else f"sqlite3.Error: {exc}"
        return SqlExecResult(
            sql=clean_sql,
            ok=False,
            v_exec=0,
            columns=(),
            rows=(),
            preview_rows=(),
            row_count=0,
            error=msg,
            elapsed_ms=dt_ms,
        )
    finally:
        conn.set_progress_handler(None, 0)


def _normalize_cell(val: Any) -> tuple[int, Any]:
    """Normalize SQLite scalar values so int/float equivalence and total ordering work cleanly."""
    if val is None:
        return (0, "")
    if isinstance(val, bool):
        return (1, int(val))
    if isinstance(val, (int, float)):
        fval = float(val)
        if math.isnan(fval) or math.isinf(fval):
            return (2, str(val))
        return (1, round(fval, 6))
    if isinstance(val, bytes):
        return (3, val.decode("utf-8", errors="replace").strip())
    s = str(val).strip()
    # Try numeric coercion for stringified numbers only if purely numeric? No, keep str distinct unless float.
    return (3, s)


def _normalize_row(row: tuple[Any, ...]) -> tuple[tuple[int, Any], ...]:
    return tuple(_normalize_cell(cell) for cell in row)


def evaluate_execution_match(
    pred: SqlExecResult,
    gold: SqlExecResult,
    *,
    multiset: bool = True,
) -> bool:
    """Compare predicted vs gold execution results using unordered result-set/multiset match."""
    if not pred.ok or not gold.ok:
        return False
    if len(pred.rows) == 0 and len(gold.rows) == 0:
        return True
    if len(pred.rows) == 0 or len(gold.rows) == 0:
        return False
    if len(pred.columns) != len(gold.columns):
        return False
    pred_norm = [_normalize_row(r) for r in pred.rows]
    gold_norm = [_normalize_row(r) for r in gold.rows]
    if multiset:
        return Counter(pred_norm) == Counter(gold_norm)
    return set(pred_norm) == set(gold_norm)
