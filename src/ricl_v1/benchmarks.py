"""BIRD Mini-Dev SQLite benchmark preparation, physical split isolation, and schema rendering."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import sqlite3
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DEFAULT_SELECTED_DBS: tuple[str, ...] = (
    "california_schools",
    "formula_1",
    "student_club",
    "superhero",
    "thrombosis_prediction",
    "toxicology",
)


@dataclass(frozen=True)
class PublicTask:
    """Public task view exposed to online agents (strictly excludes gold_sql)."""

    task_id: str
    question_id: int
    db_id: str
    question: str
    evidence: str
    difficulty: str
    db_path: str
    schema_prompt: str


@dataclass(frozen=True)
class GoldRecord:
    """Restricted gold SQL record stored separately from PublicTask."""

    task_id: str
    question_id: int
    db_id: str
    gold_sql: str
    difficulty: str


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _load_column_descriptions(db_dir: Path) -> dict[tuple[str, str], str]:
    """Read BIRD database_description/*.csv mapping (table_lower, col_lower) -> concise description."""
    desc_dir = db_dir / "database_description"
    mapping: dict[tuple[str, str], str] = {}
    if not desc_dir.is_dir():
        return mapping
    for csv_path in sorted(desc_dir.glob("*.csv")):
        table_name = csv_path.stem.strip().lower()
        try:
            text = csv_path.read_text(encoding="utf-8-sig", errors="replace")
            reader = csv.DictReader(text.splitlines())
            for row in reader:
                orig_col = (row.get("original_column_name") or "").strip().lower()
                col_desc = (row.get("column_description") or "").strip()
                val_desc = (row.get("value_description") or "").strip()
                if not orig_col:
                    continue
                parts: list[str] = []
                if col_desc and col_desc.lower() != orig_col:
                    parts.append(col_desc[:100])
                if val_desc and val_desc.lower() not in {"not useful", "none", ""}:
                    parts.append(val_desc.replace("\n", " ")[:100])
                if parts:
                    mapping[(table_name, orig_col)] = " | ".join(parts)
        except OSError:
            continue
    return mapping


def render_sqlite_schema(db_dir: Path, db_id: str) -> str:
    """Render concise, deterministic SQLite schema with PK/FK, descriptions, and sample values."""
    db_path = db_dir / f"{db_id}.sqlite"
    if not db_path.is_file():
        raise FileNotFoundError(f"SQLite DB not found: {db_path}")

    desc_map = _load_column_descriptions(db_dir)
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        lines: list[str] = [f"Database: {db_id}"]
        for table in tables:
            cols = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
            fks = conn.execute(f'PRAGMA foreign_key_list("{table}")').fetchall()
            row_cnt_row = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()
            row_cnt = row_cnt_row[0] if row_cnt_row else 0
            lines.append(f"\nTable `{table}` ({row_cnt} rows):")
            for _, col_name, col_type, notnull, _, pk in cols:
                col_type_str = col_type or "TEXT"
                flags: list[str] = []
                if pk:
                    flags.append("PK")
                if notnull:
                    flags.append("NOT NULL")
                flag_str = f" [{', '.join(flags)}]" if flags else ""
                samples: list[str] = []
                try:
                    sample_rows = conn.execute(
                        f'SELECT DISTINCT "{col_name}" FROM "{table}" WHERE "{col_name}" IS NOT NULL LIMIT 3'
                    ).fetchall()
                    for (v,) in sample_rows:
                        sv = repr(v)
                        if len(sv) > 36:
                            sv = sv[:33] + "...'"
                        samples.append(sv)
                except sqlite3.Error:
                    samples = []
                desc = desc_map.get((table.lower(), col_name.lower()), "")
                extra: list[str] = []
                if samples:
                    extra.append(f"examples={', '.join(samples)}")
                if desc:
                    extra.append(f"desc={desc}")
                extra_str = f" -- {'; '.join(extra)}" if extra else ""
                lines.append(f"  - `{col_name}` ({col_type_str}){flag_str}{extra_str}")
            if fks:
                fk_strs = [f"`{table}`.`{fk[3]}` -> `{fk[2]}`.`{fk[4]}`" for fk in fks]
                lines.append("  Foreign Keys: " + "; ".join(fk_strs))
        return "\n".join(lines)
    finally:
        conn.close()


def _stratified_sample_from_db(
    items: list[dict[str, Any]],
    k: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Sample k items deterministically from a single DB, preserving difficulty proportions."""
    if len(items) < k:
        raise ValueError(f"DB has only {len(items)} items, fewer than requested {k}")
    by_diff: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in sorted(items, key=lambda r: int(r["question_id"])):
        by_diff[str(it.get("difficulty") or "unknown")].append(it)
    for bucket in by_diff.values():
        rng.shuffle(bucket)

    selected: list[dict[str, Any]] = []
    # Proportional allocation across difficulties
    total = len(items)
    remainders: list[tuple[float, str]] = []
    for diff, bucket in sorted(by_diff.items()):
        exact = k * len(bucket) / total
        take = min(len(bucket), int(exact))
        selected.extend(bucket[:take])
        by_diff[diff] = bucket[take:]
        remainders.append((exact - take, diff))

    remainders.sort(reverse=True)
    while len(selected) < k:
        progressed = False
        for _, diff in remainders:
            if len(selected) >= k:
                break
            if by_diff[diff]:
                selected.append(by_diff[diff].pop(0))
                progressed = True
        if not progressed:
            break
    return selected


def prepare_bird_dev_stream(
    *,
    bird_root: Path,
    out_dir: Path,
    source_json_rel: str = "mini_dev_sqlite.json",
    selected_dbs: tuple[str, ...] = DEFAULT_SELECTED_DBS,
    per_db_count: int = 20,
    seed: int = 42,
    alt_seed: int = 2026,
) -> dict[str, Any]:
    """Create and freeze Dev-Stream-120 and physically isolated heldout_track2_380."""
    source_path = bird_root / source_json_rel
    if not source_path.is_file():
        raise FileNotFoundError(f"Missing BIRD source JSON: {source_path}")
    db_root = bird_root / "minidev" / "MINIDEV" / "dev_databases"
    if not db_root.is_dir():
        raise FileNotFoundError(f"Missing BIRD SQLite dev_databases directory: {db_root}")

    rows = json.loads(source_path.read_text(encoding="utf-8"))
    if len(rows) != 500:
        raise ValueError(f"Expected 500 BIRD Mini-Dev SQLite items, got {len(rows)}")

    by_db: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_db[str(row["db_id"])].append(row)

    rng = random.Random(seed)
    dev_rows: list[dict[str, Any]] = []
    for db_id in selected_dbs:
        chosen = _stratified_sample_from_db(by_db[db_id], per_db_count, rng)
        dev_rows.extend(chosen)

    dev_qids = {int(r["question_id"]) for r in dev_rows}
    heldout_rows = [r for r in rows if int(r["question_id"]) not in dev_qids]
    if len(dev_rows) + len(heldout_rows) != len(rows):
        raise AssertionError("Dev + Heldout partition mismatch")
    if len(dev_qids) != len(selected_dbs) * per_db_count:
        raise AssertionError("Duplicate question_id in Dev-Stream")

    # Interleave across DBs deterministically so the stream constantly tests cross-domain transfer.
    by_dev_db: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in dev_rows:
        by_dev_db[str(r["db_id"])].append(r)
    for bucket in by_dev_db.values():
        rng.shuffle(bucket)

    ordered_dev: list[dict[str, Any]] = []
    db_cycle = list(selected_dbs)
    for round_idx in range(per_db_count):
        round_dbs = list(db_cycle)
        rng.shuffle(round_dbs)
        for db_id in round_dbs:
            ordered_dev.append(by_dev_db[db_id][round_idx])

    alt_rng = random.Random(alt_seed)
    alt_order_ids = [f"bird_{int(r['question_id']):04d}" for r in ordered_dev]
    alt_rng.shuffle(alt_order_ids)

    # Pre-render schema prompts per selected DB
    schemas = {db_id: render_sqlite_schema(db_root / db_id, db_id) for db_id in selected_dbs}

    public_tasks: list[dict[str, Any]] = []
    gold_records: dict[str, dict[str, Any]] = {}
    for r in ordered_dev:
        qid = int(r["question_id"])
        tid = f"bird_{qid:04d}"
        db_id = str(r["db_id"])
        db_file = (db_root / db_id / f"{db_id}.sqlite").resolve()
        public_tasks.append(
            asdict(
                PublicTask(
                    task_id=tid,
                    question_id=qid,
                    db_id=db_id,
                    question=str(r["question"]),
                    evidence=str(r.get("evidence") or ""),
                    difficulty=str(r.get("difficulty") or "unknown"),
                    db_path=str(db_file),
                    schema_prompt=schemas[db_id],
                )
            )
        )
        gold_records[tid] = asdict(
            GoldRecord(
                task_id=tid,
                question_id=qid,
                db_id=db_id,
                gold_sql=str(r["SQL"]),
                difficulty=str(r.get("difficulty") or "unknown"),
            )
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    pub_path = out_dir / "dev_stream_120_public.json"
    gold_path = out_dir / "dev_stream_120_gold.json"
    alt_path = out_dir / "dev_stream_120_order_alt.json"
    heldout_path = out_dir / "heldout_track2_380.json"
    manifest_path = out_dir / "split_manifest.json"

    pub_path.write_text(json.dumps(public_tasks, ensure_ascii=False, indent=2), encoding="utf-8")
    gold_path.write_text(json.dumps(gold_records, ensure_ascii=False, indent=2), encoding="utf-8")
    alt_path.write_text(json.dumps(alt_order_ids, ensure_ascii=False, indent=2), encoding="utf-8")
    heldout_path.write_text(json.dumps(heldout_rows, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest = {
        "benchmark": "birdsql/bird_mini_dev",
        "source_json": str(source_path),
        "source_sha256": _sha256_file(source_path),
        "selected_dbs": list(selected_dbs),
        "per_db_count": per_db_count,
        "dev_count": len(public_tasks),
        "heldout_count": len(heldout_rows),
        "primary_seed": seed,
        "alt_seed": alt_seed,
        "public_sha256": _sha256_file(pub_path),
        "gold_sha256": _sha256_file(gold_path),
        "heldout_sha256": _sha256_file(heldout_path),
        "dev_question_ids": sorted(dev_qids),
        "heldout_question_ids": sorted(int(r["question_id"]) for r in heldout_rows),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def load_public_stream(
    split_dir: Path,
    *,
    alt_order: bool = False,
) -> list[PublicTask]:
    """Load frozen Dev-Stream-120 PublicTasks (strictly zero gold SQL)."""
    rows = json.loads((split_dir / "dev_stream_120_public.json").read_text(encoding="utf-8"))
    tasks = [PublicTask(**r) for r in rows]
    if alt_order:
        order = json.loads((split_dir / "dev_stream_120_order_alt.json").read_text(encoding="utf-8"))
        by_id = {t.task_id: t for t in tasks}
        tasks = [by_id[tid] for tid in order]
    return tasks


def load_gold_records(split_dir: Path) -> dict[str, GoldRecord]:
    """Load restricted gold SQL records for offline scoring or Oracle-Upper-Bound only."""
    raw = json.loads((split_dir / "dev_stream_120_gold.json").read_text(encoding="utf-8"))
    return {tid: GoldRecord(**rec) for tid, rec in raw.items()}
