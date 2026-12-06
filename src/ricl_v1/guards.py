"""MS4: BASM Soft-Prose Boundary vs Pre-Prompt Executable Causal Guards (Prompt Anchoring)."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .benchmarks import PublicTask
from .prompts import build_solver_prompt
from .providers import LLMClient
from .skill_bank import Skill
from .sql_sandbox import evaluate_execution_match, execute_sql_readonly, extract_sql

# Deterministic pre-prompt feature extractors (evaluated on task + schema BEFORE building prompt)
FeatureFn = Callable[[PublicTask, dict[str, Any]], bool]


def extract_pre_prompt_features(task: PublicTask, schema_meta: dict[str, Any]) -> dict[str, bool]:
    """Extract deterministic schema & question features before prompt construction (zero gold leakage)."""
    q = task.question.lower()
    ev = task.evidence.lower()
    combined = f"{q} {ev}"
    return {
        "asks_ratio_or_rate": any(w in combined for w in ("ratio", "rate", "percentage", "percent", "share", "proportion")),
        "asks_count": any(w in q for w in ("how many", "number of", "count of", "total number")),
        "asks_distinct": any(w in combined for w in ("distinct", "unique", "different")),
        "asks_average": any(w in combined for w in ("average", "mean", "avg")),
        "asks_extremum": any(w in q for w in ("highest", "lowest", "most", "least", "maximum", "minimum", "top ", "oldest", "youngest")),
        "has_negation_or_excl": any(w in combined for w in ("not ", "never", "without", "except", "exclude", "neither", "no ")),
        "has_temporal": bool(re.search(r"\b(year|month|date|day|between|19\d\d|20\d\d|september|october|january)\b", combined)),
        "has_threshold": any(w in combined for w in ("above", "below", "at least", "more than", "less than", "greater than", "exceed")),
        "multi_table_db": int(schema_meta.get("table_count", 1)) >= 4,
        "has_nullable_cols": bool(schema_meta.get("has_nullable_cols", False)),
        "has_evidence": bool(task.evidence.strip()),
    }


def inspect_db_meta(db_path: Path) -> dict[str, Any]:
    """Read lightweight structural metadata for a SQLite database (cached per DB)."""
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        tables = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        ]
        has_nullable = False
        for t in tables:
            for _, _, _, notnull, _, pk in conn.execute(f'PRAGMA table_info("{t}")').fetchall():
                if not notnull and not pk:
                    has_nullable = True
                    break
        return {"table_count": len(tables), "has_nullable_cols": has_nullable, "tables": tables}
    finally:
        conn.close()


@dataclass(frozen=True)
class GuardSpec:
    """Isomorphic counterfactual applicability boundary expressed both as prose (Arm B) and predicate (Arm C)."""

    skill_id: str
    required_db_id: str | None
    include_features: tuple[str, ...]
    exclude_features: tuple[str, ...]
    soft_prose_boundary: str

    def evaluate(self, task: PublicTask, schema_meta: dict[str, Any]) -> bool:
        """Executable Pre-Prompt Guard evaluated strictly BEFORE constructing the prompt."""
        if self.required_db_id is not None and task.db_id != self.required_db_id:
            return False
        feats = extract_pre_prompt_features(task, schema_meta)
        for req_f in self.include_features:
            if not feats.get(req_f, False):
                return False
        for exc_f in self.exclude_features:
            if feats.get(exc_f, False):
                return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_FEATURE_PROSE: dict[str, str] = {
    "asks_ratio_or_rate": "the question asks for a ratio, rate, percentage, or proportion",
    "asks_count": "the question asks to count entities ('how many' / 'number of')",
    "asks_distinct": "the question asks for distinct/unique entities",
    "asks_average": "the question asks for an average/mean",
    "asks_extremum": "the question asks for a top/highest/lowest/maximum/minimum extremum",
    "has_negation_or_excl": "the question involves negation or exclusion ('not', 'without', 'except')",
    "has_temporal": "the question contains a date/year/month temporal constraint",
    "has_threshold": "the question contains numeric threshold comparisons ('above', 'below', 'at least')",
    "multi_table_db": "the database has >= 4 relational tables",
    "has_nullable_cols": "the schema contains nullable non-key columns",
    "has_evidence": "domain formula evidence is provided",
}


def synthesize_leave_one_out_guard(
    skill: Skill,
    *,
    train_pos_tasks: list[PublicTask],
    train_neg_tasks: list[PublicTask],
    db_meta_cache: dict[str, dict[str, Any]],
) -> GuardSpec:
    """Learn an isomorphic applicability + exclusion GuardSpec from held-out (non-target) contrast pairs."""
    # Domain restriction check: if positives belong primarily to one DB while negatives span other DBs
    pos_dbs = {t.db_id for t in train_pos_tasks}
    neg_dbs = {t.db_id for t in train_neg_tasks}
    req_db: str | None = None
    if len(pos_dbs) == 1 and len(neg_dbs - pos_dbs) > 0:
        req_db = next(iter(pos_dbs))
    elif skill.domain_scope != "general" and skill.domain_scope in pos_dbs and any(d != skill.domain_scope for d in neg_dbs):
        req_db = skill.domain_scope

    pos_feats = [extract_pre_prompt_features(t, db_meta_cache[t.db_id]) for t in train_pos_tasks]
    neg_feats = [extract_pre_prompt_features(t, db_meta_cache[t.db_id]) for t in train_neg_tasks]

    # Score candidate 1-feature include/exclude guards maximizing (retained W->R - leaked R->W)
    all_feat_names = list(_FEATURE_PROSE.keys())
    best_score = -1e9
    best_inc: tuple[str, ...] = ()
    best_exc: tuple[str, ...] = ()

    def _eval_cand(inc: tuple[str, ...], exc: tuple[str, ...]) -> tuple[float, int, int]:
        pos_pass = 0
        for t, f in zip(train_pos_tasks, pos_feats, strict=True):
            if req_db is not None and t.db_id != req_db:
                continue
            if all(f.get(k, False) for k in inc) and not any(f.get(k, False) for k in exc):
                pos_pass += 1
        neg_pass = 0
        for t, f in zip(train_neg_tasks, neg_feats, strict=True):
            if req_db is not None and t.db_id != req_db:
                continue
            if all(f.get(k, False) for k in inc) and not any(f.get(k, False) for k in exc):
                neg_pass += 1
        pos_rate = pos_pass / max(1, len(train_pos_tasks))
        neg_rate = neg_pass / max(1, len(train_neg_tasks))
        # Strongly reward keeping W->R while cutting R->W
        utility = 1.2 * pos_rate - 1.5 * neg_rate
        return utility, pos_pass, neg_pass

    # Baseline (domain check only)
    u0, p0, _n0 = _eval_cand((), ())
    best_score = u0

    # Try single include and single exclude and pairs
    candidates: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    for fname in all_feat_names:
        candidates.append(((fname,), ()))
        candidates.append(((), (fname,)))
    for f1 in all_feat_names:
        for f2 in all_feat_names:
            if f1 != f2:
                candidates.append(((f1,), (f2,)))

    for inc, exc in candidates:
        u, p_pass, _n_pass = _eval_cand(inc, exc)
        # Require retaining majority of positives when available
        if len(train_pos_tasks) > 0 and p_pass == 0 and p0 > 0:
            continue
        if u > best_score + 0.05:
            best_score = u
            best_inc = inc
            best_exc = exc

    # Build crisp isomorphic soft-prose boundary for Arm B (BASM-style)
    inc_clauses: list[str] = []
    if req_db is not None:
        inc_clauses.append(f"the target database is `{req_db}`")
    for f in best_inc:
        inc_clauses.append(_FEATURE_PROSE[f])

    exc_clauses: list[str] = []
    if req_db is not None:
        exc_clauses.append(f"the target database is NOT `{req_db}`")
    for f in best_exc:
        exc_clauses.append(_FEATURE_PROSE[f])
    if not inc_clauses and not exc_clauses:
        exc_clauses.append("the schema or question semantics do not strictly require this rule's pattern")

    inc_text = " AND ".join(inc_clauses) if inc_clauses else "the question closely matches the trigger"
    exc_text = " OR ".join(exc_clauses) if exc_clauses else "the trigger conditions are absent"
    prose = (
        f"ONLY apply this skill when {inc_text}. "
        f"DO NOT apply or rely on this skill if {exc_text}; if excluded, ignore its examples completely and write standard SQL from scratch."
    )

    return GuardSpec(
        skill_id=skill.skill_id,
        required_db_id=req_db,
        include_features=best_inc,
        exclude_features=best_exc,
        soft_prose_boundary=prose,
    )


def run_ms4_study(
    *,
    client: LLMClient,
    tasks_by_id: dict[str, PublicTask],
    gold_by_id: dict[str, str],
    skills_by_id: dict[str, Skill],
    pos_pairs: list[tuple[str, str]],  # (task_id, skill_id) where do(S=1) achieved W->R
    neg_pairs: list[tuple[str, str]],  # (task_id, skill_id) where do(S=1) caused R->W
    out_dir: Path,
    resume: bool = True,
    max_workers: int = 3,
    guard_regime: str = "oracle_labelled_guard",  # "oracle_labelled_guard" | "no_gold_guard"
) -> dict[str, Any]:
    """Run controlled A/B/C comparison (Raw Skill vs BASM Soft-Prose vs Pre-Prompt Executable Guard)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "ms4_trace.jsonl"

    db_meta_cache: dict[str, dict[str, Any]] = {}
    for t in tasks_by_id.values():
        if t.db_id not in db_meta_cache:
            db_meta_cache[t.db_id] = inspect_db_meta(Path(t.db_path))

    pos_by_skill: dict[str, list[str]] = {}
    neg_by_skill: dict[str, list[str]] = {}
    for tid, sid in pos_pairs:
        pos_by_skill.setdefault(sid, []).append(tid)
    for tid, sid in neg_pairs:
        neg_by_skill.setdefault(sid, []).append(tid)

    all_eval_items = [("neg_r2w", tid, sid) for tid, sid in neg_pairs] + [
        ("pos_w2r", tid, sid) for tid, sid in pos_pairs
    ]

    done: dict[tuple[str, str, str], dict[str, Any]] = {}
    if resume and trace_path.is_file():
        for line in trace_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            done[(rec["pair_type"], rec["task_id"], rec["skill_id"])] = rec

    cache_lock = threading.Lock()
    write_lock = threading.Lock()
    gold_cache: dict[str, Any] = {}

    def _gold_exec(tid: str) -> Any:
        with cache_lock:
            cached = gold_cache.get(tid)
        if cached is None:
            t = tasks_by_id[tid]
            res = execute_sql_readonly(Path(t.db_path), gold_by_id[tid])
            with cache_lock:
                gold_cache[tid] = res
            return res
        return cached

    def _eval_ms4_item(pair_type: str, tid: str, sid: str) -> dict[str, Any]:
        task = tasks_by_id[tid]
        skill = skills_by_id[sid]
        gold_res = _gold_exec(tid)

        train_pos = [tasks_by_id[x] for x in pos_by_skill.get(sid, []) if x != tid]
        train_neg = [tasks_by_id[x] for x in neg_by_skill.get(sid, []) if x != tid]
        if not train_pos:
            train_pos = [tasks_by_id[x] for x, _ in pos_pairs if x != tid][:10]
        if not train_neg:
            train_neg = [tasks_by_id[x] for x, _ in neg_pairs if x != tid][:10]

        guard = synthesize_leave_one_out_guard(
            skill,
            train_pos_tasks=train_pos,
            train_neg_tasks=train_neg,
            db_meta_cache=db_meta_cache,
        )

        zs_prompt = build_solver_prompt(task, skills=None)
        zs_reply = client.complete(
            zs_prompt,
            max_tokens=4096,
            temperature=0.0,
            stage="ms4",
            arm="zero_shot_ref",
            engine="guard_eval",
            task_id=tid,
            role="solver",
        )
        zs_exec = execute_sql_readonly(Path(task.db_path), extract_sql(zs_reply.text))
        zs_y = 1 if evaluate_execution_match(zs_exec, gold_res) else 0

        arm_a_prompt = build_solver_prompt(task, skills=[skill])
        arm_a_reply = client.complete(
            arm_a_prompt,
            max_tokens=4096,
            temperature=0.0,
            stage="ms4",
            arm="arm_a_raw",
            engine="guard_eval",
            task_id=tid,
            role="solver",
        )
        arm_a_exec = execute_sql_readonly(Path(task.db_path), extract_sql(arm_a_reply.text))
        arm_a_y = 1 if evaluate_execution_match(arm_a_exec, gold_res) else 0

        arm_b_prompt = build_solver_prompt(
            task,
            skills=[skill],
            soft_boundaries={skill.skill_id: guard.soft_prose_boundary},
        )
        arm_b_reply = client.complete(
            arm_b_prompt,
            max_tokens=4096,
            temperature=0.0,
            stage="ms4",
            arm="arm_b_basm",
            engine="guard_eval",
            task_id=tid,
            role="solver",
        )
        arm_b_exec = execute_sql_readonly(Path(task.db_path), extract_sql(arm_b_reply.text))
        arm_b_y = 1 if evaluate_execution_match(arm_b_exec, gold_res) else 0

        guard_allow = guard.evaluate(task, db_meta_cache[task.db_id])
        if guard_allow:
            arm_c_y = arm_a_y
            arm_c_v = arm_a_exec.v_exec
            arm_c_in_tokens = arm_a_reply.input_tokens
            arm_c_tot_tokens = arm_a_reply.total_tokens
            arm_c_prompt_len = len(arm_a_prompt)
        else:
            arm_c_y = zs_y
            arm_c_v = zs_exec.v_exec
            arm_c_in_tokens = zs_reply.input_tokens
            arm_c_tot_tokens = zs_reply.total_tokens
            arm_c_prompt_len = len(zs_prompt)

        rec = {
            "pair_type": pair_type,
            "guard_regime": guard_regime,
            "model": client.model,
            "base_url": getattr(client, "base_url", ""),
            "task_id": tid,
            "db_id": task.db_id,
            "skill_id": sid,
            "guard": guard.to_dict(),
            "guard_allow": guard_allow,
            "zs_y": zs_y,
            "zs_v": zs_exec.v_exec,
            "zs_exec_ok": int(zs_exec.ok),
            "zs_non_empty": int(zs_exec.non_empty),
            "arm_a_y": arm_a_y,
            "arm_a_v": arm_a_exec.v_exec,
            "arm_a_exec_ok": int(arm_a_exec.ok),
            "arm_a_non_empty": int(arm_a_exec.non_empty),
            "arm_b_y": arm_b_y,
            "arm_b_v": arm_b_exec.v_exec,
            "arm_b_exec_ok": int(arm_b_exec.ok),
            "arm_b_non_empty": int(arm_b_exec.non_empty),
            "arm_c_y": arm_c_y,
            "arm_c_v": arm_c_v,
            "arm_a_prompt_tokens": arm_a_reply.input_tokens,
            "arm_b_prompt_tokens": arm_b_reply.input_tokens,
            "arm_c_prompt_tokens": arm_c_in_tokens,
            "arm_b_prompt_chars": len(arm_b_prompt),
            "arm_c_prompt_chars": arm_c_prompt_len,
            "arm_a_total_tokens": arm_a_reply.total_tokens,
            "arm_b_total_tokens": arm_b_reply.total_tokens,
            "arm_c_total_tokens": arm_c_tot_tokens,
        }
        with write_lock, trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    records: list[dict[str, Any]] = list(done.values())
    todo = [item for item in all_eval_items if item not in done]
    if max_workers <= 1 or len(todo) <= 1:
        for pt, tid, sid in todo:
            records.append(_eval_ms4_item(pt, tid, sid))
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_eval_ms4_item, pt, tid, sid) for pt, tid, sid in todo]
            for fut in as_completed(futs):
                records.append(fut.result())

    return {"records_count": len(records), "trace_path": str(trace_path)}
