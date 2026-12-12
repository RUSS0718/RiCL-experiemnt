"""Zero-API historical artifact audit and unified multi-sample cohort loader."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .grading import is_answer_correct

REPO_ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
DATA_DIR = REPO_ROOT / "data"


@dataclass(frozen=True)
class RouteRecord:
    """One sampled reasoning trajectory within a multi-sample problem run."""

    route_id: str
    extracted_answer: str | None
    correct: bool
    truncated_length: bool
    no_answer: bool
    censored: bool
    total_tokens: int
    stop_reason: str
    call1_finish_reason: str
    verbal_confidence: float | None = None
    verifier_score: float | None = None


@dataclass(frozen=True)
class CohortProblem:
    """One problem with K sampled trajectories for MS1 censoring & risk analysis."""

    cohort: str
    model_family: str
    dataset: str
    problem_id: str
    question_group_id: str
    difficulty_tag: str
    difficulty_num: float | None
    reference_answer: str
    routes: list[RouteRecord]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _parse_difficulty_num(tag: str | None, source: str) -> float | None:
    if tag and tag.startswith("diff_"):
        try:
            return float(tag.split("_", 1)[1])
        except ValueError:
            pass
    if "beyondaime" in source.lower():
        return 8.5
    if "aime" in source.lower():
        return 6.5
    if "math500" in source.lower():
        return 4.0
    return None


def _load_problem_metadata() -> dict[str, dict[str, Any]]:
    """Load merged answer keys and difficulty tags from data/ directories."""
    meta: dict[str, dict[str, Any]] = {}
    for folder in (
        DATA_DIR / "track3-hard310",
        DATA_DIR / "track2-frozen200",
        REPO_ROOT / "results" / "track2-frozen200" / "dataset",
        DATA_DIR / "track3-pilot50-hard",
        DATA_DIR / "track3-pilot80",
    ):
        if not folder.exists():
            continue
        for row in _load_jsonl(folder / "problems.jsonl"):
            pid = str(row["problem_id"])
            entry = meta.setdefault(pid, {})
            entry.setdefault("source", str(row.get("source", "")))
            entry.setdefault("question_group_id", str(row.get("question_group_id", pid)))
            if row.get("difficulty_tag"):
                entry["difficulty_tag"] = str(row["difficulty_tag"])
        for row in _load_jsonl(folder / "answer_key.jsonl"):
            pid = str(row["problem_id"])
            entry = meta.setdefault(pid, {})
            entry["reference_answer"] = str(row["reference_answer"])
            if row.get("question_group_id"):
                entry["question_group_id"] = str(row["question_group_id"])
            if row.get("source") and not entry.get("source"):
                entry["source"] = str(row["source"])
    return meta


def _parse_trace_call1(trace_path: Path) -> tuple[str, int | None]:
    """Return (call1_finish_reason, call1_tokens) from trace.jsonl."""
    if not trace_path.exists():
        return "unknown", None
    try:
        for line in trace_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ev = json.loads(line)
            if ev.get("event") == "request_finished" and ev.get("call") == 1:
                fr = str(ev.get("finish_reason") or "unknown")
                tok = ev.get("known_total_tokens")
                return fr, int(tok) if isinstance(tok, int) else None
    except Exception:
        pass
    return "unknown", None


def _load_runs_cohort(
    *,
    cohort_name: str,
    model_family: str,
    dataset_name: str,
    runs_dir: Path,
    meta: dict[str, dict[str, Any]],
) -> list[CohortProblem]:
    problems: list[CohortProblem] = []
    if not runs_dir.exists():
        return problems
    for pdir in sorted(d for d in runs_dir.iterdir() if d.is_dir()):
        pid = pdir.name
        info = meta.get(pid)
        if not info or "reference_answer" not in info:
            continue
        ref = info["reference_answer"]
        src = info.get("source", "")
        diff_tag = info.get("difficulty_tag", "unknown")
        diff_num = _parse_difficulty_num(diff_tag, src or pid)
        qgid = info.get("question_group_id", pid)

        rdirs = sorted(
            (d for d in pdir.iterdir() if d.is_dir() and d.name.startswith("r")),
            key=lambda d: (len(d.name), d.name),
        )
        routes: list[RouteRecord] = []
        for rd in rdirs:
            rj_path = rd / "run.json"
            if not rj_path.exists():
                continue
            obj = json.loads(rj_path.read_text(encoding="utf-8"))
            ans = obj.get("final_answer")
            ans_str = str(ans).strip() if isinstance(ans, str) and ans.strip() else None
            stop_reason = str(obj.get("stop_reason") or "unknown")
            status = str(obj.get("status") or "unknown")
            call1_fr, call1_tok = _parse_trace_call1(rd / "trace.jsonl")
            tot_tok = obj.get("known_total_tokens")
            if not isinstance(tot_tok, int) or tot_tok <= 0:
                raw_t = obj.get("total_tokens")
                tot_tok = int(raw_t) if isinstance(raw_t, int) else (call1_tok or 0)

            sr_low = stop_reason.lower()
            trunc_len = (
                call1_fr == "length"
                or "trunc" in sr_low
                or "token_limit" in sr_low
                or "empty_content" in sr_low
                or "exceeded" in sr_low
                or status == "failed"
            )
            no_ans = ans_str is None
            censored = trunc_len or no_ans
            correct = is_answer_correct(pid, ans_str, ref) if ans_str else False
            routes.append(
                RouteRecord(
                    route_id=rd.name,
                    extracted_answer=ans_str,
                    correct=correct,
                    truncated_length=trunc_len,
                    no_answer=no_ans,
                    censored=censored,
                    total_tokens=int(tot_tok),
                    stop_reason=stop_reason,
                    call1_finish_reason=call1_fr,
                )
            )
        if routes:
            problems.append(
                CohortProblem(
                    cohort=cohort_name,
                    model_family=model_family,
                    dataset=dataset_name,
                    problem_id=pid,
                    question_group_id=qgid,
                    difficulty_tag=diff_tag,
                    difficulty_num=diff_num,
                    reference_answer=ref,
                    routes=routes,
                )
            )
    return problems


def _load_glm53_dev50_sc(meta: dict[str, dict[str, Any]]) -> list[CohortProblem]:
    """Load K=4..6 glm-5.3-flash multi-sample cohort from motivation_v4 (frozen r1/r2 + ms3_b)."""
    f50_path = ARTIFACTS_DIR / "motivation_v4" / "frozen_dev50.jsonl"
    ms3_path = ARTIFACTS_DIR / "motivation_v4" / "ms3_results.jsonl"
    if not f50_path.exists() or not ms3_path.exists():
        return []
    f50 = {r["problem_id"]: r for r in _load_jsonl(f50_path)}
    ms3 = {r["problem_id"]: r for r in _load_jsonl(ms3_path)}
    problems: list[CohortProblem] = []
    for pid, row in f50.items():
        if pid not in ms3:
            continue
        ref = row["reference_answer"]
        diff_tag = row.get("difficulty_tag", "unknown")
        diff_num = _parse_difficulty_num(diff_tag, row.get("source", ""))
        routes: list[RouteRecord] = []
        for k in ("r1", "r2"):
            rk = row[k]
            u = rk.get("usage") or {}
            ans = rk.get("extracted_answer")
            ans_str = str(ans).strip() if isinstance(ans, str) and ans.strip() else None
            fr = str(u.get("finish_reason") or "unknown")
            trunc_len = bool(rk.get("truncated")) or fr == "length"
            no_ans = ans_str is None
            routes.append(
                RouteRecord(
                    route_id=k,
                    extracted_answer=ans_str,
                    correct=is_answer_correct(pid, ans_str, ref) if ans_str else False,
                    truncated_length=trunc_len,
                    no_answer=no_ans,
                    censored=trunc_len or no_ans,
                    total_tokens=int(u.get("total_tokens", 0)),
                    stop_reason="length" if trunc_len else "stop",
                    call1_finish_reason=fr,
                )
            )
        for ev in ms3[pid].get("events_b", []):
            u = ev.get("usage") or {}
            ans = ev.get("answer")
            ans_str = str(ans).strip() if isinstance(ans, str) and ans.strip() else None
            fr = str(u.get("finish_reason") or "unknown")
            trunc_len = fr == "length" or ans_str is None
            no_ans = ans_str is None
            routes.append(
                RouteRecord(
                    route_id=str(ev.get("route", "rx")).lower(),
                    extracted_answer=ans_str,
                    correct=is_answer_correct(pid, ans_str, ref) if ans_str else False,
                    truncated_length=trunc_len,
                    no_answer=no_ans,
                    censored=trunc_len or no_ans,
                    total_tokens=int(ev.get("tokens", 0)),
                    stop_reason=fr,
                    call1_finish_reason=fr,
                )
            )
        problems.append(
            CohortProblem(
                cohort="glm53_dev50_sc",
                model_family="GLM-5.3-Flash",
                dataset="pilot50_80_dev50",
                problem_id=pid,
                question_group_id=row.get("question_group_id", pid),
                difficulty_tag=diff_tag,
                difficulty_num=diff_num,
                reference_answer=ref,
                routes=routes,
            )
        )
    return problems


def _safe_int(val: Any, default: int = 0) -> int:
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    if isinstance(val, str) and val.strip().isdigit():
        return int(val.strip())
    return default


def _load_pilot30_b1_cohort(
    *,
    cohort_name: str,
    model_family: str,
    b1_dir: Path,
    meta: dict[str, dict[str, Any]],
) -> list[CohortProblem]:
    """Load K=1..6 B1-SC checkpoints from tokenrhythm_pilot30 runs."""
    problems: list[CohortProblem] = []
    if not b1_dir.exists():
        return problems
    for pdir in sorted(d for d in b1_dir.iterdir() if d.is_dir()):
        pid = pdir.name
        info = meta.get(pid)
        rj_path = pdir / "run.json"
        if not info or "reference_answer" not in info or not rj_path.exists():
            continue
        ref = info["reference_answer"]
        obj = json.loads(rj_path.read_text(encoding="utf-8"))
        cps = obj.get("checkpoints") or []
        stop_reason = str(obj.get("stop_reason") or "unknown")
        if not cps:
            routes = [
                RouteRecord(
                    route_id="cp0",
                    extracted_answer=None,
                    correct=False,
                    truncated_length=True,
                    no_answer=True,
                    censored=True,
                    total_tokens=_safe_int(obj.get("total_tokens")),
                    stop_reason=stop_reason,
                    call1_finish_reason="length",
                )
            ]
        else:
            routes = []
            for idx, cp in enumerate(cps):
                ans = cp.get("final_answer")
                ans_str = str(ans).strip() if isinstance(ans, str) and ans.strip() else None
                l2 = str(cp.get("l2") or "")
                trunc_len = ("finalized" in l2) or (idx == len(cps) - 1 and "trunc" in stop_reason.lower())
                no_ans = ans_str is None
                routes.append(
                    RouteRecord(
                        route_id=f"cp{idx}",
                        extracted_answer=ans_str,
                        correct=is_answer_correct(pid, ans_str, ref) if ans_str else False,
                        truncated_length=trunc_len,
                        no_answer=no_ans,
                        censored=trunc_len or no_ans,
                        total_tokens=_safe_int(cp.get("tokens")),
                        stop_reason=stop_reason if idx == len(cps) - 1 else "sample",
                        call1_finish_reason="length" if trunc_len else "stop",
                    )
                )
        problems.append(
            CohortProblem(
                cohort=cohort_name,
                model_family=model_family,
                dataset="pilot30",
                problem_id=pid,
                question_group_id=info.get("question_group_id", pid),
                difficulty_tag=info.get("difficulty_tag", "unknown"),
                difficulty_num=_parse_difficulty_num(info.get("difficulty_tag"), pid),
                reference_answer=ref,
                routes=routes,
            )
        )
    return problems


def load_all_cohorts() -> dict[str, list[CohortProblem]]:
    """Load all reusable multi-sample cohorts from local artifacts."""
    meta = _load_problem_metadata()
    cohorts: dict[str, list[CohortProblem]] = {}
    specs = (
        ("qwen3_14b_hard310_sc", "Qwen3-14B", "track3-hard310", ARTIFACTS_DIR / "t9_frozen310_sprint/p1_qwen3_14b/budget_sc/runs"),
        ("qwen3_14b_frozen200_sc", "Qwen3-14B", "track2-frozen200", ARTIFACTS_DIR / "track2-frozen200/qwen3-14b-b1sc/runs"),
        ("ds_v41_beyondaime100_sc", "DeepSeek-v4.1", "beyondaime100", ARTIFACTS_DIR / "t9_frozen310_sprint/p3_ds_v41_beyondaime100/budget_sc/runs"),
        ("ds_v41_beyondaime100_tir", "DeepSeek-v4.1", "beyondaime100", ARTIFACTS_DIR / "t9_frozen310_sprint/p3_ds_v41_beyondaime100/tir_sc/runs"),
        ("ds_v41_frozen200_sc", "DeepSeek-v4.1", "track2-frozen200", ARTIFACTS_DIR / "track2-frozen200/deepseek-v41-flash-b1sc/runs"),
    )
    for cname, mf, ds, rdir in specs:
        probs = _load_runs_cohort(
            cohort_name=cname, model_family=mf, dataset_name=ds, runs_dir=rdir, meta=meta
        )
        if probs:
            cohorts[cname] = probs

    glm_dev50 = _load_glm53_dev50_sc(meta)
    if glm_dev50:
        cohorts["glm53_dev50_sc"] = glm_dev50

    for cname, mf, sub in (
        ("mimo_pilot30_sc", "MiMo-v2.6-Flash", "mimo-v2_6-flash"),
        ("glm53_pilot30_sc", "GLM-5.3-Flash", "glm-5_3-flash"),
        ("qwen38_flash_pilot30_sc", "Qwen3.8-Flash", "qwen3_8-flash"),
    ):
        probs = _load_pilot30_b1_cohort(
            cohort_name=cname,
            model_family=mf,
            b1_dir=ARTIFACTS_DIR / "tokenrhythm_pilot30" / sub / "runs" / "B1",
            meta=meta,
        )
        if probs:
            cohorts[cname] = probs

    return cohorts


def run_data_audit(out_dir: Path) -> dict[str, Any]:
    """Audit all reusable artifacts and emit DATA_AUDIT.md + data_audit.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cohorts = load_all_cohorts()
    audit_rows: list[dict[str, Any]] = []
    for cname, probs in cohorts.items():
        all_routes = [r for p in probs for r in p.routes]
        n_probs = len(probs)
        n_routes = len(all_routes)
        n_trunc = sum(1 for r in all_routes if r.truncated_length)
        n_no_ans = sum(1 for r in all_routes if r.no_answer)
        n_cens = sum(1 for r in all_routes if r.censored)
        mean_k = n_routes / n_probs if n_probs else 0.0
        has_conf = any(r.verbal_confidence is not None for r in all_routes)
        has_ver = any(r.verifier_score is not None for r in all_routes)
        audit_rows.append(
            {
                "cohort": cname,
                "model_family": probs[0].model_family if probs else "",
                "dataset": probs[0].dataset if probs else "",
                "n_problems": n_probs,
                "n_routes": n_routes,
                "mean_k": round(mean_k, 2),
                "n_truncated_length": n_trunc,
                "trunc_length_rate": round(n_trunc / n_routes, 4) if n_routes else 0.0,
                "n_no_answer": n_no_ans,
                "no_answer_rate": round(n_no_ans / n_routes, 4) if n_routes else 0.0,
                "n_censored": n_cens,
                "censored_rate": round(n_cens / n_routes, 4) if n_routes else 0.0,
                "has_verbal_confidence": has_conf,
                "has_verifier_score": has_ver,
            }
        )

    # Check Issue #50 baseline artifact availability on disk
    baseline_files = {
        "baselines_code_present": sorted(
            p.name for p in (REPO_ROOT / "src/ricl_experiment/baselines").glob("*.py")
        ),
        "cisc_risc_live_outputs_found": any(
            p.is_dir() and any(k in p.name.lower() for k in ("cisc", "risc", "tora", "critic", "overnight"))
            for p in ARTIFACTS_DIR.iterdir()
        ),
    }

    summary = {"cohorts": audit_rows, "baseline_inventory": baseline_files}
    (out_dir / "data_audit.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# Historical Artifact Data Audit (Zero-API)",
        "",
        "| Cohort | Model Family | Dataset | Problems | Routes | Mean K | Length-Truncated | No-Answer | Total Censored | CISC Conf | Verifier |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in audit_rows:
        lines.append(
            f"| `{r['cohort']}` | {r['model_family']} | {r['dataset']} | {r['n_problems']} | {r['n_routes']} | "
            f"{r['mean_k']:.2f} | {r['n_truncated_length']} ({100*r['trunc_length_rate']:.1f}%) | "
            f"{r['n_no_answer']} ({100*r['no_answer_rate']:.1f}%) | "
            f"{r['n_censored']} ({100*r['censored_rate']:.1f}%) | "
            f"{'Yes' if r['has_verbal_confidence'] else 'No'} | "
            f"{'Yes' if r['has_verifier_score'] else 'No'} |"
        )
    lines.extend(
        [
            "",
            "## Inventory Notes",
            f"- Issue #50 baseline source modules on disk: `{baseline_files['baselines_code_present']}`",
            f"- Issue #50 live CISC/RISC/CRITIC/ToRA run outputs in `artifacts/`: `{baseline_files['cisc_risc_live_outputs_found']}` "
            "(not yet written at audit time; therefore MS1 Arms A/C/D/E/F/G run 100% offline across 4 model families, "
            "while Arm B CISC verbalized confidence is explicitly flagged as pending live CISC runs).",
            "",
        ]
    )
    (out_dir / "DATA_AUDIT.md").write_text("\n".join(lines), encoding="utf-8")
    return summary
