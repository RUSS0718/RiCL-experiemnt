"""Collect the eight approved Qwen3.8 Flash canary rollouts and grade them offline."""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from threading import Event
from time import monotonic

from ricl_experiment.baselines.cisc import build_math_cot_prompt
from ricl_experiment.care_study.care_metrics import _precanonicalize_pools
from ricl_experiment.care_study.client_pool import _post_tokenrhythm_messages_sse
from ricl_experiment.care_study.pool_builder import normalize_care_answer
from ricl_experiment.evaluation.answer import answers_equivalent, extract_final_answer
from ricl_experiment.motivation_v4.client import read_env_with_hkcu_fallback
from ricl_experiment.runtime.providers.chat_completions import (
    ProviderHTTPError,
    ProviderOutcomeUnknownError,
    ProviderProtocolError,
    ProviderTimeoutError,
)
from ricl_experiment.runtime.providers.track1 import TOKENRHYTHM_HOST
from run_v06_phase0 import CANARIES, ROOT, classify, read_rows

MODEL = "qwen3.8-flash"
K0 = 4
MAX_TOKENS = 32768
OUT = ROOT / "artifacts/ricl-v06-canaries"


def save(path: Path, data: dict) -> None:
    """Publish a complete JSON file atomically for checkpoint readers."""
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def collect(pid: str, index: int, problem: str, key: str) -> dict:
    """Send exactly one native reasoning request without a retry."""
    started = monotonic()
    row = {"problem_id": pid, "sample_idx": index, "ok": False, "finish_reason": "error"}
    try:
        reply, reasoning = _post_tokenrhythm_messages_sse(
            host=TOKENRHYTHM_HOST,
            model_name=MODEL,
            api_key=key,
            messages=[{"role": "user", "content": build_math_cot_prompt(problem)}],
            max_output_tokens=MAX_TOKENS,
            reasoning_effort="high",
            temperature=0.7,
            top_p=0.95,
            timeout=900,
            socket_timeout_cap=150,
        )
        row.update(
            ok=reply.model == MODEL and reply.finish_reason in ("stop", "length"),
            returned_model=reply.model,
            finish_reason=reply.finish_reason,
            prompt_tokens=reply.input_tokens,
            output_tokens=reply.output_tokens,
            reasoning_tokens=reply.reasoning_tokens,
            extracted_answer=normalize_care_answer(extract_final_answer(reply.text)),
            response_text=reply.text,
            reasoning_text=reasoning,
        )
    except ProviderHTTPError as error:
        row["error"] = f"HTTP_{error.status_code}"
    except (ProviderOutcomeUnknownError, ProviderProtocolError, ProviderTimeoutError) as error:
        row["error"] = type(error).__name__
    row["latency_s"] = round(monotonic() - started, 3)
    save(OUT / f"{pid}-r{index + 1}.json", row)
    return row


def main() -> None:
    """Record the two prespecified prefixes and evaluate control eligibility."""
    path = ROOT / "data/track3-hard310"
    problems = {r["problem_id"]: r["problem"] for r in read_rows(path / "problems.jsonl")}
    refs = {r["problem_id"]: r["reference_answer"] for r in read_rows(path / "answer_key.jsonl")}
    keys = [read_env_with_hkcu_fallback(f"JIYUAN_{i}") for i in range(1, 4)]
    keys = [key for key in keys if key]
    if not keys:
        raise SystemExit("No designated API credential is configured.")
    run_path = OUT / "run.json"
    with run_path.open("x", encoding="utf-8") as lock:
        json.dump({"started_at": datetime.now(UTC).isoformat(), "model": MODEL,
                   "k0": K0, "max_output_tokens": MAX_TOKENS, "request_cap": 2 * K0,
                   "reasoning_effort": "high", "temperature": 0.7, "top_p": 0.95}, lock, indent=2)

    jobs = [(pid, i) for i in range(K0) for pid in CANARIES]
    groups = {pid: [] for pid in CANARIES}
    provider_exceeded_cap = Event()

    def run_key(key: str, assigned: list[tuple[str, int]]) -> list[dict]:
        """Keep one in-flight call per designated credential."""
        rows = []
        for pid, i in assigned:
            if provider_exceeded_cap.is_set():
                break
            print(f"start {pid} r{i + 1}", flush=True)
            row = collect(pid, i, problems[pid], key)
            rows.append(row)
            output_tokens = row.get("output_tokens")
            if isinstance(output_tokens, int) and output_tokens > MAX_TOKENS:
                provider_exceeded_cap.set()
            print(f"done {pid} r{i + 1} finish={row['finish_reason']} "
                  f"output_tokens={row.get('output_tokens', 'unknown')}", flush=True)
        return rows

    with ThreadPoolExecutor(max_workers=len(keys)) as pool:
        workers = [pool.submit(run_key, key, jobs[i::len(keys)]) for i, key in enumerate(keys)]
        for worker in workers:
            for row in worker.result():
                groups[row["problem_id"]].append(row)

    if provider_exceeded_cap.is_set():
        print("stopped: provider exceeded the requested output cap", flush=True)
        return

    for pid, rows in groups.items():
        rows.sort(key=lambda row: row["sample_idx"])
        reference = normalize_care_answer(refs[pid])
        for row in rows:
            answer = row.get("extracted_answer")
            row["correct"] = bool(answer and reference and answers_equivalent(answer, reference))

    summary = {}
    for pid, rows in _precanonicalize_pools(groups).items():
        votes = Counter(row["canonical_answer"] for row in rows if row.get("canonical_answer"))
        winner = votes.most_common(1)[0][0] if votes else None
        state = classify(rows)
        summary[pid] = {
            "state": state,
            "eligible_control": state == "Control",
            "reference_answer": refs[pid],
            "majority_answer": winner,
            "majority_correct": any(r.get("canonical_answer") == winner and r["correct"] for r in rows),
            "votes": dict(votes),
            "n_trunc": sum(row["finish_reason"] == "length" for row in rows),
            "routes": [{k: v for k, v in r.items() if k not in ("response_text", "reasoning_text")} for r in rows],
        }
    save(OUT / "summary.json", summary)
    print(f"finished {OUT / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
