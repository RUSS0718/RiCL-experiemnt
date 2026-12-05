"""Stage B.0 Provider Contract Test: empirically compare Disabled vs 2k Thinking vs 4k Thinking on eo.aigcpro.org."""

from __future__ import annotations

import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from ricl_experiment.baselines.qwen_tir import _cluster_equivalent_answers
from ricl_experiment.care_study.datasets import load_care_splits
from ricl_experiment.care_study.pool_builder import _load_keyed_jsonl, normalize_care_answer
from ricl_experiment.motivation_v4.client import read_env_with_hkcu_fallback
from ricl_experiment.motivation_v5.grading import is_answer_correct
from ricl_experiment.ricl_v06.core import (
    VERDICT_REFUTED,
    VERDICT_VERIFIED,
    parse_three_valued_verdict,
    summarize_initial_pool,
)
from ricl_experiment.ricl_v06.prompts import PROBE_2A_PROMPT, format_candidates_preamble
from ricl_experiment.ricl_v06.sandbox import extract_code_from_response, run_v06_sandbox
from ricl_experiment.runtime.providers.chat_completions import post_chat_completion

ROOT = Path(__file__).resolve().parents[1]
URL = "https://eo.aigcpro.org/v1/chat/completions"
MODEL = "deepseek-v4.1-flash"

TEST_PIDS = (
    "beyondaime__039",      # 2A-Wrong (386:1 vs 773:3)
    "beyondaime__074",      # 2A-Wrong (19946:2 vs 24931:2)
    "beyondaime__081",      # 2A-Wrong (606:3 vs 367236:1)
    "beyondaime__026",      # 2A-AllWrong (historical out=65536 degeneration case)
    "omnimath__test_03929", # 2A-Wrong (1002:2 vs 1003:2)
    "beyondaime__012",      # 2A-Control (27:3 vs 36:1)
)

CONTRACTS: dict[str, dict[str, Any]] = {
    "disabled_3072": {"thinking": {"type": "disabled"}, "reasoning_effort": "none", "max_tokens": 3072, "temperature": 0.0},
    "think_2k": {"thinking": {"type": "enabled"}, "reasoning_effort": "low", "max_tokens": 2048, "temperature": 0.0},
    "think_4k": {"thinking": {"type": "enabled"}, "reasoning_effort": "low", "max_tokens": 4096, "temperature": 0.0},
}


def main() -> int:
    api_key = str(read_env_with_hkcu_fallback("API_KEY_GUO") or "").strip()
    if not api_key:
        raise RuntimeError("API_KEY_GUO missing")

    splits = load_care_splits()
    hard250 = {p.problem_id: p for p in (list(splits["beyondaime100"]) + list(splits["omnimath150"]))}
    ds_dir = ROOT / "artifacts" / "ricl_v06" / "deepseek-v4_1-flash"
    raw_map = _load_keyed_jsonl(ds_dir / "traces.jsonl", lambda r: (r["problem_id"], int(r["sample_idx"])))
    pools: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (pid, _), r in sorted(raw_map.items()):
        pools[pid].append(r)

    records: list[dict[str, Any]] = []
    for pid in TEST_PIDS:
        prob = hard250[pid]
        g = summarize_initial_pool(pools[pid], k0=4, problem_id=pid, reference_answer=prob.reference_answer)
        cands = g["candidates"]
        votes = g["vote_counts"]
        maj_ans = g["majority_answer"]
        maj_corr = g["majority_correct"]
        cmap, preamble = format_candidates_preamble(cands)
        prompt = PROBE_2A_PROMPT.format(problem=prob.problem.strip(), candidates_json=json.dumps(cmap, ensure_ascii=False))

        for cname, extra in CONTRACTS.items():
            payload = {
                "model": MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "stream": True,
                "stream_options": {"include_usage": True},
                **extra,
            }
            t0 = time.monotonic()
            rep = post_chat_completion(URL, api_key=api_key, payload=payload, timeout=180.0, max_bytes=16_777_216, track1_usage=True)
            dt = round(time.monotonic() - t0, 2)
            code = extract_code_from_response(rep.text)
            ex = run_v06_sandbox(code, timeout_s=5.0, require_computation=True, preamble=preamble) if code else {"exec_ok": False, "error": "empty_code", "result_json": None}
            rj = ex.get("result_json") or {}
            raw_v = rj.get("verdicts") if (ex["exec_ok"] and isinstance(rj, dict) and isinstance(rj.get("verdicts"), dict)) else {}
            parsed_v = {cid: parse_three_valued_verdict(raw_v.get(cid)) for cid in cmap}
            verified = [cmap[cid] for cid in cmap if parsed_v[cid] == VERDICT_VERIFIED]
            refuted = [cmap[cid] for cid in cmap if parsed_v[cid] == VERDICT_REFUTED]

            # Evaluate candidate selection quality under unified 3-valued rule (without blind checker to isolate probe quality)
            verdict_by_ans = {cmap[cid]: parsed_v[cid] for cid in cmap}
            chosen = maj_ans
            switched = False
            if 1 <= len(verified) < len(cands):
                cand_top = max(verified, key=lambda a: (votes.get(a, 0), a == maj_ans))
                if cand_top == maj_ans or maj_ans in verified:
                    chosen = cand_top
                elif verdict_by_ans.get(maj_ans) == VERDICT_REFUTED:
                    chosen = cand_top
                    switched = True
            final_ok = bool(chosen and is_answer_correct(pid, chosen, prob.reference_answer))
            true_cands = {cid for cid, a in cmap.items() if is_answer_correct(pid, a, prob.reference_answer)}
            wrong_cands = set(cmap.keys()) - true_cands

            comp_tok = max(0, int(rep.output_tokens or 0) - int(rep.reasoning_tokens or 0))
            in_tok = int(rep.input_tokens or 0)
            out_tok = int(rep.output_tokens or 0)
            reas_tok = int(rep.reasoning_tokens or 0)
            rec = {
                "problem_id": pid,
                "contract": cname,
                "finish_reason": rep.finish_reason,
                "in_tok": in_tok,
                "reas_tok": reas_tok,
                "comp_tok": comp_tok,
                "out_tok": out_tok,
                "tot_tok": in_tok + out_tok,
                "latency_s": dt,
                "code_extracted": bool(code),
                "code_lines": len(code.splitlines()) if code else 0,
                "exec_ok": bool(ex["exec_ok"]),
                "error": str(ex.get("error") or "")[:120],
                "parsed_verdicts": parsed_v,
                "true_cids": sorted(true_cands),
                "verified_true": any(parsed_v[c] == VERDICT_VERIFIED for c in true_cands),
                "refuted_all_wrong": bool(wrong_cands) and all(parsed_v[c] == VERDICT_REFUTED for c in wrong_cands),
                "init_ok": maj_corr,
                "final_ok": final_ok,
                "switched": switched,
                "r_to_w": bool(maj_corr and not final_ok),
                "w_to_r": bool((not maj_corr) and final_ok),
            }
            records.append(rec)
            print(
                f"{pid:20s} | {cname:13s} | fr={rep.finish_reason:6s} | in={in_tok:4d} reas={reas_tok:4d} comp={comp_tok:4d} tot={in_tok+out_tok:5d} | "
                f"code={int(bool(code))} exec={int(bool(ex['exec_ok']))} v={parsed_v} ok={final_ok} err={rec['error'][:35]}",
                flush=True,
            )

    summary: dict[str, Any] = {}
    for cname in CONTRACTS:
        sub = [r for r in records if r["contract"] == cname]
        n = len(sub)
        summary[cname] = {
            "n": n,
            "stop_rate": round(sum(1 for r in sub if r["finish_reason"] == "stop") / n, 4),
            "code_rate": round(sum(1 for r in sub if r["code_extracted"]) / n, 4),
            "exec_ok_rate": round(sum(1 for r in sub if r["exec_ok"]) / n, 4),
            "verified_true_rate": round(sum(1 for r in sub if r["verified_true"]) / n, 4),
            "w_to_r": sum(1 for r in sub if r["w_to_r"]),
            "r_to_w": sum(1 for r in sub if r["r_to_w"]),
            "final_acc": round(sum(1 for r in sub if r["final_ok"]) / n, 4),
            "reas_tok_min_med_max": [min(r["reas_tok"] for r in sub), int(statistics.median(r["reas_tok"] for r in sub)), max(r["reas_tok"] for r in sub)],
            "out_tok_min_med_max": [min(r["out_tok"] for r in sub), int(statistics.median(r["out_tok"] for r in sub)), max(r["out_tok"] for r in sub)],
            "tot_tok_min_med_max": [min(r["tot_tok"] for r in sub), int(statistics.median(r["tot_tok"] for r in sub)), max(r["tot_tok"] for r in sub)],
            "mean_tot_tok": round(sum(r["tot_tok"] for r in sub) / n, 1),
        }

    out_dir = ds_dir / "stage_b"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "contract_test.json"
    out_path.write_text(json.dumps({"summary": summary, "records": records}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== Contract Test Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
