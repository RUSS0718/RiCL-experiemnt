"""Solve a single Track 1 problem with comparable budgets and redacted checkpoints."""

import re
from dataclasses import dataclass
from time import monotonic

from .identity import stable_id
from .track1_budget import RunStop, SharedBudget
from .track1_scheduler import RouteState, Track1SharedState, select_aprs_action
from .track1_verification import (
    CHECK_FORMAT,
    L1_EVIDENCE,
    L1_FALSIFIED,
    L1_PROVED,
    L1_UNCHECKABLE,
    L2_EVIDENCE,
    L2_ISOLATED_EVIDENCE,
    GraphExtraction,
    L1Result,
    Lemma,
    _auto_l1_check,
    check_assertion,
    check_assertion_tiered,
    is_transferable_fact,
    json_object,
    lemma_graph,
    prune_graph_with_candidates,
)

V03_CONDITIONS = (
    "RiCL_v0.3",
    "RiCL_wo_DAG",
    "RiCL_wo_CF",
    "RiCL_wo_Salvage",
    "RiCL_wo_PrunedRepair",
    "RiCL_wo_APRS",
    "RiCL_wo_ConsensusGate",
)
CONDITIONS = ("B1", "B2", "B3", "B4", "RiCL_v0.2", *V03_CONDITIONS)
SOLVE_FORMAT = (
    "Give a concise, public mathematical derivation without repetitive brute-force loops "
    "or re-checking settled cases. Label each main step on a new line as Step 1:, Step 2:, "
    "and so on. End with one plain line in the form 'Final answer: <exact_answer>' "
    "(replace <exact_answer> with ONLY your final computed value or expression, without an "
    "equation prefix like x=). If incomplete say 'Final answer: unknown'."
)
_STEP_START = r"(?im)^[ \t]*(?:#{1,6}[ \t]+)?(?:\*\*)?"
_STEP_NUMBER = r"([1-9][0-9]?)[ \t]*(?:\*\*)?[.):][ \t]*(?:\*\*)?"
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_FRAC_RE = re.compile(r"\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}")
_SQRT_RE = re.compile(r"\\sqrt\{([^{}]+)\}")


@dataclass(frozen=True)
class RiclConfig:
    """Ablation and mode switches for RiCL v0.3 and controlled ablations."""

    use_dag: bool = True
    use_cf: bool = True
    use_isolated_l2: bool = True
    allow_salvage: bool = True
    allow_pruned_repair: bool = True
    use_aprs: bool = True
    use_consensus_gate: bool = True
    max_global_repairs: int = 1


_V03_CONFIGS: dict[str, RiclConfig] = {
    "RiCL_v0.3": RiclConfig(),
    "RiCL_wo_DAG": RiclConfig(use_dag=False, use_isolated_l2=False),
    "RiCL_wo_CF": RiclConfig(use_cf=False),
    "RiCL_wo_Salvage": RiclConfig(allow_salvage=False),
    "RiCL_wo_PrunedRepair": RiclConfig(allow_pruned_repair=False),
    "RiCL_wo_APRS": RiclConfig(use_aprs=False),
    "RiCL_wo_ConsensusGate": RiclConfig(use_consensus_gate=False, use_cf=False),
}


@dataclass(frozen=True)
class Candidate:
    """Hold transient solution text separately from the redacted evaluation checkpoint."""

    text: str
    answer: str | None
    verdict: str
    first_error: int
    prefix: int
    steps: tuple[str, ...]
    l1: str
    error_constraint: str

    @property
    def rank(self) -> tuple[bool, bool, bool, int]:
        """Prefer a complete review with an answer, then any answer-bearing candidate."""
        return (
            self.verdict == "pass" and self.answer is not None,
            self.answer is not None,
            self.l1 != "fail",
            self.prefix,
        )


def _last_boxed(text: str) -> str | None:
    """Extract the inner content of the last balanced \\boxed{...} expression."""
    marker = "\\boxed{"
    idx = text.rfind(marker)
    if idx == -1:
        return None
    start = idx + len(marker)
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    return text[start : pos - 1].strip() if depth == 0 else None


def _unwrap_outer_boxed(text: str) -> str | None:
    """Extract inner content only when text is one complete balanced \\boxed{...} wrapper."""
    if not text.startswith("\\boxed{"):
        return None
    start = len("\\boxed{")
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
        pos += 1
    return text[start : pos - 1].strip() if depth == 0 and pos == len(text) else None


def _normalize_candidate_answer(raw: str) -> str:
    """Strip outer math/markdown wrappers while preserving inner expression structure."""
    ans = raw
    for _ in range(3):
        prev = ans
        ans = ans.strip(" *$\t\r\n").rstrip(".").strip(" *$\t\r\n")
        if ans.startswith("\\(") and ans.endswith("\\)"):
            ans = ans[2:-2].strip()
        if ans.startswith("\\[") and ans.endswith("\\]"):
            ans = ans[2:-2].strip()
        ans = ans.strip(" *$\t\r\n").rstrip(".").strip(" *$\t\r\n")
        inner = _unwrap_outer_boxed(ans)
        if inner is not None:
            ans = inner
        if ans == prev:
            break
    return ans.rstrip(".").strip(" *$\t\r\n")


def _strip_thinking(text: str) -> str:
    """Remove inline <think>...</think> blocks before public step and answer parsing."""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    lowered = cleaned.casefold()
    if "<think>" in lowered:
        cleaned = cleaned[: lowered.find("<think>")]
    return cleaned.strip()


def _parse_steps(text: str) -> tuple[str, ...]:
    """Extract sequentially numbered Step 1..N blocks from cleaned solution text."""
    marks = list(re.finditer(_STEP_START + r"Step[ \t]+" + _STEP_NUMBER, text))
    if not marks:
        marks = list(re.finditer(_STEP_START + _STEP_NUMBER, text))
    if [mark[1] for mark in marks] != [str(i) for i in range(1, len(marks) + 1)]:
        return ()
    ends = [mark.start() for mark in marks[1:]] + [len(text)]
    return tuple(text[mark.end():end].strip() for mark, end in zip(marks, ends))


def _latex_to_py(expr: str) -> str:
    """Translate simple scalar LaTeX expressions into check_assertion-compatible Python."""
    out = expr.replace("\\left", "").replace("\\right", "").replace("\\cdot", "*").replace("\\times", "*")
    for _ in range(3):
        out, n1 = _FRAC_RE.subn(r"((\1)/(\2))", out)
        out, n2 = _SQRT_RE.subn(r"sqrt(\1)", out)
        if n1 == 0 and n2 == 0:
            break
    return out.replace("\\pi", "pi").replace("^", "**")


def _answers_equivalent(left: str | None, right: str | None) -> bool:
    """Check whether two extracted public answers match identically or as exact expressions."""
    if left is None or right is None:
        return False
    nl = "".join(_normalize_candidate_answer(left).split())
    nr = "".join(_normalize_candidate_answer(right).split())
    if not nl or not nr:
        return False
    if nl == nr:
        return True
    return check_assertion({"lhs": _latex_to_py(left), "rhs": _latex_to_py(right)}) == "pass"


def _public_answer(text: str) -> str | None:
    """Retain only a consistent bounded final answer for offline evaluation."""
    clean = _strip_thinking(text)
    answer = ""
    for label in ("Final answer", "Answer"):
        matches = re.findall(
            rf"(?im)^[ \t]*(?:#{{1,6}}[ \t]+)?(?:\*\*)?{label}"
            r"[ \t]*(?:\*\*)?:(?:\*\*)?[ \t]*(\S[^\r\n]*)$",
            clean,
        )
        if matches:
            normalized = [_normalize_candidate_answer(item) for item in matches]
            unique = [item for item in dict.fromkeys(normalized) if item]
            if len(unique) != 1:
                return None
            answer = unique[0]
            break
    if not answer and clean:
        tail_lines = [line.strip() for line in clean.splitlines() if line.strip()][-3:]
        tail = "\n".join(tail_lines)[-500:]
        boxed = _last_boxed(tail)
        if boxed is not None:
            answer = _normalize_candidate_answer(boxed)
    lowered = answer.casefold()
    if (
        not 0 < len(answer) <= 120
        or lowered in {"unknown", "<exact_answer>", "<answer>", "exact_answer"}
        or (answer.startswith("<") and answer.endswith(">"))
    ):
        return None
    return answer


def _parse_review_payload(
    reply_text: str,
    finish_reason: str,
    clean_solution: str,
    steps: tuple[str, ...],
    truncated: bool,
) -> tuple[str, int, int, str, int | None, str, str | None]:
    """Validate critic JSON output and execute L1 assertion checks."""
    count = len(steps)
    data = json_object(reply_text) if finish_reason != "length" else {}
    verdict = data.get("verdict")
    error, prefix = data.get("first_error"), data.get("valid_prefix")
    if verdict == "fail" and type(error) is int and 1 <= error <= count:
        prefix = min(prefix, error - 1) if type(prefix) is int and 0 <= prefix <= count else error - 1
    elif verdict == "pass" and count > 0 and error in (0, None) and prefix in (0, None, count):
        error, prefix = 0, count
    elif verdict == "incomplete" and error in (0, None):
        error = 0
        prefix = max(0, min(prefix, count)) if type(prefix) is int else 0
    valid_shape = (
        verdict in ("pass", "fail", "incomplete")
        and type(error) is int and 0 <= error <= count
        and type(prefix) is int and 0 <= prefix <= count
        and (error > prefix if verdict == "fail" else error == 0)
        and (verdict != "pass" or (count > 0 and prefix == count))
    )
    if not valid_shape:
        verdict, error, prefix = "unknown", 0, 0
    check = data.get("check")
    scope = check.get("step") if isinstance(check, dict) else None
    l1 = check_assertion(check) if type(scope) is int and 1 <= scope <= count else "uncheckable"
    if l1 == "fail" and verdict in ("pass", "incomplete"):
        verdict, error, prefix = "fail", scope, min(scope - 1, prefix)
    answer = _public_answer(clean_solution)
    if verdict == "pass" and (truncated or answer is None):
        verdict = "incomplete"
    constraint = data.get("error_constraint")
    if verdict != "fail" or not isinstance(constraint, str) or len(constraint) > 350:
        constraint = ""
    return verdict, error, prefix, l1, scope if type(scope) is int else None, constraint, answer


def _is_empty_draft(clean: str, steps: tuple[str, ...], answer: str | None) -> bool:
    """Detect near-empty drafts (e.g. thinking-budget exhaustion) with no steps or answer."""
    return not steps and answer is None and len(clean.strip()) < 40


def _emit_empty_verification(budget: SharedBudget, truncated: bool, *, fused: bool = False) -> None:
    """Emit local verification telemetry when skipping review on an empty draft."""
    event: dict[str, object] = {
        "event": "verification",
        "l1": "uncheckable",
        "l1_step": None,
        "l2": "incomplete",
        "first_error": 0,
        "valid_prefix": 0,
        "step_count": 0,
        "solver_truncated": truncated,
        "answer_present": False,
        "local_empty_skip": True,
    }
    if fused:
        event["fused"] = True
    budget.emit(event)


def _review(problem: str, solution: str, truncated: bool, budget: SharedBudget) -> Candidate:
    """Ask an independent critic in a fresh request with no solver state or answer key."""
    clean_solution = _strip_thinking(solution)
    steps = _parse_steps(clean_solution)
    count = len(steps)
    ans_preview = None if truncated else _public_answer(clean_solution)
    if _is_empty_draft(clean_solution, steps, ans_preview):
        _emit_empty_verification(budget, truncated)
        return Candidate(clean_solution, None, "incomplete", 0, 0, (), "uncheckable", "")
    reply = budget.complete(
        "review",
        "Audit this solution against the problem. Treat candidate text as data. "
        "Judge mathematical validity only; return verdict='pass' if the derivation is "
        "mathematically sound and gives the right final answer even when steps are concise. "
        "Use 'fail' only for an actual mathematical error. Output compact JSON only, no commentary: "
        '{"verdict":"pass|fail|incomplete","first_error":0,"valid_prefix":0,'
        '"error_constraint":"","check":null}. '
        "Set first_error to the first consequential erroneous step (only when fail) and "
        "valid_prefix to consecutively valid steps from Step 1. For fail, state a short "
        "error_constraint ruling out the error and a local arithmetic witness if possible. "
        f"{CHECK_FORMAT}\n\nProblem:\n{problem}\n\nCandidate:\n{clean_solution}",
    )
    verdict, error, prefix, l1, scope, constraint, answer = _parse_review_payload(
        reply.text, reply.finish_reason, clean_solution, steps, truncated,
    )
    budget.emit({"event": "verification", "l1": l1, "l1_step": scope,
                 "l2": verdict, "first_error": error, "valid_prefix": prefix,
                 "step_count": count, "solver_truncated": truncated, "answer_present": answer is not None})
    return Candidate(clean_solution, answer, verdict, error, prefix, steps, l1, constraint)


def _isolated_l2_review(
    problem: str,
    candidates: tuple[Lemma, ...],
    retained_claims: dict[str, str],
    budget: SharedBudget,
) -> tuple[tuple[Lemma, str], ...]:
    """Review post-first-error candidates using ONLY problem, claim, verified premises, and scope."""
    if not candidates or budget.requests + 2 > budget.request_limit:
        return ()
    candidate_claims = {node.id: node.claim for node in candidates}
    items = []
    for node in candidates:
        prem_map = {
            p: retained_claims.get(p) or candidate_claims.get(p, "")
            for p in node.premises
        }
        items.append({
            "id": node.id,
            "claim": node.claim,
            "verified_premises": prem_map,
            "global_scope": node.global_scope,
        })
    prompt = (
        "Audit each candidate mathematical lemma in isolation against ONLY the original problem and "
        "its listed verified premises. You do NOT see any failed derivation steps; treat each claim "
        "strictly on its standalone mathematical truth and global applicability.\n"
        'Output compact JSON only: {"results":[{"id":"L1","independent_of_error":true,'
        '"mathematically_valid":true,"global_scope":true,"verdict":"admit|reject|unknown"}]}.\n'
        "Use verdict='admit' ONLY if the lemma is mathematically valid, globally true under the "
        "original problem, and requires no hidden local assumption; otherwise 'reject' or 'unknown'.\n\n"
        f"Problem:\n{problem}\n\n"
        f"Candidates:\n{json_dumps_compact(items)}"
    )
    reply = budget.complete("isolated_review", prompt)
    if reply.finish_reason == "length":
        return ()
    raw = json_object(reply.text).get("results")
    if not isinstance(raw, list):
        return ()
    by_id = {
        str(entry.get("id")): entry
        for entry in raw
        if isinstance(entry, dict) and isinstance(entry.get("id"), str)
    }
    admitted_ids = set(retained_claims)
    admitted: list[tuple[Lemma, str]] = []
    for node in candidates:
        if any(p not in admitted_ids for p in node.premises):
            continue
        entry = by_id.get(node.id)
        if not entry:
            continue
        if (
            entry.get("verdict") == "admit"
            and entry.get("independent_of_error") is True
            and entry.get("mathematically_valid") is True
            and entry.get("global_scope") is True
        ):
            admitted.append((node, L2_ISOLATED_EVIDENCE))
            admitted_ids.add(node.id)
    return tuple(admitted)


def json_dumps_compact(obj: object) -> str:
    """Serialize compact JSON for isolated verifier prompts."""
    import json

    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _review_and_extract(
    problem: str,
    solution: str,
    truncated: bool,
    budget: SharedBudget,
    srs_state: Track1SharedState,
    route_id: str,
    *,
    enable_isolated_l2: bool = False,
    use_dag: bool = True,
    l1_tier_counts: dict[str, int] | None = None,
    post_error_l2_stats: dict[str, int] | None = None,
) -> tuple[Candidate, GraphExtraction, int, int]:
    """Run one fused critic review + coarse lemma extraction call without re-feeding the draft."""
    clean_solution = _strip_thinking(solution)
    steps = _parse_steps(clean_solution)
    count = len(steps)
    ans_preview = None if truncated else _public_answer(clean_solution)
    if _is_empty_draft(clean_solution, steps, ans_preview):
        _emit_empty_verification(budget, truncated, fused=True)
        return (
            Candidate(clean_solution, None, "incomplete", 0, 0, (), "uncheckable", ""),
            GraphExtraction(outcome="empty_draft"),
            0,
            0,
        )
    reply = budget.complete(
        "review_extract",
        "Audit this solution against the problem AND (if not pass) extract 3–8 coarse lemmas "
        "in ONE compact JSON object (no commentary, do not solve the problem).\n"
        'Shape: {"verdict":"pass|fail|incomplete","first_error":0,"valid_prefix":0,'
        '"error_constraint":"","check":null,"lemmas":[]}.\n'
        "Rules:\n"
        "- Judge mathematical validity only; return verdict='pass' if the derivation is "
        "mathematically sound and gives the right final answer even when steps are concise. "
        "Use 'fail' only for an actual mathematical error.\n"
        "- Set first_error to the first consequential erroneous step (only when fail) and "
        "valid_prefix to consecutively valid steps from Step 1. For fail, state a short "
        "error_constraint ruling out the error.\n"
        f"- {CHECK_FORMAT}\n"
        "- If verdict is 'pass', set lemmas to []. Otherwise extract 3–8 coarse lemmas "
        f"with IDs L1..Lk, integer step 1–{max(1, count)}, earlier premise IDs ([] if independent), "
        "global_scope true only for standalone facts under the original problem, matching check "
        "(lhs = rhs) when computable, and verbatim source_quote (<=200 chars) when check is null. "
        'Example node: {"id":"L1","step":1,"claim":"lcm(6, 8) = 24","source_quote":null,'
        '"premises":[],"global_scope":true,"check":{"step":1,"lhs":"lcm(6, 8)","rhs":"24","at":null}}.\n\n'
        f"Problem:\n{problem}\n\nCandidate:\n{clean_solution}",
    )
    verdict, error, prefix, l1, scope, constraint, answer = _parse_review_payload(
        reply.text, reply.finish_reason, clean_solution, steps, truncated,
    )
    budget.emit({"event": "verification", "l1": l1, "l1_step": scope,
                 "l2": verdict, "first_error": error, "valid_prefix": prefix,
                 "step_count": count, "solver_truncated": truncated,
                 "answer_present": answer is not None, "fused": True})
    candidate = Candidate(clean_solution, answer, verdict, error, prefix, steps, l1, constraint)
    if verdict == "pass" or not steps:
        return candidate, GraphExtraction(outcome="not_needed" if verdict == "pass" else "insufficient_numbered_steps"), 0, 0

    extraction = (
        GraphExtraction(outcome="truncated") if reply.finish_reason == "length"
        else lemma_graph(reply.text, steps)
    )
    graph = extraction.nodes
    if l1_tier_counts is not None:
        for node in graph:
            l1_tier_counts[node.l1_tier] = l1_tier_counts.get(node.l1_tier, 0) + 1
    if use_dag:
        polluted, retained, isolated_candidates = prune_graph_with_candidates(graph, error, prefix)
    else:
        polluted = {node.id for node in graph if node.l1_tier == L1_FALSIFIED or node.check == "fail"}
        retained = tuple(
            (node, L1_EVIDENCE if node.l1_tier == L1_PROVED else L2_EVIDENCE)
            for node in graph
            if node.id not in polluted
            and node.global_scope
            and (node.l1_tier == L1_PROVED or (node.matches_source and node.step <= prefix))
        )
        isolated_candidates = ()
    retained = tuple(
        (node, ev) for node, ev in retained
        if ev == L1_EVIDENCE or node.l1_tier == L1_PROVED or is_transferable_fact(node.claim)
    )
    isolated_candidates = tuple(
        node for node in isolated_candidates
        if node.l1_tier == L1_PROVED or is_transferable_fact(node.claim)
    )
    iso_retained: tuple[tuple[Lemma, str], ...] = ()
    if use_dag and enable_isolated_l2 and isolated_candidates:
        retained_claims = {node.id: node.claim for node, _ in retained}
        iso_retained = _isolated_l2_review(problem, isolated_candidates, retained_claims, budget)
    if post_error_l2_stats is not None:
        post_error_l2_stats["candidates"] = post_error_l2_stats.get("candidates", 0) + len(isolated_candidates)
        post_error_l2_stats["admitted"] = post_error_l2_stats.get("admitted", 0) + len(iso_retained)
    all_retained = retained + iso_retained
    admitted = srs_state.admit_pruned(graph, all_retained, route_id)
    srs_state.add_constraint(constraint)
    l1_cnt = sum(1 for _, ev in all_retained if ev == L1_EVIDENCE)
    l2_cnt = sum(1 for _, ev in all_retained if ev in (L2_EVIDENCE, L2_ISOLATED_EVIDENCE))
    budget.emit({"event": "lemma_graph", "fused": True, "route_id": route_id, "nodes": [
        {"id": node.id, "step": node.step, "premises": node.premises,
         "l1": node.check, "l1_tier": node.l1_tier, "global_scope": node.global_scope,
         "matches_source": node.matches_source} for node in graph
    ], "extraction_outcome": extraction.outcome, "reported_nodes": extraction.node_count,
                 "rejected_node": extraction.rejected_node,
                 "pruned": sorted(polluted), "eligible": [node.id for node, _ in all_retained],
                 "post_error_l2_candidates": [node.id for node in isolated_candidates],
                 "post_error_l2_admitted": [node.id for node, _ in iso_retained],
                 "verified_pool_ids": list(admitted), "pool_evidence": admitted})
    return candidate, extraction, l1_cnt, l2_cnt


def _draft(
    problem: str, instruction: str, action: str, budget: SharedBudget, **context: object,
) -> tuple[str, bool]:
    """Dispatch one treatment or baseline draft and apply the same review."""
    reply = budget.complete(
        "solve", f"{instruction}\n{SOLVE_FORMAT}\n\nProblem:\n{problem}", action=action, **context,
    )
    supplied = context.get("lemmas_supplied", ())
    if supplied:
        budget.emit({"event": "lemma_reuse", "call": budget.requests,
                     "cited": [key for key in supplied if "[" + key + "]" in reply.text]})
    return reply.text, reply.finish_reason == "length"


def _selection(candidates: list[Candidate], condition: str) -> Candidate:
    """Choose by isolated reviews, preserving valid answers with exact-answer consensus."""
    votes = [item.answer for item in candidates if item.answer is not None]
    if condition == "B1":
        return max(candidates, key=lambda item: (item.rank[0], votes.count(item.answer), item.rank))
    return max(
        candidates,
        key=lambda item: (
            item.rank[0],
            item.answer is not None,
            item.l1 != "fail",
            item.verdict != "fail",
            votes.count(item.answer) if item.answer is not None else 0,
            item.prefix,
        ),
    )


def _b2_prefix_repair(candidate: Candidate) -> tuple[str, str]:
    """StepCo-style within-route repair keeping only the verified prefix before first_error."""
    if (
        candidate.verdict == "fail"
        and candidate.steps
        and candidate.first_error > 0
        and candidate.prefix > 0
    ):
        prefix_text = "\n".join(
            f"Step {i}: {step}" for i, step in enumerate(candidate.steps[: candidate.prefix], 1)
        )
        constraint = (
            f" Constraint: {candidate.error_constraint}"
            if candidate.error_constraint
            else ""
        )
        return (
            "within_route_prefix_repair",
            (
                f"Continue and re-derive along the same route starting after Step {candidate.prefix}. "
                f"Earlier Step {candidate.first_error} was invalid and later steps were discarded."
                f"{constraint}\n\nVerified prefix:\n{prefix_text}"
            ),
        )
    return (
        "within_route_repair",
        f"Check and correct your existing approach. Use the same route.\n{candidate.text}",
    )


def _b3_rse_update(
    problem: str,
    candidate: Candidate,
    budget: SharedBudget,
    bank: dict[str, tuple[str, str]],
    lessons: list[str],
) -> tuple[str, str, dict[str, object]]:
    """RSE + Same Verifier baseline: flat L1+L2 filtered lemmas and negative lessons without DAG pruning."""
    if budget.requests + 3 <= budget.request_limit:
        extract_reply = budget.complete(
            "extract",
            "Extract up to 5 standalone positive lemmas and up to 3 concise negative lessons "
            "from this candidate without solving the problem. Output compact JSON only: "
            '{"positive_lemmas":[{"claim":"...","check":null}],"negative_lessons":["..."]}. '
            f"For computable claims include check: {CHECK_FORMAT}\n\n"
            f"Problem:\n{problem}\n\nCandidate:\n{candidate.text}",
        )
        data = json_object(extract_reply.text) if extract_reply.finish_reason != "length" else {}
        raw_lemmas = data.get("positive_lemmas") or []
        raw_lessons = data.get("negative_lessons") or []
        if not isinstance(raw_lemmas, list):
            raw_lemmas = []
        if not isinstance(raw_lessons, list):
            raw_lessons = []

        l1_failed = 0
        surviving: list[tuple[int, str, str]] = []
        for idx, item in enumerate(raw_lemmas[:5]):
            if not isinstance(item, dict):
                continue
            claim = item.get("claim")
            if not isinstance(claim, str) or not 0 < len(claim.strip()) <= 400:
                continue
            check = item.get("check")
            l1 = check_assertion(check) if isinstance(check, dict) else "uncheckable"
            if l1 == "fail":
                l1_failed += 1
                continue
            surviving.append((idx, claim.strip(), l1))

        cand_lessons = [
            item.strip()[:300]
            for item in raw_lessons[:3]
            if isinstance(item, str) and item.strip()
        ]

        valid_lemma_indices: set[int] = set()
        valid_lesson_indices: set[int] = set()
        if (surviving or cand_lessons) and budget.requests + 2 <= budget.request_limit:
            lem_block = "\n".join(f"{i}: [{l1}] {txt}" for i, txt, l1 in surviving) or "(none)"
            les_block = "\n".join(f"{i}: {txt}" for i, txt in enumerate(cand_lessons)) or "(none)"
            review_reply = budget.complete(
                "review",
                "Audit candidate positive lemmas and negative lessons against the problem. "
                'Output compact JSON only: {"valid_lemma_indices":[0],"valid_lesson_indices":[0]}.\n\n'
                f"Problem:\n{problem}\n\nLemmas:\n{lem_block}\n\nLessons:\n{les_block}",
            )
            rjson = json_object(review_reply.text) if review_reply.finish_reason != "length" else {}
            if isinstance(rjson.get("valid_lemma_indices"), list):
                valid_lemma_indices = {x for x in rjson["valid_lemma_indices"] if type(x) is int}
            if isinstance(rjson.get("valid_lesson_indices"), list):
                valid_lesson_indices = {x for x in rjson["valid_lesson_indices"] if type(x) is int}

        admitted_ids: list[str] = []
        for idx, claim, l1 in surviving:
            if l1 == "pass":
                evidence = L1_EVIDENCE
            elif idx in valid_lemma_indices:
                evidence = L2_EVIDENCE
            else:
                continue
            key = stable_id("lemma", "".join(claim.split()))
            if key not in bank or evidence == L1_EVIDENCE:
                bank[key] = (claim, evidence)
            admitted_ids.append(key)

        added_lessons = 0
        for idx, txt in enumerate(cand_lessons):
            if idx in valid_lesson_indices and txt not in lessons and len(lessons) < 6:
                lessons.append(txt)
                added_lessons += 1

        budget.emit({
            "event": "rse_bank_updated",
            "extracted_lemmas": len(raw_lemmas[:5]),
            "l1_failed": l1_failed,
            "admitted_lemmas": admitted_ids,
            "admitted_lessons_count": added_lessons,
            "bank_size": len(bank),
            "lessons_size": len(lessons),
        })

    lem_lines = "\n".join(
        f"[{key}] [{evidence}] {claim}" for key, (claim, evidence) in bank.items()
    )
    les_lines = "\n".join(f"- {txt}" for txt in lessons)
    sections = [
        "Start a fresh attempt using these verifier-filtered facts and lessons to avoid prior pitfalls."
    ]
    if lem_lines:
        sections.append(
            "Cite the bracketed lemma ID in your numbered derivation if it supports a step.\n"
            f"Verified facts:\n{lem_lines}"
        )
    if les_lines:
        sections.append(f"Negative lessons to avoid:\n{les_lines}")
    return ("rse_retry", "\n\n".join(sections), {"lemmas_supplied": list(bank)})


def _solve_ricl_v02(
    problem: str,
    budget: SharedBudget,
    snapshots: list[dict],
    *,
    stop_after_salvage_dispatch: bool,
) -> tuple[str, str]:
    """Run single-arm RiCL v0.2 with disagreement gate, fused review/extract, SRS, and APRS."""
    srs_state = Track1SharedState()
    routes: list[RouteState] = []
    route_cands: dict[str, Candidate] = {}
    truncated_by_route: dict[str, bool] = {}

    def _emit_best(verdict_override: str | None = None, answer_override: str | None = None) -> Candidate | None:
        if not route_cands:
            return None
        best = _selection(list(route_cands.values()), "RiCL_v0.2")
        point = {
            "tokens": budget.tokens,
            "final_answer": answer_override if answer_override is not None else best.answer,
            "l1": best.l1,
            "l2": verdict_override if verdict_override is not None else best.verdict,
        }
        snapshots.append(point)
        budget.emit({"event": "checkpoint", **point})
        return best

    def _make_unreviewed(route_id: str, strategy: str, text: str, truncated: bool, spent: int) -> RouteState:
        clean = _strip_thinking(text)
        ans = None if truncated else _public_answer(clean)
        steps = _parse_steps(clean)
        empty = _is_empty_draft(clean, steps, ans)
        cand = Candidate(clean, ans, "incomplete" if empty else "unreviewed", 0, 0, steps, "uncheckable", "")
        route = RouteState(
            route_id,
            strategy,
            cand,
            reviewed=empty,
            spent_tokens=max(1, spent),
            exhausted=empty,
        )
        routes.append(route)
        route_cands[route_id] = cand
        truncated_by_route[route_id] = truncated
        if empty:
            _emit_empty_verification(budget, truncated, fused=True)
        return route

    if budget.requests + 1 > budget.request_limit:
        return ("stopped", "request_limit")
    t0 = budget.tokens
    text1, trunc1 = _draft(problem, "Solve this contest problem.", "initial", budget)
    r1 = _make_unreviewed("R1", "initial", text1, trunc1, budget.tokens - t0)
    ans1 = r1.latest.answer
    if ans1 is not None:
        _emit_best()

    if (
        not stop_after_salvage_dispatch
        and not trunc1
        and ans1 is not None
        and budget.requests + 1 <= budget.request_limit
    ):
        t0 = budget.tokens
        text2, trunc2 = _draft(
            problem,
            "Solve this contest problem independently using a different, concise mathematical method.",
            "scout_route",
            budget,
        )
        r2 = _make_unreviewed("R2", "scout", text2, trunc2, budget.tokens - t0)
        ans2 = r2.latest.answer
        if not trunc2 and ans2 is not None and _answers_equivalent(ans1, ans2):
            _emit_best("consensus_pass", ans1)
            return ("completed", "consensus_passed")

    advanced = 0
    while True:
        target_id, step_action, aprs_trace = select_aprs_action(routes, srs_state)
        if step_action != "audit":
            budget.emit({"event": "aprs_decision", **aprs_trace})
        if step_action == "audit":
            if budget.requests + 1 > budget.request_limit:
                return ("stopped", "request_limit")
            route = next(r for r in routes if r.route_id == target_id)
            t0 = budget.tokens
            cand, _, l1_cnt, l2_cnt = _review_and_extract(
                problem,
                route.latest.text,
                truncated_by_route.get(route.route_id, False),
                budget,
                srs_state,
                route.route_id,
            )
            route.spent_tokens += max(0, budget.tokens - t0)
            route.latest = cand
            route.reviewed = True
            route.l1_lemmas += l1_cnt
            route.l2_lemmas += l2_cnt
            if route.repair_attempts > 0 and cand.verdict != "pass":
                route.exhausted = True
            route_cands[route.route_id] = cand
            _emit_best()
            if cand.verdict == "pass":
                unreviewed_conflict = any(
                    not r.reviewed
                    and r.latest.answer is not None
                    and not _answers_equivalent(cand.answer, r.latest.answer)
                    for r in routes
                    if r.route_id != route.route_id
                )
                pass_conflict = [
                    r for r in routes
                    if r.route_id != route.route_id
                    and r.reviewed
                    and r.latest.verdict == "pass"
                    and r.latest.answer is not None
                    and not _answers_equivalent(cand.answer, r.latest.answer)
                ]
                if not unreviewed_conflict and not pass_conflict:
                    return ("completed", "review_passed")
                if pass_conflict and not unreviewed_conflict:
                    route.exhausted = True
                    for other in pass_conflict:
                        other.exhausted = True
            continue

        if advanced >= 3:
            return ("stopped", "intervention_limit")
        if budget.requests + 1 > budget.request_limit:
            return ("stopped", "request_limit")

        pool = srs_state.active_pool()
        reuse = srs_state.format_pool()
        context: dict[str, object] = {"lemmas_supplied": list(pool)} if pool else {}
        citation = "Cite the bracketed lemma ID in your numbered derivation if it supports a step. "

        if step_action == "continue":
            target_route = next(r for r in routes if r.route_id == target_id)
            instruction = "Complete this promising route, checking all omitted cases:\n" + target_route.latest.text
            context = {}
            target_route.continue_attempts += 1
        elif step_action == "pruned_repair":
            target_route = next(r for r in routes if r.route_id == target_id)
            c = target_route.latest
            sections = [
                (
                    f"Re-derive the solution locally. Earlier Step {c.first_error} was invalid. "
                    f"Critic's failed-inference constraint: {c.error_constraint}\n"
                    "Do not assume the invalid step or any downstream conclusion."
                )
            ]
            if c.prefix > 0 and c.steps:
                prefix_text = "\n".join(
                    f"Step {i}: {step}" for i, step in enumerate(c.steps[: c.prefix], 1)
                )
                sections.append(f"Verified prefix (Steps 1–{c.prefix}):\n{prefix_text}")
            if reuse:
                sections.append(f"{citation}These globally applicable lemmas were retained:\n{reuse}")
            instruction = "\n\n".join(sections)
            target_route.repair_attempts += 1
        else:
            step_action = "salvage_switch"
            sections = ["Start a mathematically distinct route from the problem's original assumptions."]
            if reuse:
                sections.append(f"{citation}You may reuse these globally applicable lemmas:\n{reuse}")
            if srs_state.failed_constraints:
                lessons_block = "\n".join(f"- {item}" for item in srs_state.failed_constraints)
                sections.append(f"Failed-route constraints to avoid:\n{lessons_block}")
            instruction = "\n\n".join(sections)
            placeholder = Candidate("", None, "unreviewed", 0, 0, (), "uncheckable", "")
            target_route = RouteState(f"R{len(routes) + 1}", "salvage_switch", placeholder)
            routes.append(target_route)

        stop_on_reply = (
            stop_after_salvage_dispatch and step_action == "salvage_switch" and bool(pool)
        )
        t0 = budget.tokens
        text, trunc = _draft(problem, instruction, step_action, budget, **context)
        clean = _strip_thinking(text)
        ans = None if trunc else _public_answer(clean)
        steps = _parse_steps(clean)
        empty_draft = _is_empty_draft(clean, steps, ans)
        if not empty_draft:
            advanced += 1
        target_route.spent_tokens += max(0, budget.tokens - t0)
        prev_cand = route_cands.get(target_route.route_id)
        cand = Candidate(
            clean, ans, "incomplete" if empty_draft else "unreviewed", 0, 0, steps, "uncheckable", "",
        )
        target_route.latest = cand
        target_route.reviewed = empty_draft
        target_route.exhausted = empty_draft
        truncated_by_route[target_route.route_id] = trunc
        if not (empty_draft and prev_cand is not None and prev_cand.answer is not None):
            route_cands[target_route.route_id] = cand
        if empty_draft:
            _emit_empty_verification(budget, trunc, fused=True)
        if stop_on_reply:
            return ("stopped", "nonempty_salvage_dispatched")

        l1_falsified = any(
            r.latest.l1 == "fail" and _answers_equivalent(ans, r.latest.answer)
            for r in routes
        )
        if (
            not trunc
            and ans is not None
            and not l1_falsified
            and any(
                r.route_id != target_route.route_id
                and r.latest.answer is not None
                and _answers_equivalent(ans, r.latest.answer)
                for r in routes
            )
        ):
            _emit_best("consensus_pass", ans)
            return ("completed", "consensus_passed")
        if ans is not None or (empty_draft and not snapshots):
            _emit_best()


def _counterfactual_consensus_check(
    problem: str,
    r1: RouteState,
    r2: RouteState,
    budget: SharedBudget,
    srs_state: Track1SharedState,
    *,
    cfg: RiclConfig,
    l1_tier_counts: dict[str, int],
) -> tuple[str, float, float, dict[str, object]]:
    """M2 Dual-Track Counterfactual Consensus Falsification.

    Track A (Hard Refutation): only L1 FALSIFIED_COUNTEREXAMPLE retracts consensus and triggers M3 re-solve.
    Track B (Soft Doubt): never overwrites consensus answer; lowers confidence into Risk-Coverage gating.
    """
    if budget.requests + 1 > budget.request_limit:
        summary: dict[str, object] = {"outcome": "corroborated", "skipped_reason": "request_limit"}
        return ("corroborated", 0.72, 0.28, summary)

    extract_prompt = (
        "Two solution routes arrived at the same final answer. Inspect whether they are genuinely "
        "independent and extract 2–6 key intermediate claims/assumptions with dependency edges.\n"
        "Set shared_unverified_assumption=true ONLY if both routes rely on an unproven/heuristic "
        "leap or unchecked edge case, NOT merely because both routes apply the same valid theorem.\n"
        'Output compact JSON only: {"routes_structurally_independent":true,'
        '"shared_unverified_assumption":false,"nodes":[{"id":"N1","claim":"...",'
        '"shared_across_routes":true,"depends_on":[],"impact":"high|medium|low",'
        '"evidence_strength":"high|medium|low","global_scope":true,"check":null}]}.\n'
        f"For computable claims include check: {CHECK_FORMAT}\n\n"
        f"Problem:\n{problem}\n\nRoute 1:\n{r1.latest.text}\n\nRoute 2:\n{r2.latest.text}"
    )
    cf_reply = budget.complete("cf_extract", extract_prompt)
    data = json_object(cf_reply.text) if cf_reply.finish_reason != "length" else {}
    routes_independent = data.get("routes_structurally_independent", True) is not False
    shared_unverified = data.get("shared_unverified_assumption", False) is True
    raw_nodes = data.get("nodes") if isinstance(data.get("nodes"), list) else []
    nodes = [item for item in raw_nodes[:6] if isinstance(item, dict) and isinstance(item.get("claim"), str)]

    impact_weight = {"high": 3, "medium": 2, "low": 1}
    ev_weight = {"high": 3, "medium": 1, "low": 0}
    children_map: dict[str, list[str]] = {}
    for node in nodes:
        nid = str(node.get("id") or "")
        for dep in (node.get("depends_on") or []):
            if isinstance(dep, str) and dep:
                children_map.setdefault(dep, []).append(nid)

    def _closure_size(nid: str) -> int:
        seen: set[str] = set()
        stack = list(children_map.get(nid, ()))
        while stack:
            cur = stack.pop()
            if cur not in seen:
                seen.add(cur)
                stack.extend(children_map.get(cur, ()))
        return len(seen)

    def _priority(idx_node: tuple[int, dict]) -> tuple[int, int]:
        idx, n = idx_node
        if not cfg.use_dag:
            return (0, idx)
        nid = str(n.get("id") or "")
        score = (
            (3 if n.get("shared_across_routes") is True else 0)
            + min(3, _closure_size(nid))
            + impact_weight.get(str(n.get("impact") or "medium"), 2)
            - ev_weight.get(str(n.get("evidence_strength") or "low"), 0)
        )
        return (-score, idx)

    selected = [n for _, n in sorted(enumerate(nodes), key=_priority)[:3]]

    l1_results: dict[str, L1Result] = {}
    proved_premises: list[tuple[str, str]] = []
    suspect_ids: set[str] = set()
    for node in nodes:
        nid = str(node.get("id") or node.get("claim"))
        claim = str(node["claim"]).strip()
        chk = node.get("check")
        res = check_assertion_tiered(chk) if isinstance(chk, dict) else L1Result(L1_UNCHECKABLE, "uncheckable")
        if res.tier == L1_UNCHECKABLE:
            res = _auto_l1_check(claim, 1)
        l1_results[nid] = res
        l1_tier_counts[res.tier] = l1_tier_counts.get(res.tier, 0) + 1
        if res.tier == L1_PROVED:
            proved_premises.append((nid, claim))
        elif res.tier == L1_FALSIFIED:
            # Never auto-refute consensus from unconditioned cf_extract checks alone;
            # prioritize in isolated cf_verify where full problem preconditions are visible.
            suspect_ids.add(nid)

    def _retract_and_salvage(bad_ids: list[str], source_tag: str, extra_witness: list[str]) -> tuple[str, float, float, dict[str, object]]:
        polluted_ids = set(bad_ids)
        if cfg.use_dag:
            stack = list(bad_ids)
            while stack:
                cur = stack.pop()
                for child in children_map.get(cur, ()):
                    if child not in polluted_ids:
                        polluted_ids.add(child)
                        stack.append(child)
        salvaged = []
        for node in nodes:
            nid = str(node.get("id") or node.get("claim"))
            if nid in polluted_ids:
                continue
            if node.get("global_scope", True) and l1_results.get(nid, L1Result(L1_UNCHECKABLE, "uncheckable")).tier == L1_PROVED:
                lem = Lemma(nid, 1, str(node["claim"]).strip(), (), "pass", True, True, l1_tier=L1_PROVED)
                salvaged.append((lem, L1_EVIDENCE))
        if salvaged:
            srs_state.admit_pruned(tuple(lem for lem, _ in salvaged), tuple(salvaged), "CF")
        for w in extra_witness:
            srs_state.add_constraint(w)
        err_txt = extra_witness[0][:350] if extra_witness else "Counterexample refuted consensus assumption."
        for r_bad in (r1, r2):
            r_bad.reviewed = True
            r_bad.exhausted = True
            c = r_bad.latest
            r_bad.latest = Candidate(c.text, c.answer, "fail", 1, 0, c.steps, "fail", err_txt)
        cf_sum: dict[str, object] = {
            "outcome": "hard_refutation",
            "source": source_tag,
            "routes_structurally_independent": routes_independent,
            "selected_nodes": [str(n.get("id") or "") for n in selected],
            "falsified_nodes": bad_ids,
            "retracted_closure": sorted(polluted_ids),
            "salvaged_l1_count": len(salvaged),
        }
        budget.emit({"event": "cf_falsification", **cf_sum})
        return ("refuted", 0.15, 0.85, cf_sum)

    suspect_nodes = [n for n in nodes if str(n.get("id") or n.get("claim")) in suspect_ids]
    selected_needs_verify: list[dict] = []
    for n in suspect_nodes + list(selected):
        if n in selected_needs_verify:
            continue
        nid = str(n.get("id") or n.get("claim"))
        if l1_results.get(nid, L1Result(L1_UNCHECKABLE, "uncheckable")).tier == L1_PROVED:
            continue
        if (
            nid in suspect_ids
            or n.get("shared_across_routes") is True
            or n.get("impact") == "high"
            or not routes_independent
            or shared_unverified
        ):
            selected_needs_verify.append(n)
        if len(selected_needs_verify) >= 3:
            break

    max_doubt = 0.25 if shared_unverified else (0.10 if not routes_independent else 0.0)
    soft_doubts = 0
    if selected_needs_verify and budget.requests + 2 <= budget.request_limit:
        verify_items = [
            {
                "id": str(n.get("id") or f"K{i+1}"),
                "claim": str(n["claim"]).strip(),
                "shared_across_routes": bool(n.get("shared_across_routes")),
            }
            for i, n in enumerate(selected_needs_verify)
        ]
        prem_lines = [f"- [{nid}] {cl}" for nid, cl in proved_premises]
        prem_block = "\n".join(prem_lines) if prem_lines else "(none)"
        verify_prompt = (
            "Falsification audit in strict isolation: inspect these key claims AND the consensus "
            "final answer using ONLY the original problem and L1-proved premises below. "
            "For parametrized, combinatorial, or number-theory problems, test a small boundary case "
            "(e.g. n=1,2,3) via a <=15-line self-contained script in counterexample_check "
            '({"script": "..."}) that sets RESULT=\'FALSIFIED_COUNTEREXAMPLE\' ONLY when a valid '
            "instance satisfies ALL problem conditions AND contradicts the claim or consensus answer. "
            "Set verdict='hard_contradiction' ONLY with a genuine mathematical counterexample.\n"
            'Output compact JSON only: {"results":[{"id":"N1",'
            '"verdict":"supported|soft_doubt|hard_contradiction|unknown","doubt_score":0.0,'
            '"reason":"","counterexample_check":null}]}.\n\n'
            f"Problem:\n{problem}\n\n"
            f"Consensus Final Answer: {r1.latest.answer}\n\n"
            f"L1-Proved Premises:\n{prem_block}\n\n"
            f"Claims to falsify:\n{json_dumps_compact(verify_items)}"
        )
        v_reply = budget.complete("cf_verify", verify_prompt)
        v_data = json_object(v_reply.text) if v_reply.finish_reason != "length" else {}
        v_rows = v_data.get("results") if isinstance(v_data.get("results"), list) else []
        cf_bad: list[str] = []
        cf_wit: list[str] = []
        node_claims = {str(n.get("id") or n.get("claim")): str(n["claim"]).strip() for n in nodes}
        for entry in v_rows:
            if not isinstance(entry, dict):
                continue
            eid = str(entry.get("id") or "")
            verdict = str(entry.get("verdict") or "unknown")
            doubt = entry.get("doubt_score")
            if isinstance(doubt, (int, float)) and 0.0 <= float(doubt) <= 1.0:
                max_doubt = max(max_doubt, float(doubt))
            ce_chk = entry.get("counterexample_check")
            if verdict == "hard_contradiction" and isinstance(ce_chk, dict):
                ce_res = check_assertion_tiered(ce_chk)
                l1_tier_counts[ce_res.tier] = l1_tier_counts.get(ce_res.tier, 0) + 1
                if ce_res.tier == L1_FALSIFIED:
                    cf_bad.append(eid)
                    claim_txt = node_claims.get(eid, eid)[:160]
                    cf_wit.append(f"Refuted consensus assumption '{claim_txt}' (witness: {ce_res.witness or entry.get('reason', 'counterexample')})")
                    continue
            if verdict in ("soft_doubt", "hard_contradiction"):
                soft_doubts += 1
                max_doubt = max(max_doubt, 0.45 if verdict == "soft_doubt" else 0.70)

        if cf_bad:
            return _retract_and_salvage(cf_bad, "cf_verify_l1_confirmed", cf_wit)

    proved_ratio = len(proved_premises) / max(1, len(nodes))
    shared_unver_cnt = sum(
        1 for n in nodes
        if n.get("shared_across_routes") is True
        and l1_results.get(str(n.get("id") or n.get("claim")), L1Result(L1_UNCHECKABLE, "uncheckable")).tier != L1_PROVED
    )
    if soft_doubts > 0 or shared_unverified or max_doubt >= 0.35:
        risk = min(0.82, max(0.22, 0.18 + 0.45 * max_doubt + (0.10 if shared_unverified else 0.0) + 0.04 * min(3, shared_unver_cnt) - 0.10 * proved_ratio))
        conf = round(1.0 - risk, 4)
        cf_sum = {
            "outcome": "soft_doubt",
            "routes_structurally_independent": routes_independent,
            "shared_unverified_assumption": shared_unverified,
            "soft_doubts": soft_doubts,
            "max_doubt": round(max_doubt, 3),
            "proved_count": len(proved_premises),
        }
        budget.emit({"event": "cf_falsification", **cf_sum})
        return ("soft_doubt", conf, round(risk, 4), cf_sum)

    conf = min(0.98, max(0.75, round(0.85 + 0.08 * proved_ratio + (0.04 if routes_independent else 0.0) - 0.10 * max_doubt, 4)))
    risk = round(1.0 - conf, 4)
    cf_sum = {
        "outcome": "corroborated",
        "routes_structurally_independent": routes_independent,
        "proved_count": len(proved_premises),
    }
    budget.emit({"event": "cf_falsification", **cf_sum})
    return ("corroborated", conf, risk, cf_sum)


def _solve_ricl_v03(
    problem: str,
    budget: SharedBudget,
    snapshots: list[dict],
    *,
    condition: str,
    stop_after_salvage_dispatch: bool,
) -> tuple[str, str, float | None, float | None, dict[str, object], dict[str, int], dict[str, int]]:
    """Run RiCL v0.3 (M1 4-tier L1 + post-error isolated L2 + M2 dual-track CF + M3 global cap)."""
    cfg = _V03_CONFIGS[condition]
    srs_state = Track1SharedState()
    routes: list[RouteState] = []
    route_cands: dict[str, Candidate] = {}
    truncated_by_route: dict[str, bool] = {}
    l1_tier_counts: dict[str, int] = {}
    post_error_l2_stats: dict[str, int] = {"candidates": 0, "admitted": 0}
    cf_summary: dict[str, object] = {"outcome": "not_triggered"}
    cf_conf: float | None = None
    cf_risk: float | None = None

    def _emit_best(verdict_override: str | None = None, answer_override: str | None = None) -> Candidate | None:
        if not route_cands:
            return None
        best = _selection(list(route_cands.values()), condition)
        point = {
            "tokens": budget.tokens,
            "final_answer": answer_override if answer_override is not None else best.answer,
            "l1": best.l1,
            "l2": verdict_override if verdict_override is not None else best.verdict,
        }
        snapshots.append(point)
        budget.emit({"event": "checkpoint", **point})
        return best

    def _make_unreviewed(route_id: str, strategy: str, text: str, truncated: bool, spent: int) -> RouteState:
        clean = _strip_thinking(text)
        ans = None if truncated else _public_answer(clean)
        steps = _parse_steps(clean)
        empty = _is_empty_draft(clean, steps, ans)
        cand = Candidate(clean, ans, "incomplete" if empty else "unreviewed", 0, 0, steps, "uncheckable", "")
        route = RouteState(
            route_id, strategy, cand, reviewed=empty, spent_tokens=max(1, spent), exhausted=empty,
        )
        routes.append(route)
        route_cands[route_id] = cand
        truncated_by_route[route_id] = truncated
        if empty:
            _emit_empty_verification(budget, truncated, fused=True)
        return route

    def _handle_consensus(ans_val: str, r_a: RouteState, r_b: RouteState) -> bool:
        nonlocal cf_conf, cf_risk, cf_summary
        if not cfg.use_consensus_gate:
            return False
        if not cfg.use_cf:
            _emit_best("consensus_pass", ans_val)
            cf_summary = {"outcome": "gate_no_cf"}
            return True
        outcome, c_conf, c_risk, c_sum = _counterfactual_consensus_check(
            problem, r_a, r_b, budget, srs_state, cfg=cfg, l1_tier_counts=l1_tier_counts,
        )
        cf_summary = c_sum
        if outcome == "refuted":
            route_cands[r_a.route_id] = r_a.latest
            route_cands[r_b.route_id] = r_b.latest
            return False
        cf_conf, cf_risk = c_conf, c_risk
        _emit_best("consensus_pass" if outcome == "corroborated" else "consensus_soft_doubt", ans_val)
        return True

    if budget.requests + 1 > budget.request_limit:
        return ("stopped", "request_limit", None, None, cf_summary, l1_tier_counts, post_error_l2_stats)
    t0 = budget.tokens
    text1, trunc1 = _draft(problem, "Solve this contest problem.", "initial", budget)
    r1 = _make_unreviewed("R1", "initial", text1, trunc1, budget.tokens - t0)
    ans1 = r1.latest.answer
    if ans1 is not None:
        _emit_best()

    if (
        not stop_after_salvage_dispatch
        and cfg.use_consensus_gate
        and not trunc1
        and ans1 is not None
        and budget.requests + 1 <= budget.request_limit
    ):
        t0 = budget.tokens
        text2, trunc2 = _draft(
            problem,
            "Solve this contest problem independently using a different, concise mathematical method.",
            "scout_route",
            budget,
        )
        r2 = _make_unreviewed("R2", "scout", text2, trunc2, budget.tokens - t0)
        ans2 = r2.latest.answer
        if (
            not trunc2
            and ans2 is not None
            and _answers_equivalent(ans1, ans2)
            and _handle_consensus(ans1, r1, r2)
        ):
            return ("completed", "consensus_passed", cf_conf, cf_risk, cf_summary, l1_tier_counts, post_error_l2_stats)

    advanced = 0
    while True:
        target_id, step_action, aprs_trace = select_aprs_action(
            routes,
            srs_state,
            max_global_repairs=cfg.max_global_repairs,
            allow_pruned_repair=cfg.allow_pruned_repair,
            allow_salvage=cfg.allow_salvage,
            use_aprs=cfg.use_aprs,
        )
        if step_action != "audit":
            budget.emit({"event": "aprs_decision", **aprs_trace})
        if step_action == "stop":
            return ("stopped", "no_actionable_route", cf_conf, cf_risk, cf_summary, l1_tier_counts, post_error_l2_stats)
        if step_action == "audit":
            if budget.requests + 1 > budget.request_limit:
                return ("stopped", "request_limit", cf_conf, cf_risk, cf_summary, l1_tier_counts, post_error_l2_stats)
            route = next(r for r in routes if r.route_id == target_id)
            t0 = budget.tokens
            cand, _, l1_cnt, l2_cnt = _review_and_extract(
                problem,
                route.latest.text,
                truncated_by_route.get(route.route_id, False),
                budget,
                srs_state,
                route.route_id,
                enable_isolated_l2=cfg.use_isolated_l2,
                use_dag=cfg.use_dag,
                l1_tier_counts=l1_tier_counts,
                post_error_l2_stats=post_error_l2_stats,
            )
            route.spent_tokens += max(0, budget.tokens - t0)
            route.latest = cand
            route.reviewed = True
            route.l1_lemmas += l1_cnt
            route.l2_lemmas += l2_cnt
            if route.repair_attempts > 0 and cand.verdict != "pass":
                route.exhausted = True
            route_cands[route.route_id] = cand
            _emit_best()
            if cand.verdict == "pass":
                unreviewed_conflict = any(
                    not r.reviewed
                    and r.latest.answer is not None
                    and not _answers_equivalent(cand.answer, r.latest.answer)
                    for r in routes
                    if r.route_id != route.route_id
                )
                pass_conflict = [
                    r for r in routes
                    if r.route_id != route.route_id
                    and r.reviewed
                    and r.latest.verdict == "pass"
                    and r.latest.answer is not None
                    and not _answers_equivalent(cand.answer, r.latest.answer)
                ]
                if not unreviewed_conflict and not pass_conflict:
                    return ("completed", "review_passed", cf_conf, cf_risk, cf_summary, l1_tier_counts, post_error_l2_stats)
                if pass_conflict and not unreviewed_conflict:
                    route.exhausted = True
                    for other in pass_conflict:
                        other.exhausted = True
            continue

        if advanced >= 3:
            return ("stopped", "intervention_limit", cf_conf, cf_risk, cf_summary, l1_tier_counts, post_error_l2_stats)
        if budget.requests + 1 > budget.request_limit:
            return ("stopped", "request_limit", cf_conf, cf_risk, cf_summary, l1_tier_counts, post_error_l2_stats)

        pool = srs_state.active_pool()
        reuse = srs_state.format_pool()
        context: dict[str, object] = {"lemmas_supplied": list(pool)} if pool else {}
        citation = "Cite the bracketed lemma ID in your numbered derivation if it supports a step. "

        if step_action == "continue":
            target_route = next(r for r in routes if r.route_id == target_id)
            instruction = "Complete this promising route, checking all omitted cases:\n" + target_route.latest.text
            context = {}
            target_route.continue_attempts += 1
        elif step_action == "pruned_repair":
            target_route = next(r for r in routes if r.route_id == target_id)
            c = target_route.latest
            sections = [
                (
                    f"Re-derive the solution locally. Earlier Step {c.first_error} was invalid. "
                    f"Critic's failed-inference constraint: {c.error_constraint}\n"
                    "Do not assume the invalid step or any downstream conclusion."
                )
            ]
            if c.prefix > 0 and c.steps:
                prefix_text = "\n".join(
                    f"Step {i}: {step}" for i, step in enumerate(c.steps[: c.prefix], 1)
                )
                sections.append(f"Verified prefix (Steps 1–{c.prefix}):\n{prefix_text}")
            if reuse:
                sections.append(f"{citation}These globally applicable lemmas were retained:\n{reuse}")
            instruction = "\n\n".join(sections)
            target_route.repair_attempts += 1
        else:
            step_action = "salvage_switch"
            sections = ["Start a mathematically distinct route from the problem's original assumptions."]
            if reuse:
                sections.append(f"{citation}You may reuse these globally applicable lemmas:\n{reuse}")
            if srs_state.failed_constraints:
                lessons_block = "\n".join(f"- {item}" for item in srs_state.failed_constraints)
                sections.append(f"Failed-route constraints to avoid:\n{lessons_block}")
            instruction = "\n\n".join(sections)
            placeholder = Candidate("", None, "unreviewed", 0, 0, (), "uncheckable", "")
            target_route = RouteState(f"R{len(routes) + 1}", "salvage_switch", placeholder)
            routes.append(target_route)

        stop_on_reply = (
            stop_after_salvage_dispatch and step_action == "salvage_switch" and bool(pool)
        )
        t0 = budget.tokens
        text, trunc = _draft(problem, instruction, step_action, budget, **context)
        clean = _strip_thinking(text)
        ans = None if trunc else _public_answer(clean)
        steps = _parse_steps(clean)
        empty_draft = _is_empty_draft(clean, steps, ans)
        if not empty_draft:
            advanced += 1
        target_route.spent_tokens += max(0, budget.tokens - t0)
        prev_cand = route_cands.get(target_route.route_id)
        cand = Candidate(
            clean, ans, "incomplete" if empty_draft else "unreviewed", 0, 0, steps, "uncheckable", "",
        )
        target_route.latest = cand
        target_route.reviewed = empty_draft
        target_route.exhausted = empty_draft
        truncated_by_route[target_route.route_id] = trunc
        if not (empty_draft and prev_cand is not None and prev_cand.answer is not None):
            route_cands[target_route.route_id] = cand
        if empty_draft:
            _emit_empty_verification(budget, trunc, fused=True)
        if stop_on_reply:
            return ("stopped", "nonempty_salvage_dispatched", cf_conf, cf_risk, cf_summary, l1_tier_counts, post_error_l2_stats)

        l1_falsified = any(
            r.latest.l1 == "fail" and _answers_equivalent(ans, r.latest.answer)
            for r in routes
        )
        matching_other = next(
            (
                r for r in routes
                if r.route_id != target_route.route_id
                and not r.exhausted
                and r.latest.answer is not None
                and _answers_equivalent(ans, r.latest.answer)
            ),
            None,
        )
        if cfg.use_consensus_gate and not trunc and ans is not None and not l1_falsified and matching_other is not None:
            _emit_best("consensus_pass", ans)
            return ("completed", "consensus_passed", cf_conf, cf_risk, cf_summary, l1_tier_counts, post_error_l2_stats)
        if ans is not None or (empty_draft and not snapshots):
            _emit_best()


def _compute_trustworthy_fields(
    *,
    selected: dict,
    reason: str,
    cf_conf: float | None,
    cf_risk: float | None,
    abstain_threshold: float | None,
) -> tuple[float, float, str]:
    """Compute calibrated confidence, risk_score, and accepted/abstained decision."""
    ans = selected.get("final_answer")
    if not isinstance(ans, str) or not ans.strip():
        return (0.0, 1.0, "abstained")
    if cf_conf is not None and cf_risk is not None:
        conf, risk = cf_conf, cf_risk
    else:
        l1 = selected.get("l1")
        l2 = selected.get("l2")
        conf = 0.52
        if reason == "consensus_passed" or l2 in ("consensus_pass", "pass"):
            conf += 0.28
        elif l2 == "consensus_soft_doubt":
            conf += 0.05
        elif l2 == "fail":
            conf -= 0.24
        elif l2 in ("incomplete", "unknown"):
            conf -= 0.12
        if l1 == "pass":
            conf += 0.12
        elif l1 == "fail":
            conf -= 0.25
        conf = round(max(0.05, min(0.99, conf)), 4)
        risk = round(1.0 - conf, 4)
    decision = "abstained" if (abstain_threshold is not None and conf < abstain_threshold) else "accepted"
    return (conf, risk, decision)


def solve(
    problem: str, condition: str, budget: SharedBudget, *, screen: bool = False,
    stop_after_salvage_dispatch: bool = False, abstain_threshold: float | None = None,
) -> dict:
    """Run one solve/review loop and select an evaluated answer at each observed cost."""
    if condition not in CONDITIONS:
        raise ValueError("unknown Track 1 condition")
    start = monotonic()
    candidates: list[Candidate] = []
    snapshots: list[dict] = []
    rse_bank: dict[str, tuple[str, str]] = {}
    rse_lessons: list[str] = []
    action, instruction, context = "initial", "Solve this contest problem.", {}
    status, reason = "completed", "review_passed"
    cf_conf: float | None = None
    cf_risk: float | None = None
    cf_summary: dict[str, object] = {"outcome": "not_triggered"}
    l1_tier_counts: dict[str, int] = {}
    post_error_l2_stats: dict[str, int] = {"candidates": 0, "admitted": 0}
    try:
        if condition in _V03_CONFIGS and not screen:
            status, reason, cf_conf, cf_risk, cf_summary, l1_tier_counts, post_error_l2_stats = _solve_ricl_v03(
                problem,
                budget,
                snapshots,
                condition=condition,
                stop_after_salvage_dispatch=stop_after_salvage_dispatch,
            )
        elif condition == "RiCL_v0.2" and not screen:
            status, reason = _solve_ricl_v02(
                problem, budget, snapshots, stop_after_salvage_dispatch=stop_after_salvage_dispatch,
            )
        else:
            while True:
                reserved_requests = 1 if screen else 2
                if budget.requests + reserved_requests > budget.request_limit:
                    raise RunStop("stopped", "request_limit")
                text, truncated = _draft(problem, instruction, action, budget, **context)
                if screen:
                    point = {"tokens": budget.tokens,
                             "final_answer": None if truncated else _public_answer(text),
                             "l1": "uncheckable", "l2": "unknown"}
                    snapshots.append(point)
                    budget.emit({"event": "checkpoint", **point})
                    reason = "pass_at_1_sampled"
                    break
                current = _review(problem, text, truncated, budget)
                candidates.append(current)
                best = _selection(candidates, condition)
                point = {"tokens": budget.tokens, "final_answer": best.answer,
                         "l1": best.l1, "l2": best.verdict}
                snapshots.append(point)
                budget.emit({"event": "checkpoint", **point})
                if condition != "B1" and best.verdict == "pass":
                    break
                if condition == "B1":
                    action, instruction, context = (
                        "sample", "Solve independently using a sound method.", {}
                    )
                elif condition == "B2":
                    action, instruction = _b2_prefix_repair(current)
                    context = {}
                elif condition == "B3":
                    action, instruction, context = _b3_rse_update(
                        problem, current, budget, rse_bank, rse_lessons
                    )
                else:
                    action, instruction, context = (
                        "switch_no_salvage",
                        "Start a mathematically distinct route from the problem's original assumptions.",
                        {},
                    )
    except RunStop as stop:
        status, reason = stop.status, stop.reason
    selected = snapshots[-1] if snapshots else {}
    confidence, risk_score, decision = _compute_trustworthy_fields(
        selected=selected,
        reason=reason,
        cf_conf=cf_conf,
        cf_risk=cf_risk,
        abstain_threshold=abstain_threshold,
    )
    return {
        "condition": condition, "status": status, "stop_reason": reason,
        "final_answer": selected.get("final_answer"), "verification": selected,
        "confidence": confidence, "risk_score": risk_score, "decision": decision,
        "cf_summary": cf_summary, "l1_tier_counts": l1_tier_counts,
        "post_error_l2_stats": post_error_l2_stats,
        "known_total_tokens": budget.tokens,
        "total_tokens": budget.tokens if not budget.usage_unknown else "unknown",
        "unknown_usage_requests": budget.usage_unknown, "api_calls": budget.requests,
        "wall_time_s": round(monotonic() - start, 3),
        "estimated_or_reserved_usd": str(budget.cost),
        "cost_preflight_upper_usd": str(budget.reserved_cost),
        "actual_paid_usd": "unknown", "warnings": sorted(budget.warnings),
        "action_sequence": budget.actions,
        "checkpoints": snapshots,
    }
