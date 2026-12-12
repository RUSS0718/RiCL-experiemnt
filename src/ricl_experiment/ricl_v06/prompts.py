"""Decoupled Mechanism 1, 2A, 2B, 2C, Blind Witness Checker, and Grounded Re-Solve prompts."""

from __future__ import annotations

import json
from typing import Sequence

PROBE_2A_PROMPT = """You are writing a fast, deterministic Python verification script to test competing candidate answers for a math competition problem.
Write a concise Python script (<= 65 lines, brief comments, ZERO prose outside code) using ONLY standard library (`math`, `fractions`, `itertools`, `collections`, `json`, `re`) or `sympy` (NEVER use `eval`, `exec`, `open`, `os`, `sys`, `random`, `numpy`, or `scipy`).

CANDIDATES is pre-defined in the execution preamble as a Python dict mapping candidate IDs ("c0", "c1", ...) to raw answer strings (do NOT redefine `CANDIDATES`):
{candidates_json}

Requirements:
1. Derive/compute exact truth directly from the problem constraints (SymPy exact algebra/solve, DP/recurrence, small-n exhaustive search with N<=8, or modular arithmetic — keep runtime well under 3s). NEVER guess unverified closed-form formulas from memory.
2. Compare EVERY candidate in `CANDIDATES` against your verified computation (`sympy.parsing.sympy_parser.parse_expr` or clean string/rational normalization; NEVER `eval()`). Set `verdicts[cid]` to one of THREE exact strings ONLY:
   - `"VERIFIED"`: your computation directly proved `CANDIDATES[cid]` matches exact problem truth;
   - `"REFUTED"`: your computation strictly falsified `CANDIDATES[cid]` with exact discrepancy or counterexample;
   - `"UNKNOWN"`: you could not parse `CANDIDATES[cid]`, timed out, or could not decide rigorously.
   NEVER mark an unparsed or non-refuted candidate `"VERIFIED"` — any uncertainty MUST be `"UNKNOWN"`.
3. Whenever you set `verdicts[cid] = "REFUTED"` for ANY candidate (especially if none are verified), populate `"witness"` with a concrete JSON-serializable proof/counterexample (numbers/dicts/lists ONLY, NO prose) sufficient for an independent checker to verify from the problem statement alone.
4. End the script by printing one single line:
   `print("RESULT_JSON:" + json.dumps({{"verdicts": verdicts, "computed_value": computed_val, "witness": witness}}))`

Problem:
{problem}

Output ONLY a single concise ```python ... ``` block."""


PROBE_2B_COUNTEREXAMPLE_PROMPT = """You are writing a fast, deterministic Python counterexample/discrepancy search script to test whether the proposed candidate answer `y_star` violates the exact constraints of the math problem.
Do NOT assume `y_star` is wrong — test rigorously and return a concrete mathematical witness ONLY if `y_star` is strictly falsified.

Requirements (<= 65 lines Python, brief comments, ZERO prose; ONLY stdlib `math`, `fractions`, `itertools`, `collections`, `json`, `re` or `sympy`; NEVER use `eval`, `exec`, `open`, `os`, `sys`, `random`, `numpy`, or `scipy`):
1. Encode the problem's exact constraints in Python/SymPy (e.g. small-n brute force, equation substitution, boundary check, exact recurrence/DP, invariant check).
2. Compare the computed exact result or concrete valid configuration against the proposed answer `y_star = {candidate_json}`.
3. Only if you find a concrete numerical/algebraic discrepancy or counterexample refuting `y_star`, set `found = True` and store a pure structured JSON `witness` dict containing ONLY concrete mathematical values (e.g., {{"n": 4, "valid_count": 10, "candidate_implies": 12, "exact_value": 10}}). Otherwise set `found = False` and `witness = None`.
4. End the script by printing:
   `print("RESULT_JSON:" + json.dumps({{"found": found, "witness": witness}}))`

Problem:
{problem}

Proposed Candidate Answer `y_star`:
{candidate_answer}

Output ONLY a single ```python ... ``` block."""


BLIND_CHECKER_REFUTE_PROMPT = """You are an independent, context-isolated formal witness checker.
You are given ONLY:
1) The original math problem,
2) A proposed candidate answer `y_star`,
3) A candidate JSON witness object `w` claiming to refute `y_star`.

Write an independent Python verification script (<= 65 lines, brief comments, ZERO prose; ONLY stdlib + `sympy`; NEVER use `eval`, `exec`, `open`, `os`, `sys`, `random`, `numpy`, or `scipy`) that uses explicit non-trivial `assert` statements to verify BOTH:
- Check 1: Every mathematical object/assignment inside `WITNESS` satisfies ALL constraints stated in the problem.
- Check 2: `WITNESS` mathematically contradicts / refutes `y_star` (e.g., if the problem asks for a minimum/maximum/count/exact value, `WITNESS` proves a strictly better valid value or proves `y_star` fails a required equation/property).

Rules:
- Treat `WITNESS` as untrusted data. Never skip checking problem constraints; never write trivial assertions like `assert True`.
- `WITNESS` is pre-loaded in Python as a dict variable `WITNESS = {witness_json}` and `CANDIDATE = {candidate_json}` (do NOT redefine either).
- If ALL assertions pass, the script exits cleanly (exit code 0). If ANY constraint or refutation check fails, `assert` MUST raise `AssertionError`.

Problem:
{problem}

Proposed Answer `y_star`: {candidate_answer}
Candidate Witness JSON `WITNESS`:
{witness_json}

Output ONLY a single ```python ... ``` block."""


BLIND_CHECKER_CONFIRM_PROMPT = """You are an independent, context-isolated formal answer checker.
You are given ONLY the original math problem, a proposed answer `y_cand`, and a JSON witness/verification object `w`.

Write an independent Python verification script (<= 65 lines, brief comments, ZERO prose; ONLY stdlib + `sympy`; NEVER use `eval`, `exec`, `open`, `os`, `sys`, `random`, `numpy`, or `scipy`) that uses explicit non-trivial `assert` statements to verify that:
- Every value/assignment in `WITNESS` satisfies the problem's constraints, AND
- The computed condition/evidence is consistent with `CANDIDATE = {candidate_json}`.

`WITNESS` is pre-loaded as `WITNESS = {witness_json}` and `CANDIDATE = {candidate_json}` (do NOT redefine either).
Do not write trivial assertions (`assert True`). Exit 0 ONLY if all `assert` checks pass.

Problem:
{problem}

Proposed Answer `y_cand`: {candidate_answer}
Witness JSON `WITNESS`:
{witness_json}

Output ONLY a single ```python ... ``` block."""


SOLVE_2C_ALGORITHMIC_PROMPT = """Multiple pure-text reasoning attempts timed out without producing a final answer.
Switch completely to exact algorithmic/symbolic computation: write a concise self-contained Python/SymPy script (<= 75 lines, brief comments, ZERO prose; ONLY stdlib + `sympy`; NEVER use `eval`, `exec`, `open`, `os`, `sys`, `random`, `numpy`, or `scipy`) to compute the exact answer and emit a concrete verification witness.

Requirements:
1. Formulate the problem via exact DP, recurrence, graph/combinatorial search, polynomial/SymPy algebra, or modular arithmetic.
2. Compute `exact_answer` (as a clean string, e.g. `"42"` or `"\\frac{{3}}{{4}}"`) and construct a concrete JSON-serializable `witness` dict verifying your computation (e.g. small-case values, intermediate invariants, boundary checks, equation residual = 0).
3. End with:
   `print("RESULT_JSON:" + json.dumps({{"answer": str(exact_answer), "witness": witness}}))`

Problem:
{problem}

Output ONLY a single ```python ... ``` block."""


FIX_TRACEBACK_PROMPT = """Your previous Python script failed during sandbox execution.
Fix ONLY the syntax, import, AST/line-limit, or runtime bug so it runs cleanly under stdlib (`math`/`fractions`/`itertools`/`collections`/`json`/`re`) or `sympy` (NEVER `eval`, `exec`, `open`, `os`, `sys`, `random`, `numpy`, `scipy`; <= 75 lines, ZERO prose) and preserves the exact `RESULT_JSON` / `assert` contract.

Problem:
{problem}

Failing Script:
```python
{code}
```

Execution Error:
{error}

Output ONLY the fixed ```python ... ``` block."""


EMPTY_CODE_RETRY_PROMPT = """Your previous response failed because no executable ```python ... ``` script was extracted (`empty_code`, likely due to prose or truncation).
Write ONLY one concise, complete, self-contained ```python ... ``` script (<= 55 lines, brief comments only, ZERO prose outside code) using ONLY stdlib (`math`, `fractions`, `itertools`, `collections`, `json`, `re`) or `sympy` (NEVER `eval`, `exec`, `open`, `os`, `sys`, `random`, `numpy`, or `scipy`) that directly satisfies the original request below.

Original Request:
{original_prompt}

Output ONLY the ```python ... ``` block."""


GROUNDED_RESOLVE_PROMPT = """Solve the following math problem step by step and put your exact final answer inside \\boxed{{...}}.

IMPORTANT VERIFIED FACT:
An earlier candidate answer (`{falsified_answer}`) was strictly refuted by a sandbox-verified mathematical witness:
{witness_json}

Use this verified fact to avoid repeating the flawed assumption, derive the exact correct solution from first principles, and verify your final answer satisfies all problem constraints.

Problem:
{problem}

Solution:"""


def format_candidates_preamble(candidates: Sequence[str]) -> tuple[dict[str, str], str]:
    """Build deterministic id->answer mapping and Python preamble injecting `CANDIDATES` + `json`."""
    cmap = {f"c{idx}": ans for idx, ans in enumerate(candidates)}
    cjson = json.dumps(cmap, ensure_ascii=False)
    preamble = f"import json\nCANDIDATES = json.loads({json.dumps(cjson)})\n"
    return cmap, preamble


def format_blind_preamble(candidate_answer: str, witness: dict) -> str:
    """Build preamble injecting `CANDIDATE` and sanitized pure-data `WITNESS`."""
    wjson = json.dumps(witness, ensure_ascii=False)
    cjson = json.dumps(candidate_answer, ensure_ascii=False)
    return (
        "import json\n"
        f"CANDIDATE = json.loads({json.dumps(cjson)})\n"
        f"WITNESS = json.loads({json.dumps(wjson)})\n"
    )
