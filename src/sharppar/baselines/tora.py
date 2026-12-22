"""1:1 reproduction of ToRA (ICLR 2024, microsoft/ToRA) multi-turn Tool-Integrated Reasoning."""

from __future__ import annotations

import re
from typing import Any

from ..evaluation.answer import extract_final_answer
from .api_client import BaselineChatClient
from .executor import execute_stdout

TORA_GUIDELINES = (
    "Integrate step-by-step reasoning and Python code to solve math problems using the following guidelines:\n\n"
    "- Analyze the question and write functions to solve the problem; the function should not take any arguments.\n"
    "- Present the final result in LaTeX using a `\\boxed{}` without any units.\n"
    "- Utilize the `pi` symbol and `Rational` from Sympy for $\\pi$ and fractions, and simplify all fractions and square roots without converting them to decimal values.\n"
)

# Exact 5 few-shot examples from microsoft/ToRA/src/prompts/tora/math.md
TORA_FEW_SHOT_EXAMPLES = """Here are some examples you may refer to:

---

Question: Convert the point $(0, -3 \\sqrt{3}, 3)$ in rectangular coordinates to spherical coordinates.  Enter your answer in the form $(\\rho,\\theta,\\phi),$ where $\\rho > 0,$ $0 \\le \\theta < 2 \\pi,$ and $0 \\le \\phi \\le \\pi.$

Solution:
To convert the point $(x, y, z)$ in rectangular coordinates to spherical coordinates $(\\rho, \\theta, \\phi)$, we use the following formulas:
1. $\\rho = \\sqrt{x^2 + y^2 + z^2}$
2. $\\theta = \\arctan{\\frac{y}{x}}$
3. $\\phi = \\arccos{\\frac{z}{\\rho}}$

Let's write a function:

```python
from sympy import sqrt, atan2, acos, pi

def rectangular_to_spherical():
    x, y, z = 0, -3*sqrt(3), 3
    rho = sqrt(x**2 + y**2 + z**2)
    theta = atan2(y, x)
    phi = acos(z/rho)
    return rho, theta, phi

spherical_coordinates = rectangular_to_spherical()
print(spherical_coordinates)
```
```output
(6, -pi/2, pi/3)
```

The required form of the answer is $(\\rho, \\theta, \\phi)$, where $\\rho > 0$, $0 \\le \\theta < 2\\pi$, and $0 \\le \\phi \\le \\pi$. Since our initial output has $\\theta = -\\pi/2$, which doesn't meet the condition for $\\theta$, we add $2\\pi$ to adjust its value.

Hence, the spherical coordinates for the point $(0, -3\\sqrt{3}, 3)$ are $\\boxed{(6, \\frac{3\\pi}{2}, \\frac{\\pi}{3})}$.

---

Question: Compute $1011_2 + 101_2 - 1100_2 + 1101_2$.  Express your answer in base 2.

Solution:
Let's write a single python function for binary computation:

```python
def binary_sum_diff():
    # Convert binary to decimal
    num1 = int("1011", 2)
    num2 = int("101", 2)
    num3 = int("1100", 2)
    num4 = int("1101", 2)

    # Perform the operations
    result = num1 + num2 - num3 + num4

    # Convert the result back to binary
    result_binary = format(result, "b")

    return result_binary

result = binary_sum_diff()
print(result)
```
```output
10001
```
The answer expressed in base 2 is $\\boxed{10001_2}$.

---

Question: Find the matrix that corresponds to projecting onto the vector $\\begin{pmatrix} 2 \\\\ -3 \\end{pmatrix}.$

Solution:
```python
from sympy import Matrix, simplify

def projection_matrix():
    v = Matrix([2, -3])

    # Calculate the projection matrix
    P = (v * v.T) / (v.T * v)[0]

    # Simplify the elements
    P = P.applyfunc(simplify)

    return P

result = projection_matrix()
print(result)
```
```output
Matrix([[4/13, -6/13], [-6/13, 9/13]])
```

The matrix is $\\boxed{\\begin{pmatrix} \\frac{4}{13} & -\\frac{6}{13} \\\\ -\\frac{6}{13} & \\frac{9}{13} \\end{pmatrix}}.$

---

Question: Solve the inequality
\\[\\frac{x^2 - 25}{x + 5} < 0.\\]

Solution:
Let's use `sympy` to solve the inequality:

```python
from sympy import symbols, simplify
from sympy.solvers.inequalities import solve_univariate_inequality
from sympy.core.relational import StrictLessThan

def solve_inequality():
    x = symbols('x')
    expression = (x**2 - 25) / (x + 5)
    inequality = StrictLessThan(expression, 0)
    solution = solve_univariate_inequality(inequality, x, relational=False)
    simplified_solution = simplify(solution)
    
    return simplified_solution

result = solve_inequality()
print(result)
```
```output
Union(Interval.open(-oo, -5), Interval.open(-5, 5))
```
The answer is $\\boxed{(-\\infty,-5)\\cup(-5,5)}$

---

Question: In the figure, triangles $ABC$ and $BCD$ are equilateral triangles. What is the value of $AD \\div BC$ when expressed in simplest radical form?

Solution:
```python
from sympy import Rational, sqrt, simplify

def ad_divided_by_bc():
    x = Rational(1, 1)  # Side length of equilateral triangles
    ad_squared = 2 * x**2 * (1 + Rational(1, 2))
    ad = sqrt(ad_squared)
    bc = x
    simplified_ratio = simplify(ad / bc)
    return simplified_ratio

result = ad_divided_by_bc()
print(result)
```
```output
sqrt(3)
```
The value of $AD \\div BC$ is $\\boxed{\\sqrt{3}}$.
"""

_PY_BLOCK_RE = re.compile(r"```(?:python|py)\b[^\n]*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def build_tora_prompt(problem: str) -> str:
    """Build exact ToRA few-shot math prompt."""
    return f"{TORA_GUIDELINES}\n{TORA_FEW_SHOT_EXAMPLES}\n---\n\nQuestion: {problem.strip()}\n\nSolution:"


def _split_first_python_block(text: str) -> tuple[str, str] | None:
    """Return `(truncated_assistant_text_at_block_end, code)` if a Python block exists."""
    m = _PY_BLOCK_RE.search(text or "")
    if not m:
        return None
    return text[: m.end()].rstrip(), m.group(1).strip()


def compose_cumulative_program(history: list[tuple[str, bool]], new_code: str) -> str:
    """Compose cumulative program matching `ToRA` / `Qwen2.5-Math` `extract_program` semantics."""
    program_list: list[str] = []
    import_lines: list[str] = []
    for code, ok in history:
        if ok:
            # Strip top-level print() from earlier successful blocks so only current output prints.
            stripped = "\n".join(
                ln for ln in code.splitlines() if not ln.lstrip().startswith("print(")
            )
            if stripped.strip():
                program_list.append(stripped)
        else:
            for ln in code.splitlines():
                s = ln.lstrip()
                if s.startswith(("import ", "from ")) and s not in import_lines:
                    import_lines.append(s)
    program_list.append(new_code)
    if import_lines:
        program_list[0] = "\n".join(import_lines) + "\n" + program_list[0]
    return "\n".join(program_list)


def run_repl_rollout(
    prompt: str,
    client: BaselineChatClient,
    *,
    action_prefix: str = "tora",
    max_func_call: int = 4,
    max_tokens: int = 32768,
    temperature: float = 0.0,
    top_p: float = 1.0,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Run one multi-turn ToRA / Qwen2.5-Math TIR REPL rollout with anti-hallucination guard."""
    messages: list[dict[str, str]] = [{"role": "user", "content": prompt}]
    history: list[tuple[str, bool]] = []
    turns: list[dict[str, Any]] = []
    exec_count = 0
    exec_ok_count = 0
    saw_error_then_fixed = False
    had_prev_error = False
    hallucinated_guard_count = 0
    nudged = False
    final_answer: str | None = None
    last_text = ""

    for turn_idx in range(max_func_call + 1):
        is_wrapup = turn_idx == max_func_call
        reply = client.complete_messages(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=["```output\n", "```output"] if not is_wrapup else None,
            action=f"{action_prefix}_turn_{turn_idx + 1}",
        )
        raw_text = (reply.text or "").rstrip()
        last_text = raw_text

        # Only execute a new code block when NOT in wrap-up turn and when a code block is present
        split = None if is_wrapup else _split_first_python_block(raw_text)
        if split is not None:
            truncated_text, code = split
            # Guard: if model already wrote \boxed{} BEFORE the code block (rare), treat as complete only if no code needed
            boxed_before = extract_final_answer(raw_text[: raw_text.find("```")])
            if boxed_before is not None and "\\boxed" in raw_text[: raw_text.find("```")]:
                final_answer = boxed_before
                turns.append({"turn": turn_idx + 1, "code_executed": False, "answer": final_answer})
                break

            full_prog = compose_cumulative_program(history, code)
            stdout_txt, report = execute_stdout(full_prog, timeout_s=timeout_s)
            ok = report == "Done"
            if not ok and full_prog != code:
                # If cumulative context failed, test standalone block cleanly (chat models often emit self-contained scripts)
                stdout_s, report_s = execute_stdout(code, timeout_s=timeout_s)
                if report_s == "Done" or (
                    ("IndentationError" in report or "SyntaxError" in report)
                    and "IndentationError" not in report_s
                    and "SyntaxError" not in report_s
                ):
                    stdout_txt, report, ok = stdout_s, report_s, (report_s == "Done")
            exec_count += 1
            if ok:
                exec_ok_count += 1
                if had_prev_error:
                    saw_error_then_fixed = True
            else:
                had_prev_error = True
            history.append((code, ok))
            exec_result = stdout_txt if (ok and stdout_txt) else (report if not ok else "(no stdout output)")
            had_hallucinated = "```output" in raw_text or "\\boxed" in raw_text[len(truncated_text) :]
            if had_hallucinated:
                hallucinated_guard_count += 1
            client.emit({
                "event": f"{action_prefix}_exec",
                "turn": turn_idx + 1,
                "ok": ok,
                "report": report[:240],
                "stdout_len": len(stdout_txt),
                "had_hallucinated_output": had_hallucinated,
            })
            turns.append({
                "turn": turn_idx + 1,
                "code_executed": True,
                "code": code,
                "ok": ok,
                "report": report[:240],
                "stdout": stdout_txt[:1500],
            })
            messages.append({"role": "assistant", "content": truncated_text})
            if turn_idx == max_func_call - 1:
                obs = (
                    f"```output\n{exec_result}\n```\n"
                    "Reach max function call limit. Based on the real execution output above, "
                    "conclude your derivation now and present the exact final answer in \\boxed{}."
                )
            else:
                obs = f"```output\n{exec_result}\n```"
            messages.append({"role": "user", "content": obs})
            last_text = truncated_text
            continue

        # No code block executed on this turn
        ans = extract_final_answer(raw_text)
        turns.append({
            "turn": turn_idx + 1,
            "code_executed": False,
            "finish_reason": reply.finish_reason,
            "answer": ans,
        })
        if ans is not None:
            final_answer = ans
            break
        if reply.finish_reason == "length" or not raw_text:
            break
        if turn_idx < max_func_call and not nudged:
            nudged = True
            messages.append({"role": "assistant", "content": raw_text})
            messages.append({
                "role": "user",
                "content": "Continue and provide your final answer enclosed in \\boxed{}.",
            })
        else:
            break

    return {
        "final_answer": final_answer,
        "text": last_text,
        "turns": turns,
        "exec_count": exec_count,
        "exec_ok_count": exec_ok_count,
        "saw_error_then_fixed": saw_error_then_fixed,
        "hallucinated_guard_count": hallucinated_guard_count,
        "truncated_no_answer": bool(final_answer is None and any(t.get("finish_reason") == "length" for t in turns)),
        "total_tokens": client.ledger.total_tokens,
        "input_tokens": client.ledger.input_tokens,
        "output_tokens": client.ledger.output_tokens,
        "reasoning_tokens": client.ledger.reasoning_tokens,
        "api_calls": client.ledger.api_calls,
        "wall_time_s": round(client.ledger.wall_time_s, 3),
    }


def run_tora(
    problem: str,
    client: BaselineChatClient,
    *,
    max_func_call: int = 4,
    max_tokens: int = 32768,
    temperature: float = 0.0,
    top_p: float = 1.0,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Run 1:1 ToRA (ICLR 2024) single-trajectory multi-turn tool-integrated solve."""
    prompt = build_tora_prompt(problem)
    res = run_repl_rollout(
        prompt,
        client,
        action_prefix="tora",
        max_func_call=max_func_call,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        timeout_s=timeout_s,
    )
    res["method"] = "ToRA"
    res["confidence"] = 1.0 if (res["final_answer"] and res["exec_ok_count"] > 0) else (0.5 if res["final_answer"] else 0.0)
    return res
