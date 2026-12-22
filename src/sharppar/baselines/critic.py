"""1:1 reproduction of CRITIC (ICLR 2024, microsoft/ProphetNet/tree/master/CRITIC)."""

from __future__ import annotations

import re
from typing import Any

from .api_client import BaselineChatClient
from .executor import execute_answer_var

# Adapted faithfully from CRITIC/prompts/gsm8k/critic.md (preserving all 3 canonical self-critique examples)
CRITIC_PROGRAM_FEWSHOT = """Question: Janet hires six employees. Four of them are warehouse workers who make $15/hour, and the other two are managers who make $20/hour. Janet has to pay 10% of their worker's salaries in FICA taxes. If everyone works 25 days a month and 8 hours a day, how much does Janet owe total for their wages and taxes for one month?
```python
num_of_warehouse_workers = 4
num_of_managers = 2
wage_of_warehouse_workers = 15
wage_of_managers = 20
num_of_days = 25
num_of_hours = 8
total_hours = num_of_days * num_of_hours
total_wage = num_of_warehouse_workers * wage_of_warehouse_workers * total_hours + num_of_managers * wage_of_managers * total_hours
answer = total_wage * 1.1
```
Execution: Done
Output: answer = 22000.0

What's the problem with the above code?

1. The total wages and taxes should be positive, 22000 > 0, it's reasonable.
2. Let's check the code line by line:
- The counts, hourly wages, total hours (25 * 8 = 200), total wages, and 10% tax multiplier (1.1) all match the problem statement.
Overall, the code understood the meaning of the question correctly and did not miss any information, and the answer 22000 is reasonable.

Here's a better solution:
```python
num_of_warehouse_workers = 4
num_of_managers = 2
wage_of_warehouse_workers = 15
wage_of_managers = 20
num_of_days = 25
num_of_hours = 8
total_hours = num_of_days * num_of_hours
total_wage = num_of_warehouse_workers * wage_of_warehouse_workers * total_hours + num_of_managers * wage_of_managers * total_hours
answer = total_wage * 1.1
```

---

Question: A farmer has twice as many pigs as cows, and 4 more cows than goats.  If the farmer has 56 animals total, how many pigs does he have?
```python
num_of_pigs = 2 * num_of_cows
num_of_cows = number_of_goats + 4
num_of_animals = 56
number_of_goats = (num_of_animals - 4) / 3
num_of_cows = (number_of_goats + 4) * 2
answer = num_of_cows
```
Execution: NameError: name 'num_of_cows' is not defined
Output: answer = None

What's the problem with the above code?

1. The above code causes the "NameError" because it uses the variable `num_of_cows` before it is defined.
2. Let's solve the equations properly: x goats, (4+x) cows, 2(4+x) pigs, total 4x + 12 = 56 -> x = 11.

Here's a better solution:
```python
num_of_goats = 11
num_of_cows = num_of_goats + 4
num_of_pigs = 2 * num_of_cows
answer = num_of_pigs
```

---

Question: Ann, Bill, Cate, and Dale each buy personal pan pizzas cut into 4 pieces. If Bill and Dale eat 50% of their pizzas and Ann and Cate eat 75% of the pizzas, how many pizza pieces are left uneaten?
```python
num_of_pieces_per_pizza = 4
num_of_pizza = 4
num_of_pieces = num_of_pieces_per_pizza * num_of_pizza
num_of_pieces_eaten_by_bill_and_dale = num_of_pieces * 0.5
num_of_pieces_eaten_by_ann_and_cate = num_of_pieces * 0.75
answer = num_of_pieces - num_of_pieces_eaten_by_bill_and_dale - num_of_pieces_eaten_by_ann_and_cate
```
Execution: Done
Output: answer = -4.0

What's the problem with the above code?

1. The number of pizza pieces left uneaten should be a positive integer, -4.0 < 0, so the answer is not reasonable.
2. According to the question, each person only eats their own personal pan pizza (2 pizzas * 4 = 8 pieces per pair), not 50% and 75% of all 16 pieces.

Here's a better solution:
```python
num_of_pieces_per_pizza = 4
num_of_pizza_per_person = 1
num_of_pieces_eaten_by_bill_and_dale = 2 * num_of_pizza_per_person * num_of_pieces_per_pizza * 0.5
num_of_pieces_eaten_by_ann_and_cate = 2 * num_of_pizza_per_person * num_of_pieces_per_pizza * 0.75
total_pieces = 4 * num_of_pizza_per_person * num_of_pieces_per_pizza
answer = total_pieces - num_of_pieces_eaten_by_bill_and_dale - num_of_pieces_eaten_by_ann_and_cate
```
"""

_PY_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _extract_code(text: str) -> str:
    raw = (text or "").strip()
    m = _PY_BLOCK_RE.findall(raw)
    if m:
        return m[-1].strip()
    if raw.startswith("```python"):
        raw = raw[len("```python") :].strip()
    elif raw.startswith("```"):
        raw = raw[3:].strip()
    if raw.endswith("```"):
        raw = raw[:-3].strip()
    return raw


def _remove_comments(code: str) -> str:
    lines = [ln for ln in (code or "").splitlines() if not ln.lstrip().startswith("#")]
    return "\n".join(lines).strip()


def run_critic(
    problem: str,
    client: BaselineChatClient,
    *,
    max_iter: int = 4,
    max_tokens: int = 32768,
    temperature: float = 0.0,
    timeout_s: float = 10.0,
    stop_on_no_change: bool = True,
) -> dict[str, Any]:
    """Run 1:1 CRITIC (ICLR 2024): Iter-0 PoT -> up to `max_iter` tool-interactive critique/revision cycles."""
    init_prompt = (
        "Write ONE self-contained Python/SymPy program to solve the following contest math problem.\n"
        "Set the variable `answer` to the exact final answer (using integers, SymPy Rational/sqrt/pi, or formatted string matching the question).\n"
        "Output ONLY a ```python ... ``` block.\n\n"
        f"Question: {problem.strip()}\n"
    )
    rep0 = client.complete_messages(
        [{"role": "user", "content": init_prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
        action="critic_iter_0_pot",
    )
    code0 = _extract_code(rep0.text)
    pred0, report0 = execute_answer_var(code0, timeout_s=timeout_s)
    client.emit({
        "event": "critic_exec",
        "iter": 0,
        "ok": pred0 is not None and report0 == "Done",
        "pred": pred0,
        "report": report0[:240],
    })

    codes: list[str] = [code0]
    preds: list[str | None] = [pred0]
    reports: list[str] = [report0]
    iterations: list[dict[str, Any]] = [
        {"iter": 0, "pred": pred0, "report": report0[:240], "corrected": False, "code_len": len(code0)},
    ]

    for itr in range(1, max_iter + 1):
        # Exact CRITIC base_idx walk-back: criticize the latest non-None prediction (or iter 0 if all None)
        base_idx = itr - 1
        while base_idx > 0 and preds[base_idx] is None:
            base_idx -= 1

        prev_code_clean = _remove_comments(codes[base_idx]) or codes[base_idx]
        context = (
            f"Question: {problem.strip()}\n"
            f"```python\n{prev_code_clean}\n```\n"
            f"Execution: {reports[base_idx]}\n"
            f"Output: answer = {preds[base_idx]}\n\n"
            "What's the problem with the above code?\n"
        )
        critique_prompt = (
            f"{CRITIC_PROGRAM_FEWSHOT}\n---\n\n{context}\n"
            "Analyze the code and its real execution output above line by line. "
            "Do NOT write the revised code block yet; stop after stating the diagnosis."
        )
        rep_c = client.complete_messages(
            [{"role": "user", "content": critique_prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
            action=f"critic_iter_{itr}_critique",
        )
        critique_txt = (rep_c.text or "").strip()
        if "Here's a better solution:" in critique_txt:
            critique_txt = critique_txt.split("Here's a better solution:")[0].strip()

        revise_prompt = (
            f"{CRITIC_PROGRAM_FEWSHOT}\n---\n\n{context}\n"
            f"{critique_txt}\n\n"
            "Here's a better solution:\n"
            "Write the complete self-contained Python/SymPy program setting `answer` to the exact final answer. "
            "Output ONLY a ```python ... ``` block."
        )
        rep_r = client.complete_messages(
            [{"role": "user", "content": revise_prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
            action=f"critic_iter_{itr}_revise",
        )
        new_code = _extract_code(rep_r.text)
        if not new_code.strip() or new_code.strip() == codes[base_idx].strip():
            corrected = False
            new_code = codes[base_idx]
            new_pred = preds[base_idx]
            new_report = reports[base_idx]
        else:
            corrected = True
            new_pred, new_report = execute_answer_var(new_code, timeout_s=timeout_s)

        client.emit({
            "event": "critic_exec",
            "iter": itr,
            "base_idx": base_idx,
            "corrected": corrected,
            "ok": new_pred is not None and new_report == "Done",
            "pred": new_pred,
            "report": new_report[:240],
        })
        codes.append(new_code)
        preds.append(new_pred)
        reports.append(new_report)
        iterations.append({
            "iter": itr,
            "base_idx": base_idx,
            "corrected": corrected,
            "pred": new_pred,
            "report": new_report[:240],
            "critique_excerpt": critique_txt[:400],
            "empty_critique": len(critique_txt) == 0,
        })
        if stop_on_no_change and not corrected and new_pred is not None and new_report == "Done":
            break

    # Final answer = latest non-None prediction (mirroring CRITIC's latest valid state)
    final_idx = len(preds) - 1
    while final_idx > 0 and preds[final_idx] is None:
        final_idx -= 1
    final_answer = preds[final_idx]
    valid_preds = [p for p in preds if p is not None]
    agree_cnt = sum(1 for p in valid_preds if final_answer is not None and p == final_answer)
    confidence = round(agree_cnt / len(preds), 6) if final_answer is not None else 0.0
    flipped_from_init = bool(final_answer is not None and pred0 != final_answer)

    return {
        "method": "CRITIC",
        "final_answer": final_answer,
        "confidence": confidence,
        "init_answer": pred0,
        "init_report": report0[:240],
        "final_report": reports[final_idx][:240],
        "flipped_from_init": flipped_from_init,
        "n_corrections": sum(1 for it in iterations if it.get("corrected")),
        "iterations": iterations,
        "total_tokens": client.ledger.total_tokens,
        "input_tokens": client.ledger.input_tokens,
        "output_tokens": client.ledger.output_tokens,
        "reasoning_tokens": client.ledger.reasoning_tokens,
        "api_calls": client.ledger.api_calls,
        "wall_time_s": round(client.ledger.wall_time_s, 3),
    }
