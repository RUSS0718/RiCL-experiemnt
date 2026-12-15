# PACT Domain Invariants (`RiCL-woDAG-v2`)

Formal specification: [docs/METHOD_ALIGNMENT_PACT.md](docs/METHOD_ALIGNMENT_PACT.md). Mechanically enforced guardrails live in `tests/test_repo_guardrails.py`, `tests/test_pact_certification.py`, `.pre-commit-config.yaml`, and `.github/workflows/ci.yml`.

## Domain & Statistical Invariants

1. **Finite Bounded Verifier Scores:** Verifier weights must be finite reals in `[0, 1]` (never clamp `NaN`/`Inf` to `1.0`). Traces with `is_length_truncated`, `canonical_answer is None`, or `skip_prm=True` contribute `0` support while preserving denominator `K = len(traces)` under `full_tpcs`.
2. **Empty-Acceptance Risk:** When `n_accepted == 0`, `selective_risk` is `None` (`null/NA`), never `0.0`.
3. **Data-Independent `Fixed40` Grid & Upper Concave Hull:** Use `ricl_experiment.pact.certification` (`U_max = H / (H + m)`, `n_points >= 2`; hull anchor `("ABSTAIN_0", 0.0, 0.0)`, `cross >= -1e-12`).
4. **Zero Blind-Set Leakage:** Split strictly by `question_group_id`; never fit calibrators, tune hyperparameters, or select LTT thresholds on blind test sets; keep Random-K weight selection disjoint from risk certification.
5. **Read-Only Baseline & Empirical Honesty:** Never modify `results/track2-frozen200/`. Never fabricate metrics or hide negative outcomes.

## Windows & Live-Run Ergonomics

- Run Python via `.\.venv\Scripts\python.exe -B` (not the Windows Store stub); in PowerShell 5.1, put multi-line snippets in a scratch `.py` file rather than inline `python -c`.
- Before live API/GPU runs, probe active keys (`probe_active_sophnet_keys()` / `probe_active_tokenrhythm_keys()`), run `--pilot-n` preflight, and pin remote PRM servers to `transformers==4.51.3` with `--self-test`.
- Persist local experiment logs/summaries as compact structured text (JSON/JSONL/TSV or terse KV/tables), keeping prose only for chat replies or explicitly requested human docs.
