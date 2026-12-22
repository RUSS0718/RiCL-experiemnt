# SharpPar Domain Invariants

Specs & crosswalk: [docs/PAPER_STORY_SHARPPAR.md](docs/PAPER_STORY_SHARPPAR.md) · [docs/METHOD_ALIGNMENT_SHARPPAR.md](docs/METHOD_ALIGNMENT_SHARPPAR.md). Guardrails: [tests/test_repo_guardrails.py](tests/test_repo_guardrails.py), [tests/test_pact_certification.py](tests/test_pact_certification.py), `.pre-commit-config.yaml`, `.github/workflows/ci.yml`.

## Scope & Statistical Invariants

1. **Main Line & Naming:** Focus on **Sharp Bound on Overshoot-Free Parallelism** ($d^*$, $b^*$), **`SharpPar`** DP round optimality, external stopping compilation (`VoteLock`/`ASC`/`ESC-Sliding`/`ReASC`/`CISC`), `DeepConf` composition, and $\text{Static-Safe}\le\text{Leader-Safe}\le\mathbf{SharpPar}$ transitions. Use spec §5 formal names; leave `_archive_legacy_versions/` untouched.
2. **Zero-Overshoot Contract:** `SharpPar` (`src/sharppar/parallel/sharp_parallel.py`, `src/sharppar/parallel/wp21_theory_unification.py`) requires `0` `Serial-Exact` mismatches and `0` overshoot calls on pad-free horizons (`padded_slot_accessed_problems == 0`).
3. **Causal Bounded Weights:** Finite reals in `[0, 1]`, no future-suffix leakage (never clamp `NaN`/`Inf` to `1.0`). Truncated, unextracted, or `skip_prm=True` traces contribute `0` support while preserving denominator `K`.
4. **Risk & Read-Only Hygiene:** When `n_accepted == 0`, `selective_risk` is `None` (`NA`), never `0.0`. Use `Fixed40` grids and `question_group_id`-disjoint splits. Never modify `results/track2-frozen200/` or hide negative results.

## Execution & Logging

- Run `.\.venv\Scripts\python.exe -B` (scratch `.py` files on PowerShell 5.1); run `pytest` and `ruff` before reporting.
- Lock protocol/pilot gates before blind live runs; pin PRM servers to `transformers==4.51.3` with `--self-test`.
- Persist logs/summaries as compact JSON/JSONL/TSV; reserve prose for chat and human docs.
