# PACT — Exact Stopping & Risk-Controlled Adaptive Test-Time Scaling

**Working Paper** · *Who Wins, and Should We Answer? Exact Stopping and Risk-Controlled Adaptive Sampling for LLM Reasoning* (`main` · WP-16 & WP-17 Closeout)

- **Paper Narrative:** [docs/PAPER_STORY_PACT.md](docs/PAPER_STORY_PACT.md)
- **Method & Proofs:** [docs/METHOD_ALIGNMENT_PACT.md](docs/METHOD_ALIGNMENT_PACT.md)
- **WP-17 Closeout & Hypotheses:** [docs/WP17_CLOSEOUT_PACT.md](docs/WP17_CLOSEOUT_PACT.md)
- **PR #80 → WP-16 Audit Ledger:** [docs/PR80_AUDIT_PACT.md](docs/PR80_AUDIT_PACT.md)
- **Primary Result Reports:** [WP-16](results/pact_wp16/PACT_WP16_REPORT.md) · [WP-16 Budget & Queue](results/pact_wp16/PACT_WP16_MODERN_BUDGET_QUEUE_REPORT.md) · [B3 v3 Live 5-Arm](results/pact_b3_v3_randomized_live/PACT_B3_V3_5ARM_REPORT.md) · [WP-17 Stage 2 Confirmatory](results/pact_wp17/stage2_confirmatory/STAGE2_CONFIRMATORY_REPORT.md)

## Core Thesis

In selective LLM test-time scaling, **winner lock** ($D_t$) and **selective acceptance** ($J_t$) decouple along a trajectory: reachable upper bounds ($W_1(K_t) + H - K_t < T$) allow zero-loss early abstention before any winner locks ($J_t = 1, \neg D_t$), whereas a locked winner may still require additional verification to cross the selective threshold ($\neg J_t, D_t = 1$). Core certified utilities live in `src/ricl_experiment/pact/`.

## Offline Reproduction & Verification (`0` API / `0` GPU)

```powershell
# 1. Sync environment, run full offline unit + guardrail tests, and lint guarded modules
uv sync --frozen
$env:OPENBLAS_NUM_THREADS = "1"; $env:OMP_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -B -m pytest -q
.\.venv\Scripts\python.exe -B -m ruff check src/ricl_experiment/pact/__init__.py src/ricl_experiment/pact/certification.py src/ricl_experiment/pact/support.py tests/test_pact_certification.py tests/test_repo_guardrails.py

# 2. Run built-in mock self-tests and PRM CPU sanity check
.\.venv\Scripts\python.exe -B scripts\run_pact_wp16_suite.py --self-test
.\.venv\Scripts\python.exe -B scripts\colab_l4_prm_service.py --self-test
.\.venv\Scripts\python.exe -B scripts\run_pact_b3_v3_randomized_live.py --dry-run-mock
.\.venv\Scripts\python.exe -B scripts\run_pact_b3_v3_modern_arms.py --dry-run-mock

# 3. Regenerate WP-16 confirmatory & budget/queue suites offline
.\.venv\Scripts\python.exe -B scripts\run_pact_wp16_suite.py --stage all
.\.venv\Scripts\python.exe -B -W ignore::SyntaxWarning scripts\run_pact_wp16_modern_budget_and_queue.py
```

Live API scripts read provider credentials strictly from environment variables (`API_KEY_GUO`, `SO_1`..`SO_11`, `JIYUAN_1..2`, `PRM_AUTH_TOKEN`). `results/track2-frozen200/` is strictly read-only and guarded in CI and pre-commit.
