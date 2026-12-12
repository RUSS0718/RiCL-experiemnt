# Agent Entry Points — PACT (`RiCL-experiemnt` · `feat/pact-architecture`)

## Single Source of Truth (PACT v3)

- **Paper Story & Verified Claims:** [docs/PAPER_STORY_PACT.md](docs/PAPER_STORY_PACT.md) (*Escalate When Necessary, Prune When Futile: Risk-Controlled Adaptive Test-Time Scaling for LLM Reasoning*).
- **Formal Method & Statistical Specification:** [docs/METHOD_ALIGNMENT_PACT.md](docs/METHOD_ALIGNMENT_PACT.md) (Lemma 1 + Theorem 1 Universal Exact Futility Pruning, Theorem 2 Beta(0,m) / DoF-Power Trade-off, Remark 3 Selective-Risk FST Cold-Start Trap, strictly data-independent `Fixed40` LTT grid, and disjoint-pilot `Split_FST_Fixed40`).
- **Project Overview & Reproduction CLI:** [README.md](README.md) and [docs/README.md](docs/README.md).
- **Core Package:** `src/ricl_experiment/pact/` (`router.py`, `verifier.py`, `support.py`, `calibration_posthoc.py`, `baselines.py`, `evaluation.py`) + compatibility layer `src/ricl_experiment/wodag_v2/`.

## Governance & Non-Negotiable Rules

1. **Read-Only Frozen Baseline:** NEVER modify or delete `results/track2-frozen200/`.
2. **Zero Leakage & Statistical Validity:**
   - Never fit post-hoc calibrators, select LTT thresholds, or tune hyperparameters on target blind test sets.
   - Always group-split by `question_group_id`.
   - Use strictly data-independent LTT candidate grids (`Fixed40`, upper bound $U_{\max} = K_L / (K_L + m)$) for primary claims, and disjoint pilot splits (`Split_FST_Fixed40`) for warm-start FST.
   - Upper concave hull iso-cost frontiers MUST use `cross >= -1e-12` with the always-feasible `("ABSTAIN_0", 0.0, 0.0)` anchor.
3. **Offline Reproducibility:** All primary evaluations (`P0`, `P1`, `B1`, `Tier-A`, `A/B`, `E1–E3` mechanism suite) and unit tests (`pytest`) MUST remain 100% reproducible offline without API keys or GPUs.
4. **No Credentials / Large Temp Artifacts in Git:** Never commit API keys, `.safetensors`, `*_prm_inputs.json.gz`, or raw online collection pools.
5. **Real Empirical Evidence Only:** Never fabricate results, reviewer judgments, or treat mock/offline tests as model-performance claims.
