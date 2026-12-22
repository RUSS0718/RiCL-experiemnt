"""WP21 External Baseline Provenance Taxonomy & Audit Registry.

Classifies every external stopping, weighting, pruning, or budget-allocation baseline
evaluated across WP21 Stages 2, 4.5, 4.8, and White-Box AIME suites into three strict
provenance tiers:
  1. ``faithful_original``: Faithful re-implementation of the published algorithm.
  2. ``protocol_adapted``: Adapted to the unified finite-horizon / forward-causal protocol.
  3. ``custom_proxy_baseline``: Custom proxy baseline inspired by published work, explicitly
     not claimed to be the original authors' official code.
"""

from __future__ import annotations

import csv
import importlib
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROVENANCE_TIERS: tuple[str, ...] = (
    "faithful_original",
    "protocol_adapted",
    "custom_proxy_baseline",
)

REQUIRED_TAXONOMY_FIELDS: tuple[str, ...] = (
    "canonical_id",
    "legacy_code_aliases",
    "provenance_tier",
    "paper_reference",
    "code_symbols",
    "exact_differences_from_original",
    "claim_scope",
)


@dataclass(frozen=True)
class ExternalMethodTaxonomyEntry:
    """Immutable provenance record for one external baseline evaluated in WP21."""

    canonical_id: str
    legacy_code_aliases: tuple[str, ...]
    provenance_tier: str
    paper_reference: str
    code_symbols: tuple[str, ...]
    exact_differences_from_original: str
    claim_scope: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "canonical_id": self.canonical_id,
            "legacy_code_aliases": list(self.legacy_code_aliases),
            "provenance_tier": self.provenance_tier,
            "paper_reference": self.paper_reference,
            "code_symbols": list(self.code_symbols),
            "exact_differences_from_original": self.exact_differences_from_original,
            "claim_scope": self.claim_scope,
        }


EXTERNAL_METHOD_TAXONOMY: tuple[ExternalMethodTaxonomyEntry, ...] = (
    # ------------------------------------------------------------------
    # Tier 1: faithful_original
    # ------------------------------------------------------------------
    ExternalMethodTaxonomyEntry(
        canonical_id="Exact_VoteLock",
        legacy_code_aliases=(
            "Exact_VoteLock",
            "VoteLock",
            "VoteLock(exact)",
            "VoteLock_exact",
            "VoteLock_exact_tie",
            "VoteLock_default_eps",
            "VoteLock_strict_no_tie",
            "Li_Li_2026_VoteLock",
        ),
        provenance_tier="faithful_original",
        paper_reference="Li & Li (2026), Finite-Budget Winner-Locking Early Stopping (VoteLock)",
        code_symbols=(
            "sharppar.parallel.external_parallel:evaluate_votelock_decision",
            "sharppar.parallel.external_parallel:compute_votelock_max_safe_batch",
            "sharppar.parallel.external_parallel:simulate_votelock_path",
            "sharppar.parallel.wp21_p0_theory_hardening:evaluate_votelock_mode_decision",
            "sharppar.parallel.wp21_p0_theory_hardening:compute_votelock_strict_no_tie_max_safe_batch",
            "sharppar.parallel.wp21_p0_theory_hardening:compute_votelock_history_reachable_l1b_batch",
        ),
        exact_differences_from_original=(
            "Implements the exact finite-horizon plurality winner-locking criterion; additionally audits "
            "all three tie-breaking boundary semantics (exact_tie_aware, default_eps, strict_no_tie) and "
            "compiles lossless zero-overshoot parallel batch sizes b*_VoteLock."
        ),
        claim_scope=(
            "Faithful algorithmic reproduction for exact plurality winner-locking; supports direct "
            "comparison of serial/static/L1b/b* rounds, cross-application overshoot on selective rules, "
            "and lossless operator inclusion."
        ),
    ),
    ExternalMethodTaxonomyEntry(
        canonical_id="ASC_Dirichlet",
        legacy_code_aliases=("ASC", "ASC_Dirichlet", "ASC_ICLR_2024"),
        provenance_tier="faithful_original",
        paper_reference="Aggarwal et al. (EMNLP 2023), Let's Sample Step by Step: Adaptive-Consistency (ASC)",
        code_symbols=(
            "sharppar.parallel.formal_theory_wp21:asc_dirichlet_stop_prob",
            "sharppar.parallel.formal_theory_wp21:evaluate_asc_dirichlet_prefix",
            "sharppar.parallel.formal_theory_wp21:compute_asc_dirichlet_max_safe_batch",
            "sharppar.parallel.formal_theory_wp21:compute_asc_protocol_safe_static_schedule",
            "sharppar.parallel.formal_theory_wp21:simulate_asc_dirichlet_path",
        ),
        exact_differences_from_original=(
            "Faithful unweighted-count symmetric Dirichlet Beta-CDF stopping probability "
            "P(theta_1 > theta_2 | n_1 + alpha, n_2 + alpha) >= conf_thresh; default helper uses "
            "alpha=0.5 while ASC_Dirichlet_Native_Beta1 (alpha=1.0, D=1..H, p=0.95) implements the "
            "published Beta(1,1) per-sample criterion, reduced to exact zero-overshoot parallel batch "
            "b*_ASC under finite horizon H."
        ),
        claim_scope=(
            "Faithful algorithmic reproduction of ASC Dirichlet stopping; supports exact H<=6 oracle "
            "verification, pathwise round dominance of b*_ASC, and VoteLock cross-application audit."
        ),
    ),
    ExternalMethodTaxonomyEntry(
        canonical_id="ESC_block",
        legacy_code_aliases=("ESC", "ESC_block", "Block_ESC"),
        provenance_tier="faithful_original",
        paper_reference="Li et al. (2024), Escape Sky-High Cost: Early-Stopping Self-Consistency (ESC)",
        code_symbols=(
            "sharppar.parallel.external_parallel:compute_esc_max_safe_batch",
            "sharppar.parallel.external_parallel:simulate_esc_path",
            "sharppar.parallel.external_parallel:verify_f2r_esc_h_le_6_oracle",
        ),
        exact_differences_from_original=(
            "Faithful disjoint fixed-block window-w unanimity early stopping (mode='block'); evaluated "
            "under finite horizon H with exact zero-overshoot parallel step compilation."
        ),
        claim_scope=(
            "Faithful algorithmic reproduction of fixed-block ESC; establishes the zero-overshoot "
            "block-aligned baseline alongside sliding-window adaptation."
        ),
    ),
    ExternalMethodTaxonomyEntry(
        canonical_id="CISC_raw_softmax",
        legacy_code_aliases=("CISC", "CISC_raw_softmax", "CISC_Normalized"),
        provenance_tier="faithful_original",
        paper_reference="Taubenfeld et al. (ACL 2025 Findings), Confidence Improves Self-Consistency (CISC)",
        code_symbols=(
            "sharppar.parallel.formal_theory_wp21:evaluate_cisc_prefix",
            "sharppar.parallel.formal_theory_wp21:compute_cisc_exact_safe_batch",
            "sharppar.parallel.formal_theory_wp21:simulate_cisc_path",
        ),
        exact_differences_from_original=(
            "Faithful temperature-scaled softmax confidence-weighted voting (norm_mode='raw_softmax') "
            "evaluated causally along finite-horizon prefixes with exact safe-batch compilation."
        ),
        claim_scope=(
            "Faithful algorithmic reproduction of raw-softmax CISC confidence aggregation under "
            "unified trace-level confidence scores."
        ),
    ),
    ExternalMethodTaxonomyEntry(
        canonical_id="DeepConf_Offline",
        legacy_code_aliases=("DeepConf_Offline", "DeepConf-Offline"),
        provenance_tier="faithful_original",
        paper_reference="Fu et al. (2025), Deep Think with Confidence (DeepConf-Offline)",
        code_symbols=(
            "sharppar.parallel.formal_theory_wp21:evaluate_deepconf_offline_and_bstar",
        ),
        exact_differences_from_original=(
            "Faithful offline percentile retention (eta in {0.90, 0.50, 0.10}) over token-level "
            "lowest_group_conf (w=2048, w=512) using real top-20 logprob traces on AIME 2024+2025."
        ),
        claim_scope=(
            "Faithful reproduction of DeepConf-Offline confidence filtering on real white-box "
            "token logprobs as an offline post-generation reference."
        ),
    ),
    ExternalMethodTaxonomyEntry(
        canonical_id="DeepConf_Online",
        legacy_code_aliases=(
            "DeepConf_Online",
            "DeepConf-Online",
            "DeepConf_w2048_w8_eta90",
            "DeepConf_w2048_w8_eta50",
            "DeepConf_w2048_w8_eta10",
            "DeepConf_w2048_w16_eta90",
            "DeepConf_w2048_w16_eta50",
            "DeepConf_w2048_w16_eta10",
            "DeepConf_w512_w16_eta50",
        ),
        provenance_tier="faithful_original",
        paper_reference="Fu et al. (2025), Deep Think with Confidence (DeepConf-Online)",
        code_symbols=(
            "sharppar.parallel.formal_theory_wp21:evaluate_deepconf_offline_and_bstar",
        ),
        exact_differences_from_original=(
            "Faithful online warmup-quantile threshold (warmup in {8, 16}, eta in {0.90, 0.50, 0.10}) "
            "applied strictly causally to idx >= warmup using token-stride min-group-confidence curves "
            "(w=2048, w=512) and composed orthogonally with b*."
        ),
        claim_scope=(
            "Faithful algorithmic reproduction of DeepConf-Online token-level trace pruning on real "
            "open-weight logprob traces; supports orthogonal token+round savings claims."
        ),
    ),
    # ------------------------------------------------------------------
    # Tier 2: protocol_adapted
    # ------------------------------------------------------------------
    ExternalMethodTaxonomyEntry(
        canonical_id="ESC_sliding_adapted",
        legacy_code_aliases=("ESC_sliding", "Sliding_ESC"),
        provenance_tier="protocol_adapted",
        paper_reference="Li et al. (2024), ESC (adapted to causal sliding-window checks)",
        code_symbols=(
            "sharppar.parallel.external_parallel:compute_esc_max_safe_batch",
            "sharppar.parallel.external_parallel:simulate_esc_path",
            "sharppar.parallel.external_parallel:verify_f2r_esc_h_le_6_oracle",
        ),
        exact_differences_from_original=(
            "Replaces disjoint fixed-block boundaries from original ESC_block with an overlapping "
            "sliding window of length w checked causally at every depth k >= w."
        ),
        claim_scope=(
            "Protocol-adapted sliding-window variant demonstrating b* compilation and non-trivial "
            "round compression over static schedules when unanimity can fire at any depth."
        ),
    ),
    ExternalMethodTaxonomyEntry(
        canonical_id="ReASC_LTT_adapted",
        legacy_code_aliases=("ReASC_LTT", "ReASC"),
        provenance_tier="protocol_adapted",
        paper_reference="Kim et al. (ACL 2026 Findings), Reasoning-Aware Self-Consistency (ReASC)",
        code_symbols=(
            "sharppar.parallel.external_parallel:evaluate_reas_prefix",
            "sharppar.parallel.external_parallel:compute_reas_max_safe_batch",
            "sharppar.parallel.external_parallel:compute_reas_minimax_l1b_batch",
            "sharppar.parallel.external_parallel:simulate_reas_path",
        ),
        exact_differences_from_original=(
            "Adapts ReASC cumulative confidence-mass ratio stopping to our unified LTT sparse/dense "
            "checkable-depth selective-prediction protocol with bounded weights in [0, 1]."
        ),
        claim_scope=(
            "Protocol-adapted ReASC variant for unified finite-horizon replay, L1b vs b* separation, "
            "and VoteLock cross-application failure analysis."
        ),
    ),
    ExternalMethodTaxonomyEntry(
        canonical_id="ReASC_native_k1_adapted",
        legacy_code_aliases=("ReASC_native_k1",),
        provenance_tier="protocol_adapted",
        paper_reference="Kim et al. (ACL 2026 Findings), ReASC (adapted to k=1 entry checkpoint)",
        code_symbols=(
            "sharppar.parallel.external_parallel:evaluate_reas_prefix",
            "sharppar.parallel.external_parallel:compute_reas_max_safe_batch",
            "sharppar.parallel.external_parallel:simulate_reas_path",
        ),
        exact_differences_from_original=(
            "Enables allow_k1=True single-trace early acceptance gate on depth k=1 within the "
            "unified finite-horizon causal replay harness."
        ),
        claim_scope=(
            "Protocol-adapted k=1 ReASC variant validating b* zero-overshoot compilation when "
            "depth-1 stopping is active."
        ),
    ),
    ExternalMethodTaxonomyEntry(
        canonical_id="ReASC_ClusterMean_adapted",
        legacy_code_aliases=("ReASC_ClusterMean",),
        provenance_tier="protocol_adapted",
        paper_reference="Kim et al. (ACL 2026 Findings), ReASC (cluster-mean non-monotone variant)",
        code_symbols=(
            "sharppar.parallel.external_parallel:evaluate_reas_cluster_mean_prefix",
            "sharppar.parallel.external_parallel:compute_reas_cluster_mean_safe_batch",
            "sharppar.parallel.external_parallel:audit_compiler_non_monotonicity_boundaries",
        ),
        exact_differences_from_original=(
            "Aggregates cluster scores by arithmetic mean rather than cumulative sum, intentionally "
            "breaking single-leader suffix monotonicity to test compiler failure boundaries."
        ),
        claim_scope=(
            "Protocol-adapted non-monotone boundary stress test characterizing where naive "
            "single-leader extremal-suffix closure fails and requires multi-candidate safe compilation."
        ),
    ),
    ExternalMethodTaxonomyEntry(
        canonical_id="F2R_prefix_adapted",
        legacy_code_aliases=("F2R",),
        provenance_tier="protocol_adapted",
        paper_reference="First-to-Repeat (F2R) repeated-answer early stopping (prefix-causal adaptation)",
        code_symbols=(
            "sharppar.parallel.external_parallel:compute_f2r_max_safe_batch",
            "sharppar.parallel.external_parallel:simulate_f2r_path",
            "sharppar.parallel.external_parallel:verify_f2r_esc_h_le_6_oracle",
        ),
        exact_differences_from_original=(
            "Adapts repeat-count early stopping (halt when any valid canonical cluster reaches m repeats) "
            "to causal prefix-only canonicalization and finite horizon H."
        ),
        claim_scope=(
            "Protocol-adapted frequency-threshold rule used to test multi-candidate extremal closure "
            "and VoteLock cross-application overshoot."
        ),
    ),
    ExternalMethodTaxonomyEntry(
        canonical_id="RASC_monotone_adapted",
        legacy_code_aliases=("RASC",),
        provenance_tier="protocol_adapted",
        paper_reference="Wan et al. (ACL 2025), Reasoning-Aware Self-Consistency (RASC, monotone adaptation)",
        code_symbols=(
            "sharppar.parallel.formal_theory_wp21:evaluate_rasc_prefix",
            "sharppar.parallel.formal_theory_wp21:compute_rasc_max_safe_batch",
            "sharppar.parallel.formal_theory_wp21:simulate_rasc_path",
        ),
        exact_differences_from_original=(
            "Replaces external heuristic sufficiency classifier with bounded [0, 1] PRM/quality "
            "scores under joint agreement-share + shrunk quality-mass thresholds satisfying "
            "multi-candidate extremal-suffix closure."
        ),
        claim_scope=(
            "Protocol-adapted monotone quality+agreement stopping baseline demonstrating exact "
            "O(|D|*k) multi-candidate b*_RASC compilation with zero overshoot."
        ),
    ),
    ExternalMethodTaxonomyEntry(
        canonical_id="CISC_conservative_bstar_adapted",
        legacy_code_aliases=("CISC_conservative", "CISC_minmax_softmax"),
        provenance_tier="protocol_adapted",
        paper_reference="Taubenfeld et al. (ACL 2025 Findings), CISC (minmax non-monotone safe-batch adaptation)",
        code_symbols=(
            "sharppar.parallel.formal_theory_wp21:compute_cisc_conservative_safe_batch",
            "sharppar.parallel.formal_theory_wp21:build_cisc_non_monotonicity_witness",
            "sharppar.parallel.formal_theory_wp21:simulate_cisc_path",
        ),
        exact_differences_from_original=(
            "Adds prefix-level min-max normalization before softmax (which breaks endpoint "
            "monotonicity via interior-score stretch) and compiles a conservative sound safe-batch "
            "envelope preventing overshoot."
        ),
        claim_scope=(
            "Protocol-adapted non-monotone CISC variant paired with an explicit interior counterexample "
            "and conservative zero-overshoot compiler fallback."
        ),
    ),
    # ------------------------------------------------------------------
    # Tier 3: custom_proxy_baseline
    # ------------------------------------------------------------------
    ExternalMethodTaxonomyEntry(
        canonical_id="BayesStop_L3_Proxy",
        legacy_code_aliases=(
            "BayesStop_L3",
            "BayesStop_L3_Proxy",
            "BayesStop_L3_DP_a0.5_c0.005",
            "BayesStop_L3_DP_a0.5_c0.01",
            "BayesStop_L3_DP_a1.0_c0.01",
            "BayesStop_L3_Post_a0.5_p0.75",
            "BayesStop_L3_Post_a0.5_p0.85",
            "BayesStop_L3_Proxy_DP_a0.5_c0.005",
            "BayesStop_L3_Proxy_DP_a0.5_c0.01",
            "BayesStop_L3_Proxy_DP_a1.0_c0.01",
            "BayesStop_L3_Proxy_Post_a0.5_p0.75",
            "BayesStop_L3_Proxy_Post_a0.5_p0.85",
            "ICML_2026_BayesStop_L3",
        ),
        provenance_tier="custom_proxy_baseline",
        paper_reference=(
            "Custom proxy inspired by ICML 2026 Optimal Bayesian Stopping (L=3 aggregation); "
            "NOT the original authors' official implementation"
        ),
        code_symbols=(
            "sharppar.parallel.wp21_theory_unification:BayesStopConfig",
            "sharppar.parallel.wp21_theory_unification:solve_bayes_stop_dp_table",
            "sharppar.parallel.wp21_theory_unification:evaluate_bayes_stop_from_counts",
            "sharppar.parallel.wp21_theory_unification:compute_bayes_stop_max_safe_batch",
            "sharppar.parallel.wp21_theory_unification:compute_bayes_stop_static_schedule",
            "sharppar.parallel.wp21_theory_unification:simulate_bayes_stop_path",
            "sharppar.parallel.wp21_theory_unification:run_p1c_bayes_l3_vs_bstar",
        ),
        exact_differences_from_original=(
            "Constructs a finite-horizon symmetric Dirichlet-Multinomial backward-induction DP and "
            "posterior-mode threshold proxy over Top-L (L=3) unweighted count tuples plus a lumped tail "
            "prior (alpha_tail); does not use the original authors' codebase, empirical prior fitting, "
            "or infinite-horizon/asymptotic stopping policy."
        ),
        claim_scope=(
            "Custom proxy baseline only: demonstrates (a) orthogonality of our two-sided b* compiler "
            "on Bayesian DP/posterior rules with 0 overshoot and (b) structural online truncation risk "
            "of Top-L (L=3) state compression; makes NO claim of reproducing the original ICML 2026 "
            "authors' exact empirical accuracy or official implementation."
        ),
    ),
    ExternalMethodTaxonomyEntry(
        canonical_id="DSC_Offline_Difficulty_Proxy",
        legacy_code_aliases=("DSC", "DSC_ICLR_2025", "DSC_Offline_Difficulty_Proxy"),
        provenance_tier="custom_proxy_baseline",
        paper_reference=(
            "Custom offline difficulty-stratified budget proxy inspired by Wang et al. (ICLR 2025, DSC); "
            "NOT the original authors' learned online difficulty router"
        ),
        code_symbols=(
            "sharppar.parallel.formal_theory_wp21:simulate_dsc_difficulty_budget",
        ),
        exact_differences_from_original=(
            "Uses offline difficulty scalar thresholding (median split into static easy_k vs hard_k "
            "budgets) rather than training the original DSC prompt-level difficulty estimator and "
            "multi-tier dynamic scheduler."
        ),
        claim_scope=(
            "Custom proxy baseline only: illustrates static difficulty-stratified budgeting vs "
            "per-instance adaptive zero-overshoot b*; makes NO claim of reproducing official DSC."
        ),
    ),
)


def get_external_method_taxonomy(*, tier: str | None = None) -> list[dict[str, Any]]:
    """Return JSON-serializable external baseline taxonomy records, optionally filtered by tier."""
    if tier is not None and tier not in PROVENANCE_TIERS:
        raise ValueError(f"Unknown provenance tier {tier!r}; expected one of {PROVENANCE_TIERS}")
    return [
        entry.to_dict()
        for entry in EXTERNAL_METHOD_TAXONOMY
        if tier is None or entry.provenance_tier == tier
    ]


def _resolve_code_symbol(symbol_ref: str) -> Any:
    if ":" not in symbol_ref:
        raise ValueError(f"Invalid code_symbol format {symbol_ref!r}; expected 'module.path:attr'")
    mod_name, attr_name = symbol_ref.split(":", 1)
    mod = importlib.import_module(mod_name)
    if not hasattr(mod, attr_name):
        raise AttributeError(f"Module {mod_name!r} has no attribute {attr_name!r}")
    return getattr(mod, attr_name)


def validate_external_method_taxonomy(*, check_imports: bool = True) -> dict[str, Any]:
    """Validate structural integrity, three-tier coverage, and symbol importability."""
    seen_ids: set[str] = set()
    tier_counts: Counter[str] = Counter()
    total_symbols = 0

    for entry in EXTERNAL_METHOD_TAXONOMY:
        rec = entry.to_dict()
        for fld in REQUIRED_TAXONOMY_FIELDS:
            val = rec.get(fld)
            if val is None or val == "" or (isinstance(val, list) and not val):
                raise ValueError(f"Missing/empty required field {fld!r} in {entry.canonical_id!r}")
        if entry.canonical_id in seen_ids:
            raise ValueError(f"Duplicate canonical_id {entry.canonical_id!r}")
        seen_ids.add(entry.canonical_id)
        if entry.provenance_tier not in PROVENANCE_TIERS:
            raise ValueError(
                f"Invalid provenance_tier {entry.provenance_tier!r} for {entry.canonical_id!r}"
            )
        tier_counts[entry.provenance_tier] += 1
        for sym in entry.code_symbols:
            total_symbols += 1
            if check_imports:
                _resolve_code_symbol(sym)

    missing_tiers = [t for t in PROVENANCE_TIERS if tier_counts[t] == 0]
    if missing_tiers:
        raise ValueError(f"Taxonomy missing required provenance tiers: {missing_tiers}")

    return {
        "n_methods": len(EXTERNAL_METHOD_TAXONOMY),
        "n_symbols_verified": total_symbols,
        "imports_checked": bool(check_imports),
        "counts_by_tier": {t: int(tier_counts[t]) for t in PROVENANCE_TIERS},
        "canonical_ids": [e.canonical_id for e in EXTERNAL_METHOD_TAXONOMY],
    }


def export_external_taxonomy_tables(out_dir: Path | str) -> dict[str, Any]:
    """Validate and atomically write ``external_method_taxonomy.json`` and ``.tsv`` to ``out_dir``."""
    validation = validate_external_method_taxonomy(check_imports=True)
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    records = get_external_method_taxonomy()
    json_payload = {
        "schema_version": "wp21_external_method_taxonomy_v1",
        "provenance_tiers": list(PROVENANCE_TIERS),
        "validation": validation,
        "methods": records,
    }
    json_path = target_dir / "external_method_taxonomy.json"
    tmp_json = json_path.with_name(f"{json_path.name}.tmp.{os.getpid()}")
    tmp_json.write_text(
        json.dumps(json_payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_json, json_path)

    tsv_cols = list(REQUIRED_TAXONOMY_FIELDS)
    tsv_path = target_dir / "external_method_taxonomy.tsv"
    tmp_tsv = tsv_path.with_name(f"{tsv_path.name}.tmp.{os.getpid()}")
    with tmp_tsv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=tsv_cols, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for rec in records:
            writer.writerow(
                {
                    "canonical_id": rec["canonical_id"],
                    "legacy_code_aliases": ";".join(rec["legacy_code_aliases"]),
                    "provenance_tier": rec["provenance_tier"],
                    "paper_reference": rec["paper_reference"],
                    "code_symbols": ";".join(rec["code_symbols"]),
                    "exact_differences_from_original": rec["exact_differences_from_original"],
                    "claim_scope": rec["claim_scope"],
                }
            )
    os.replace(tmp_tsv, tsv_path)

    return {
        "json_path": str(json_path),
        "tsv_path": str(tsv_path),
        "validation": validation,
    }


__all__ = [
    "EXTERNAL_METHOD_TAXONOMY",
    "PROVENANCE_TIERS",
    "REQUIRED_TAXONOMY_FIELDS",
    "ExternalMethodTaxonomyEntry",
    "export_external_taxonomy_tables",
    "get_external_method_taxonomy",
    "validate_external_method_taxonomy",
]
