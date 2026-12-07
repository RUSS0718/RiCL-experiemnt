"""RiCL-woDAG v2: Truncation-aware calibration, hybrid process verification, and verifier-gated heterogeneous routing."""

from .calibration import compute_decoupled_confidence
from .evaluation import check_pilot_gate, evaluate_hetero_mc_replay, pre_canonicalize_records, regime_of
from .router import RoutingConfig, WoDAGv2Result, route_hetero_problem
from .verifier import (
    STEP_FEATURE_NAMES,
    HybridVerifier,
    HybridVerifierConfig,
    StepTrajectoryFeatures,
    extract_step_features,
    fit_balanced_l2_logreg,
    predict_logreg,
    prior_adjust_prob,
)

__all__ = [
    "STEP_FEATURE_NAMES",
    "StepTrajectoryFeatures",
    "HybridVerifierConfig",
    "HybridVerifier",
    "RoutingConfig",
    "WoDAGv2Result",
    "extract_step_features",
    "fit_balanced_l2_logreg",
    "predict_logreg",
    "prior_adjust_prob",
    "compute_decoupled_confidence",
    "route_hetero_problem",
    "pre_canonicalize_records",
    "regime_of",
    "evaluate_hetero_mc_replay",
    "check_pilot_gate",
]
