"""SharpPar: Parallelism Without Overshoot for Selective LLM Reasoning."""

from .parallel.policy_engine import (
    DecisionConfig,
    PolicySpec,
    PrefixState,
    build_prefix_state,
    decide,
)
from .parallel.sharp_parallel import (
    compute_max_safe_batch_from_state,
    compute_max_safe_batch_size,
    evaluate_certified_depth_decision,
    simulate_safe_parallel_path,
    simulate_serial_certified_path,
    simulate_sharp_parallel_path,
    verify_dp_min_sync_rounds,
)

__version__ = "0.1.0"

__all__ = [
    "DecisionConfig",
    "PolicySpec",
    "PrefixState",
    "__version__",
    "build_prefix_state",
    "compute_max_safe_batch_from_state",
    "compute_max_safe_batch_size",
    "decide",
    "evaluate_certified_depth_decision",
    "simulate_safe_parallel_path",
    "simulate_serial_certified_path",
    "simulate_sharp_parallel_path",
    "verify_dp_min_sync_rounds",
]
