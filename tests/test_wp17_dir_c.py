"""Offline unit tests for WP-17 Direction C certification boundaries."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_wp17_dir_c import DIR_C_OUT, exact_binomial_pass_prob


def test_exact_binomial_pass_prob_monotonicity() -> None:
    p_small = exact_binomial_pass_prob(100, 0.70, 0.05, alpha=0.10, m_hyp=40)
    p_mid = exact_binomial_pass_prob(400, 0.70, 0.05, alpha=0.10, m_hyp=40)
    p_large = exact_binomial_pass_prob(900, 0.70, 0.05, alpha=0.10, m_hyp=40)
    assert 0.0 <= p_small < p_mid < p_large <= 1.0
    assert p_large > 0.90
    assert exact_binomial_pass_prob(50, 0.70, 0.05, alpha=0.10, m_hyp=1000) == 0.0


def test_dir_c_report_if_generated() -> None:
    rep = DIR_C_OUT / "dir_c_report.json"
    if rep.is_file():
        data = json.loads(rep.read_text(encoding="utf-8"))
        assert (DIR_C_OUT / "figC_certification_phase.png").is_file()
        assert "GPQA-Diamond" in data["three_factor_isolation"]
