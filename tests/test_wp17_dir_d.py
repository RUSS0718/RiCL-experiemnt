"""Offline unit tests for WP-17 Direction D prefix prediction suite."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_wp17_dir_d import DIR_D_OUT


def test_dir_d_outputs_if_generated() -> None:
    rep = DIR_D_OUT / "dir_d_report.json"
    if rep.is_file():
        data = json.loads(rep.read_text(encoding="utf-8"))
        assert (DIR_D_OUT / "figD_prefix_prediction.png").is_file()
        assert (DIR_D_OUT / "precommitted_k4_forecasts.json").is_file()
        ab = data["ablation_and_ood"]["stepwise_ood_ablation"]
        assert ab["S4_Full_CausalDecomp_RichK4"]["overall"]["mae_pp"] <= ab["S0_AgreeOnly"]["overall"]["mae_pp"]
