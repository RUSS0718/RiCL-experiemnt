"""Unit tests for WP-17 merged B3+D3 live suffix resampling dry-run & analyzer."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_pact_b3_batch_throughput import _SafeHttpPrmClient
from scripts.run_wp17_live_b3d3_resample import load_b3d3_targets_and_cache, resolve_prm_endpoint


def test_b3d3_targets_and_cache_integrity(monkeypatch) -> None:
    bundle = load_b3d3_targets_and_cache()
    assert len(bundle["targets"]) >= 30
    for coh, pid in bundle["targets"][:5]:
        assert len(bundle["cached_prefix"][(coh, pid)]) == 4
        assert len(bundle["cached_suf0"][(coh, pid)]) == 4
    monkeypatch.setenv("COLAB_PRM_URL", "https://example-prm.invalid")
    monkeypatch.setenv("PRM_AUTH_TOKEN", "test-token-12345")
    url, tok = resolve_prm_endpoint()
    assert url == "https://example-prm.invalid"
    assert tok == "test-token-12345"
    client = _SafeHttpPrmClient(url, auth_token=tok, timeout_s=90.0)
    assert client.auth_token == tok
