"""Offline executable structural, statistical, and engineering guardrails for SharpPar."""

from __future__ import annotations

import inspect
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_agents_md_concise_and_no_dead_links() -> None:
    agents_path = REPO_ROOT / "AGENTS.md"
    raw = agents_path.read_bytes()
    assert len(raw) <= 2000, f"AGENTS.md exceeds 2000B conciseness cap ({len(raw)}B); convert prose to code/tests"

    text = raw.decode("utf-8")
    # Every relative markdown link in AGENTS.md must point to an existing file
    for target in re.findall(r"\[[^\]]+\]\(([^)]+)\)", text):
        if target.startswith(("http://", "https://", "#")):
            continue
        rel = target.split("#", 1)[0]
        assert (REPO_ROOT / rel).exists(), f"Dead link in AGENTS.md: {target}"

    # Pruned prose docs that failed blinded ablation must not silently reappear
    assert not (REPO_ROOT / "docs" / "CODING_STANDARDS.md").exists()
    assert not (REPO_ROOT / "docs" / "README.md").exists()
    # Scheme B clean package namespace guardrails
    assert not (REPO_ROOT / "src" / "ricl_experiment").exists()
    assert not (REPO_ROOT / "src" / "sharppar" / "pact").exists()


def test_ci_precommit_and_gitignore_guardrails() -> None:
    ci_yml = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "results/track2-frozen200/" in ci_yml
    assert "pytest -q" in ci_yml
    assert "ruff check" in ci_yml
    assert "src/sharppar/parallel/certification.py" in ci_yml
    assert "src/sharppar/parallel/support.py" in ci_yml
    assert "colab_l4_prm_service.py --self-test" in ci_yml

    precommit = (REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    assert "results/track2-frozen200/" in precommit
    assert "credential-leak-scan" in precommit
    assert "test_pact_certification.py" in precommit

    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pat in ("*.safetensors", "*_prm_inputs.json.gz", "*.bak"):
        assert pat in gitignore, f"Missing ignore pattern {pat!r} in .gitignore"


def test_frozen200_runtime_write_guard() -> None:
    from scripts.wp17_common import FROZEN200_DIR, assert_not_frozen200_write

    with pytest.raises(PermissionError):
        assert_not_frozen200_write(FROZEN200_DIR / "should_never_write.json")


def test_within_stratum_shuffle_exposes_checkpoints_and_het_flag() -> None:
    from scripts.run_wp17_dir_b import _run_within_stratum_shuffle

    sig = inspect.signature(_run_within_stratum_shuffle)
    assert "checkpoints" in sig.parameters
    assert "het_tier1_agree" in sig.parameters


def test_stage2_eval_random_k_uses_disjoint_pilot_and_cal_splits() -> None:
    src = (REPO_ROOT / "scripts" / "run_wp17_stage2_eval.py").read_text(encoding="utf-8")
    assert "pilot_idx" in src and "rk_cal_idx" in src
    assert "_compute_raw_majority_stats" in src


def test_qa_verifier_excerpt_preserves_question_at_front() -> None:
    from scripts.run_wp17_stage2_collect import build_qa_verifier_excerpt

    long_prompt = ("Context paragraph. " * 2000) + "\n\nQuestion: What is the capital of France?\n"
    excerpt = build_qa_verifier_excerpt(long_prompt, max_passages_chars=500)
    assert "What is the capital of France?" in excerpt
    assert excerpt.index("What is the capital of France?") < 60


def test_prm_service_enforces_finite_and_discrimination_checks() -> None:
    prm_src = (REPO_ROOT / "scripts" / "colab_l4_prm_service.py").read_text(encoding="utf-8")
    assert "math.isfinite" in prm_src
    assert "good_m=" in prm_src and "bad_m=" in prm_src


def test_support_rejects_nan_weights_instead_of_clamping() -> None:
    from sharppar.parallel.support import compute_tpcs_support

    traces = [{"extracted_answer": "1", "correct": True, "is_length_truncated": False}]
    with pytest.raises(ValueError):
        compute_tpcs_support(traces, [float("nan")])


def test_all_tests_and_active_scripts_free_of_secrets_and_scratch_couplings() -> None:
    secret_pat = re.compile(r"sk-[A-Za-z0-9_-]{24,}")
    all_tests = sorted((REPO_ROOT / "tests").glob("test_*.py"))
    active_code = [
        *sorted((REPO_ROOT / "src" / "sharppar" / "parallel").glob("*.py")),
        REPO_ROOT / "src" / "sharppar" / "care_study" / "client_pool.py",
        *sorted((REPO_ROOT / "scripts").glob("wp17_*.py")),
        *sorted((REPO_ROOT / "scripts").glob("run_wp17_*.py")),
        *sorted((REPO_ROOT / "scripts").glob("build_wp17_*.py")),
        *all_tests,
    ]
    for path in active_code:
        txt = path.read_text(encoding="utf-8")
        assert not secret_pat.search(txt), f"Credential-like pattern found in {path}"
        if path.parent.name == "tests" and path.name != "test_repo_guardrails.py":
            assert "D:\\project\\" not in txt and "/scratch/" not in txt, (
                f"Machine-local scratch dependency found in test {path}"
            )


def test_no_forbidden_large_or_backup_artifacts_tracked_in_git() -> None:
    legacy_allowlist = {
        "results/wodag_v2_phase4/fresh2025_prm_inputs.json.gz",
        "results/wodag_v2_phase4/glm_frozen200_prm_inputs.json.gz",
        "results/wodag_v2_phase4/gpqa_diamond_prm_inputs.json.gz",
        "results/wodag_v2_track2/prm/frozen200_prm_inputs.json.gz",
    }
    try:
        inside = subprocess.check_output(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        inside = ""
    if inside == "true":
        tracked = subprocess.check_output(["git", "ls-files"], cwd=REPO_ROOT, text=True).splitlines()
    else:
        skip_dirs = {
            ".venv",
            "_archive_legacy_versions",
            ".pytest_cache",
            ".ruff_cache",
            ".git",
            "__pycache__",
            "data",
            "artifacts",
        }
        import fnmatch

        gitignore_pats = [
            ln.strip()
            for ln in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith(("#", "!"))
        ]

        def _is_gitignored(rel_posix: str) -> bool:
            name = rel_posix.rsplit("/", 1)[-1]
            for pat in gitignore_pats:
                if pat.endswith("/"):
                    if rel_posix.startswith(pat) or f"/{pat}" in f"/{rel_posix}":
                        return True
                elif "/" in pat:
                    if fnmatch.fnmatch(rel_posix, pat):
                        return True
                elif fnmatch.fnmatch(name, pat):
                    return True
            return False

        tracked = []
        for path in REPO_ROOT.rglob("*"):
            if not path.is_file():
                continue
            rel_parts = path.relative_to(REPO_ROOT).parts
            if any(part in skip_dirs for part in rel_parts):
                continue
            rel_posix = "/".join(rel_parts)
            if _is_gitignored(rel_posix):
                continue
            tracked.append(rel_posix)
    bad = [
        p
        for p in tracked
        if p not in legacy_allowlist
        and p.endswith((".safetensors", "_prm_inputs.json.gz", ".bak", ".bak.jsonl"))
    ]
    assert not bad, f"New forbidden artifact tracked in git: {bad}"


def test_search_ignore_configs_isolate_heavy_dirs() -> None:
    for cfg in (".rgignore", ".agyignore"):
        path = REPO_ROOT / cfg
        assert path.exists(), f"Missing {cfg} in repository root"
        txt = path.read_text(encoding="utf-8")
        for pat in ("_archive_legacy_versions/", "results/"):
            assert pat in txt, f"{cfg} missing required isolation pattern: {pat}"
