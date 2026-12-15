"""Shared WP-17 foundation: provider pool (AigcPro + 8-Key Sophnet), PRM bundle builder, and cohort loaders."""

from __future__ import annotations

import collections
import gzip
import hashlib
import json
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = REPO_ROOT / "results"
WP17_OUT_ROOT = RESULTS_ROOT / "pact_wp17"
FROZEN200_DIR = RESULTS_ROOT / "track2-frozen200"
OMNI_SNAPSHOT_PATH = Path(r"D:\project\RiCL_experiment\data\snapshots\omni_math-test.json")

SO_KEY_ENVS: tuple[str, ...] = tuple(f"SO_{i}" for i in range(1, 12))
AIGCPRO_KEY_ENVS: tuple[str, ...] = ("API_KEY_GUO",)
KRAG_BU_KEY_ENVS: tuple[str, ...] = ("BU",)
JIYUAN_KEY_ENVS: tuple[str, ...] = ("JIYUAN_1", "JIYUAN_2")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read non-empty JSON lines from ``path``."""
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Atomically write JSON lines to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


def assert_not_frozen200_write(target_path: Path) -> None:
    """Guardrail preventing any write inside read-only ``results/track2-frozen200``."""
    resolved = target_path.resolve()
    frozen = FROZEN200_DIR.resolve()
    if resolved == frozen or frozen in resolved.parents:
        raise PermissionError(f"Refusing write to read-only baseline directory: {resolved}")


def _probe_openai_keys(url: str, model: str, keys: tuple[str, ...]) -> dict[str, list[str]]:
    """Probe OpenAI-compatible keys in parallel; return {'active': [...], 'details': [...]}. No secrets logged."""
    import urllib.error
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    from ricl_experiment.motivation_v4.client import read_env_with_hkcu_fallback

    def _check(env: str) -> tuple[str, str]:
        val = read_env_with_hkcu_fallback(env)
        if not val:
            return env, "empty"
        req = urllib.request.Request(
            url,
            data=json.dumps({"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}).encode(),
            headers={"Authorization": f"Bearer {val}", "Content-Type": "application/json", "User-Agent": "Mozilla/5.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                return env, f"http_{resp.status}"
        except urllib.error.HTTPError as exc:
            return env, f"http_{exc.code}"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return env, type(exc).__name__

    active: list[str] = []
    details: list[str] = []
    with ThreadPoolExecutor(max_workers=min(10, max(1, len(keys)))) as ex:
        for env, st in ex.map(_check, keys):
            details.append(f"{env}:{st}")
            if st == "http_200":
                active.append(env)
    return {"active": active, "details": details}


def probe_active_sophnet_keys(keys: tuple[str, ...] = SO_KEY_ENVS) -> dict[str, list[str]]:
    """Probe Sophnet keys in parallel; return {'active': [...], 'details': [...]}. No secret values logged."""
    return _probe_openai_keys("https://api.sophnet.com/v1/chat/completions", "DeepSeek-V4.1-Flash-1017", keys)


def probe_active_tokenrhythm_keys(keys: tuple[str, ...] = JIYUAN_KEY_ENVS) -> dict[str, list[str]]:
    """Probe TokenRhythm JIYUAN fallback keys in parallel via HKCU-aware lookup."""
    return _probe_openai_keys("https://tokenrhythm.studio/v1/chat/completions", "glm-5.3-flash", keys)


def configure_wp17_providers(
    *,
    timeout_s: float = 1200.0,
    socket_timeout_s: float = 240.0,
    use_krag_bu: bool = False,
    so_keys_override: tuple[str, ...] | None = None,
    tr_keys_override: tuple[str, ...] | None = None,
) -> dict[str, list[str]]:
    """Configure WP-17 API providers (Sophnet + AigcPro + TokenRhythm JIYUAN fallback, or krag.cn BU)."""
    from ricl_experiment.care_study.client_pool import CARE_MODELS
    from scripts.run_pact_p1_online_router import _refresh_hkcu_keys

    refreshed_so = _refresh_hkcu_keys(list(so_keys_override if so_keys_override is not None else SO_KEY_ENVS))
    refreshed_aigc = _refresh_hkcu_keys(list(AIGCPRO_KEY_ENVS))
    refreshed_tr = _refresh_hkcu_keys(list(tr_keys_override if tr_keys_override is not None else JIYUAN_KEY_ENVS))
    refreshed_bu = _refresh_hkcu_keys(list(KRAG_BU_KEY_ENVS)) if use_krag_bu else []

    so_tuple = tuple(refreshed_so) if refreshed_so else SO_KEY_ENVS
    aigc_tuple = tuple(refreshed_aigc) if refreshed_aigc else AIGCPRO_KEY_ENVS
    tr_tuple = tuple(refreshed_tr) if refreshed_tr else JIYUAN_KEY_ENVS
    bu_tuple = tuple(refreshed_bu) if refreshed_bu else KRAG_BU_KEY_ENVS

    primary_host = "krag.cn" if use_krag_bu else "api.sophnet.com"
    primary_keys = bu_tuple if use_krag_bu else so_tuple

    sophnet_models = {
        "qwen3.8-flash": ("Qwen3.8", "qwen3.8-flash"),
        "DeepSeek-V4.1-Flash-1017": ("DeepSeek-v4.1-Sophnet", "DeepSeek-V4.1-Flash-1017"),
        "glm-5.3-flash": ("GLM-5.3", "glm-5.3-flash"),
        "qwen3.8-27b": ("Qwen3.8-27B", "qwen3.8-27b"),
        "Qwen3.5-35B-A3B": ("Qwen3.5-35B-A3B", "Qwen3.5-35B-A3B"),
        "Qwen3.6-35B-A3B": ("Qwen3.6-35B-A3B", "Qwen3.6-35B-A3B"),
        "MiniMax-M3.1-Flash": ("MiniMax-M3.1-Flash", "MiniMax-M3.1-Flash"),
    }
    for local_name, (family, api_model) in sophnet_models.items():
        CARE_MODELS[local_name] = {
            "family": family,
            "host": primary_host,
            "api_model": api_model,
            "key_order": primary_keys,
            "timeout": timeout_s,
            "socket_timeout": socket_timeout_s,
        }

    for local_name, host, api_model, key_ord, fam in (
        ("deepseek-v4.1-flash", "eo.aigcpro.org", "deepseek-v4.1-flash", aigc_tuple, "DeepSeek-v4.1"),
        ("deepseek-v4.1-flash-1017", "eo.aigcpro.org", "deepseek-v4.1-flash", aigc_tuple, "DeepSeek-v4.1"),
        ("glm-5.3-flash-aigc", "eo.aigcpro.org", "glm-5.3-flash", aigc_tuple, "GLM-5.3-AigcPro"),
        ("deepseek-v4.1-tokenrhythm", "tokenrhythm.studio", "deepseek-v4.1-flash-1017", tr_tuple, "DeepSeek-v4.1-TokenRhythm"),
        ("glm-5.3-tokenrhythm", "tokenrhythm.studio", "glm-5.3-flash", tr_tuple, "GLM-5.3-TokenRhythm"),
    ):
        CARE_MODELS[local_name] = {
            "family": fam,
            "host": host,
            "api_model": api_model,
            "key_order": key_ord,
            "timeout": timeout_s,
            "socket_timeout": socket_timeout_s,
        }

    out = {"sophnet": refreshed_so, "aigcpro": refreshed_aigc}
    if refreshed_tr:
        out["tokenrhythm"] = refreshed_tr
    if use_krag_bu:
        out["krag_bu"] = refreshed_bu
    return out


def build_prm_bundle(
    *,
    problems_path: Path,
    answer_key_path: Path,
    cohort_pools: list[tuple[str, Path]],
    out_dir: Path,
    prefix: str,
    max_k: int = 4,
) -> dict[str, Any]:
    """Replaces missing ``prepare_prm_bundle.py`` using ``colab_l4_prm_service.clean_steps``."""
    from ricl_experiment.wodag_v2.evaluation import pre_canonicalize_records
    from scripts.colab_l4_prm_service import clean_steps

    assert_not_frozen200_write(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    p_rows = load_jsonl(problems_path)
    k_rows = load_jsonl(answer_key_path)
    prob_text = {str(r["problem_id"]): str(r.get("problem") or r.get("question") or "") for r in p_rows}
    gid_map = {str(r["problem_id"]): str(r.get("question_group_id") or r["problem_id"]) for r in p_rows}
    src_map = {str(r["problem_id"]): str(r.get("source") or prefix) for r in p_rows}
    ans_map = {str(r["problem_id"]): str(r.get("reference_answer") or r.get("answer") or "") for r in k_rows}

    meta_rows: list[dict[str, Any]] = []
    bundle_items: list[list[Any]] = []
    seen_keys: set[str] = set()

    for cohort_label, pool_path in cohort_pools:
        by_pid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for tr in load_jsonl(pool_path):
            by_pid[str(tr["problem_id"])].append(tr)
        for pid in sorted(by_pid):
            trs = sorted(by_pid[pid], key=lambda x: int(x.get("sample_idx", 0)))[:max_k]
            for tr in trs:
                s_idx = int(tr.get("sample_idx", 0))
                tk = str(tr.get("trace_key") or f"{cohort_label}|{pid}|{s_idx}")
                if tk in seen_keys:
                    continue
                seen_keys.add(tk)
                resp_txt = str(tr.get("response_text") or "")
                is_trunc = bool(tr.get("is_length_truncated") or str(tr.get("finish_reason") or "") in ("length", "reasoning_capped"))
                steps = clean_steps(resp_txt) if (resp_txt.strip() and not is_trunc) else []
                skip_prm = bool(tr.get("skip_prm") or is_trunc or not steps)
                meta = dict(tr)
                meta.update(
                    {
                        "trace_key": tk,
                        "problem_id": pid,
                        "question_group_id": str(tr.get("question_group_id") or gid_map.get(pid, pid)),
                        "source": str(tr.get("source") or src_map.get(pid, prefix)),
                        "cohort": cohort_label,
                        "sample_idx": s_idx,
                        "reference_answer": str(tr.get("reference_answer") or ans_map.get(pid, "")),
                        "is_length_truncated": is_trunc,
                        "skip_prm": skip_prm,
                    }
                )
                meta_rows.append(meta)
                if not skip_prm:
                    bundle_items.append([tk, pid, steps])

    pre_canonicalize_records(meta_rows)
    meta_path = out_dir / f"{prefix}_meta.jsonl"
    gz_path = out_dir / f"{prefix}_prm_inputs.json.gz"
    write_jsonl(meta_path, meta_rows)

    bundle = {
        "p": {pid: prob_text[pid] for pid in prob_text if pid in {it[1] for it in bundle_items}},
        "i": bundle_items,
    }
    gz_tmp = gz_path.with_suffix(".json.gz.tmp")
    with gzip.open(gz_tmp, "wt", encoding="utf-8") as fh:
        json.dump(bundle, fh, ensure_ascii=False)
    gz_tmp.replace(gz_path)

    return {
        "meta_path": str(meta_path),
        "bundle_path": str(gz_path),
        "n_meta": len(meta_rows),
        "n_to_score": len(bundle_items),
        "n_probs": len(bundle["p"]),
        "gz_bytes": gz_path.stat().st_size,
    }


def load_all_diagnostic_cohorts() -> dict[str, dict[str, Any]]:
    """Load the 8 source cohorts, 3 extension cohorts, Pooled-Math-911, and combined blind pools."""
    from scripts.eval_pact_b1_blind260 import _merge_blind260
    from scripts.run_pact_tierA_stress_suite import _build_blindmath220_dataset
    from scripts.run_pact_wp16_suite import MATH_SOURCE_COHORTS, _load_wp16_cohorts
    from scripts.wp16_experiments import _build_pooled_math

    cohorts = _load_wp16_cohorts()
    cohorts["Pooled-Math-911"] = _build_pooled_math(cohorts, MATH_SOURCE_COHORTS)
    cohorts["BlindOmniCert-260"] = _merge_blind260(cohorts["P1_Blind120"], cohorts["B1_New140"])
    blindmath220, _ = _build_blindmath220_dataset(cohorts["BlindDeepMath-100"], cohorts["P1_Blind120"])
    cohorts["BlindMath-220"] = blindmath220
    return cohorts


def count_remaining_omni_math_candidates(used_fps: set[str], used_gids: set[str]) -> dict[str, Any]:
    """Count clean deduplicated Omni-MATH problems available in local snapshot for Stage 2."""
    if not OMNI_SNAPSHOT_PATH.is_file():
        return {"available": False, "path": str(OMNI_SNAPSHOT_PATH)}

    from ricl_experiment.datasets.manifest import normalize_problem, problem_fingerprint

    snap = json.loads(OMNI_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    recs = snap.get("records", [])
    bad_ans = ("yes", "no", "true", "false", "proven", "none", "impossible", "n/a", "inf", "infinity")
    seen_fps = set(used_fps)
    seen_gids = set(used_gids)
    by_band: dict[str, int] = collections.Counter()
    total_clean = 0

    for rec in recs:
        q = str(rec.get("problem") or "").strip()
        ans = str(rec.get("answer") if rec.get("answer") is not None else "").strip()
        gid = str(rec.get("question_group_id") or "").strip()
        if not q or not ans or len(ans) > 25:
            continue
        alow = ans.lower()
        if alow in bad_ans or re.search(r"\b(yes|no|true|false|proven|none|impossible)\b", alow):
            continue
        if not any(ch.isdigit() for ch in ans):
            continue
        qlow = q.lower()
        if any(tok in qlow[:120] for tok in ("prove", "show that")):
            continue
        if any(tok in qlow for tok in ("\\includegraphics", "http://", "https://", "<img")):
            continue
        norm = normalize_problem(q)
        if len(norm) < 25:
            continue
        fp = problem_fingerprint(norm)
        if fp in seen_fps or (gid and gid in seen_gids):
            continue
        seen_fps.add(fp)
        if gid:
            seen_gids.add(gid)
        diff = float(rec.get("difficulty") or 0.0)
        if diff < 4.5:
            band = "<4.5"
        elif diff < 5.5:
            band = "4.5-5.5"
        elif diff < 6.5:
            band = "5.5-6.5"
        else:
            band = ">=6.5"
        by_band[band] += 1
        total_clean += 1

    return {
        "available": True,
        "snapshot_total": len(recs),
        "remaining_clean_disjoint_total": total_clean,
        "by_difficulty_band": dict(sorted(by_band.items())),
    }


def sha256_file(path: Path) -> str:
    """Return lowercase hex SHA-256 of ``path``."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()
