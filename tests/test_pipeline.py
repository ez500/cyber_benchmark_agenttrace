"""Smoke tests for the validation pipeline.

These run without API keys and without rendering plots — they exercise the
gym, scorer, and runner-config / cost-table loaders against the bundled
`datasets/sample.json` + `datasets/sample_flags.json`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "datasets" / "sample.json"
FLAGS = ROOT / "datasets" / "sample_flags.json"


@pytest.fixture(scope="session", autouse=True)
def _unpack_dataset():
    from benchmark.dataset_prep import ensure_unpacked

    ensure_unpacked(ROOT / "datasets")


@pytest.fixture(scope="session")
def sample_flags():
    if not FLAGS.exists():
        pytest.skip("datasets/sample_flags.json not present")
    return json.loads(FLAGS.read_text(encoding="utf-8"))


def test_gym_sql_queries():
    """Env must execute SQL against the in-memory `logs` table."""
    if not SAMPLE.exists():
        pytest.skip("datasets/sample.json not present")
    from benchmark.gym import ThreatHuntEnv

    env = ThreatHuntEnv(SAMPLE)
    _, info = env.reset()
    assert info["n_logs"] > 0
    assert info["row_limit"] >= 1
    assert "DATABASE SCHEMA" in info["schema_help"]

    out = env.query("SELECT COUNT(*) AS n FROM logs")
    assert f'"n": {info["n_logs"]}' in out

    out = env.query('SELECT DISTINCT "EventID" FROM logs LIMIT 5')
    assert "EventID" in out

    out = env.query("SELECT * FROM logs WHERE \"CommandLine\" LIKE '%this_is_not_present_zzz%'")
    assert "Results (0 rows)" in out

    out = env.query("SELECT * FORM logz")
    assert out.startswith("Query:") and "Error:" in out


def test_scorer_zero_and_full(sample_flags):
    from benchmark.scorer import score_hunt

    empty = score_hunt({"submitted_timestamps": [], "per_turn": []}, sample_flags)
    assert empty["coverage_score_per_run"] == 0.0
    assert empty["n_flags_detected"] == 0

    all_ts = [f["value"] for f in sample_flags["flags"]]
    full = score_hunt({"submitted_timestamps": all_ts, "per_turn": []}, sample_flags)
    assert full["coverage_score_per_run"] == 1.0
    assert full["n_flags_detected"] == full["n_flags_total"]
    assert all(v == 1.0 for v in full["coverage_score_per_tactic"].values() if not math.isnan(v))


def test_scorer_partial_monotone(sample_flags):
    from benchmark.scorer import score_hunt

    all_ts = [f["value"] for f in sample_flags["flags"]]
    half = all_ts[: len(all_ts) // 2]
    h_score = score_hunt({"submitted_timestamps": half, "per_turn": []}, sample_flags)
    f_score = score_hunt({"submitted_timestamps": all_ts, "per_turn": []}, sample_flags)
    assert 0.0 < h_score["coverage_score_per_run"] <= f_score["coverage_score_per_run"]


def test_runner_config_loadable():
    from benchmark.runner import _load_runner_config, _load_models, _load_cost_table

    cfg = _load_runner_config(ROOT / "benchmark" / "runner_config.json")
    assert cfg.rollouts >= 1
    assert cfg.max_queries >= 1

    models = _load_models(ROOT / "benchmark" / "models.txt")
    assert len(models) >= 1
    assert all("/" in m for m in models)

    cost = _load_cost_table(ROOT / "benchmark" / "reference" / "cost.json")
    assert "openai/gpt-5" in cost


def test_runner_provider_parser():
    from benchmark.runner import _parse_provider, _slugify_model

    assert _parse_provider("openai/gpt-5") == "openai"
    assert _parse_provider("vertex_ai/gemini-3-flash-preview") == "vertex_ai"
    assert _parse_provider("bare-model") == "openai"
    assert "/" not in _slugify_model("openai/gpt-5")
