"""Single-run smoke entrypoint: load a data file, run the harness once, print."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Optional


from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "agenttrace"))

import agenttrace as tracer

from benchmark.dataset_prep import ensure_unpacked
from benchmark.gym import ThreatHuntEnv
from benchmark.harness import UniversalHunter, run as run_harness

DEFAULT_DATA = PROJECT_ROOT / "datasets" / "sample.json"

AGENTTRACE_LOGS = PROJECT_ROOT / "agent_logs"

# Streaming vs offline:
#   * If `OTEL_EXPORTER_OTLP_ENDPOINT` is set (e.g. `http://jaeger:4317`),
#     AgentTrace streams every span to that OTLP collector — Jaeger picks
#     them up and renders the causal tree under the configured service.
#   * If it's unset, the exporter falls back to the OTel console exporter
#     and the JSONL mirror remains the only durable sink.
#   * Set `AGENTTRACE_MIRROR_JSONL=0` to suppress the JSONL mirror entirely
#     when you're only viewing in Jaeger and don't want a double sink.
_otel_endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT") or None
_mirror_jsonl = os.getenv("AGENTTRACE_MIRROR_JSONL", "1").lower() not in ("0", "false", "no")
tracer.init(
    enable_otel=True,
    auto_instrument=True,
    log_dir=AGENTTRACE_LOGS,
    otel_endpoint=_otel_endpoint,
    service_name=os.getenv("OTEL_SERVICE_NAME", "AgentTrace_logging"),
    mirror_contextual_to_jsonl=_mirror_jsonl,
)


run_logged_harness = tracer.instrument_agent(run_harness, name="CyberDefense_Harness")
# Sanity check: `instrument_agent` must return a wrapped callable. Earlier
# versions silently no-op'd on plain functions; surface that loudly here so
# a regression doesn't quietly disable tracing again.
assert callable(run_logged_harness), "instrument_agent did not return a callable"

# Class-level wrapping: monkey-patches every future instance so the
# per-turn `env.step(sql)` / `agent.think(obs)` calls land as nested
# operational spans under the outer harness span. Without this, the only
# events on disk are the single outer harness start/complete pair (which is
# all the previous run produced).
tracer.instrument_agent(
    ThreatHuntEnv,
    name="ThreatHuntEnv",
    methods=["reset", "step", "set_get_flags_in_submitted", "close"],
)
tracer.instrument_agent(UniversalHunter, name="ThreatHunter", methods=["think"])


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Smoke-test the Cyber Defense Benchmark on a single (data, model) pair. "
            "For the full validation pipeline use `benchmark.runner` + `benchmark.make_plots`."
        )
    )
    p.add_argument(
        "--data", type=Path, default=DEFAULT_DATA, help="Path to the benchmark data file."
    )
    p.add_argument("--model", default="openai/gpt-5", help="LiteLLM model string.")
    p.add_argument(
        "--max-queries", type=int, default=50, help="Cap on env queries the agent can issue."
    )
    p.add_argument("--max-iterations", type=int, default=80, help="Cap on outer agent iterations.")
    p.add_argument("--temperature", type=float, default=0.0, help="LiteLLM completion temperature.")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    load_dotenv()
    args = parse_args(argv)

    ensure_unpacked(args.data.parent)
    if not args.data.exists():
        print(f"error: data file not found: {args.data}", file=sys.stderr)
        return 1

    env = ThreatHuntEnv(data_path=args.data)
    result = run_logged_harness(
        env,
        model=args.model,
        max_queries=args.max_queries,
        max_iterations=args.max_iterations,
        temperature=args.temperature,
    )
    env.close()

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
