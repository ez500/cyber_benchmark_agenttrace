"""Single-run smoke entrypoint: load a data file, run the harness once, print."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv

from benchmark.dataset_prep import ensure_unpacked
from benchmark.gym import ThreatHuntEnv
from benchmark.harness import run as run_harness

DEFAULT_DATA = Path(__file__).resolve().parent.parent / "datasets" / "sample.json"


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
    result = run_harness(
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
