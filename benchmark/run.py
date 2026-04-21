"""Benchmark entrypoint: load a data file, run the harness, print the result."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv

from benchmark.gym import ThreatHuntEnv
from benchmark.harness import run as run_harness

DEFAULT_DATA = Path(__file__).resolve().parent.parent / "datasets" / "sample.json"


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the Cyber Defense Benchmark.")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to the benchmark data file.")
    p.add_argument("--model", default="openai/gpt-5", help="LiteLLM model string.")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    load_dotenv()
    args = parse_args(argv)

    if not args.data.exists():
        print(f"error: data file not found: {args.data}", file=sys.stderr)
        return 1

    env = ThreatHuntEnv(data_path=args.data)
    result = run_harness(env, model=args.model)
    env.close()

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
