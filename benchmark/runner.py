"""Runner: drive the harness across a list of models × rollouts.

Reads:
  * `benchmark/models.txt`         — newline-separated LiteLLM model strings.
  * `benchmark/runner_config.json` — runtime knobs (rollouts, budget, etc.).
  * `benchmark/reference/cost.json` — per-model expected per-run cost.
                                     Models not listed here require
                                     `--yes-unknown-cost` to proceed;
                                     debugging is on the user.
  * `.env`                         — API keys per provider.

Writes one `benchmark/hunts/seed_<seed>_model_<slug>_rollout_<r>.json`
per successful run, atomically (tmp + rename). Re-running with `--resume` skips
already-existing files.

CLI:

    python -m benchmark.runner --rollouts 5 --yes
    python -m benchmark.runner --models-file benchmark/models.txt --resume
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

from benchmark.dataset_prep import ensure_unpacked
from benchmark.gym import ThreatHuntEnv
from benchmark.harness import UniversalHunter, run as run_harness

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent

# AgentTrace lives next to `benchmark/` as a flat module, not on the install
# path. Add it to sys.path before import so the default `cdb-runner`
# entrypoint also produces JSONL traces in `agent_logs/` (otherwise only the
# `cdb-run` smoke entrypoint emits any). Wrapped via instrument_agent so each
# rollout's harness call gets an operational span.
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "agenttrace"))
import agenttrace as tracer  # noqa: E402

AGENTTRACE_LOGS = ROOT / "agent_logs"
# When OTEL_EXPORTER_OTLP_ENDPOINT is set (e.g. `http://jaeger:4317`),
# spans stream to that OTLP collector instead of (or in addition to) the
# console exporter. See `benchmark/run.py` for the full discussion.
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

run_harness = tracer.instrument_agent(run_harness, name="CyberDefense_Harness")
# Class-level monkey-patch so every per-rollout instance picks up the
# nested operational spans (see benchmark/run.py for the same rationale).
tracer.instrument_agent(
    ThreatHuntEnv,
    name="ThreatHuntEnv",
    methods=["reset", "step", "set_get_flags_in_submitted", "close"],
)
tracer.instrument_agent(UniversalHunter, name="ThreatHunter", methods=["think"])
DEFAULT_DATA = ROOT / "datasets" / "sample.json"
DEFAULT_MODELS = PKG / "models.txt"
DEFAULT_CONFIG = PKG / "runner_config.json"
DEFAULT_COST = PKG / "reference" / "cost.json"
DEFAULT_HUNTS_DIR = PKG / "hunts"


# --- Helpers ------------------------------------------------------------------


_PROVIDER_KEY_ENV = {
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "vertex_ai": ("GOOGLE_APPLICATION_CREDENTIALS", "VERTEXAI_PROJECT"),
    "fireworks_ai": ("FIREWORKS_API_KEY", "FIREWORKS_AI_API_KEY"),
}


def _parse_provider(model: str) -> str:
    """Pull the provider prefix off a LiteLLM model string."""
    if "/" not in model:
        return "openai"  # litellm's default for bare model names
    return model.split("/", 1)[0]


def _provider_has_key(provider: str) -> Tuple[bool, str]:
    candidates = _PROVIDER_KEY_ENV.get(provider)
    if not candidates:
        return True, "(provider not in keymap; assuming configured)"
    for c in candidates:
        if os.environ.get(c):
            return True, c
    return False, " or ".join(candidates)


def _slugify_model(model: str) -> str:
    s = model.replace("/", "__")
    return re.sub(r"[^A-Za-z0-9._-]+", "-", s).strip("-")


@dataclass
class _RunSpec:
    model: str
    provider: str
    rollout: int
    out_path: Path


@dataclass
class _RunnerConfig:
    rollouts: int = 5
    max_queries: int = 50
    max_iterations: int = 80
    temperature: float = 0.0
    timeout_s: int = 120
    max_cost_usd_per_run: Optional[float] = None
    provider_concurrency: Dict[str, int] = field(default_factory=lambda: {})


def _load_runner_config(path: Path) -> _RunnerConfig:
    if not path.exists():
        return _RunnerConfig()
    raw = json.loads(path.read_text(encoding="utf-8"))
    return _RunnerConfig(
        rollouts=int(raw.get("rollouts", 5)),
        max_queries=int(raw.get("max_queries", 50)),
        max_iterations=int(raw.get("max_iterations", 80)),
        temperature=float(raw.get("temperature", 0.0)),
        timeout_s=int(raw.get("timeout_s", 120)),
        max_cost_usd_per_run=raw.get("max_cost_usd_per_run"),
        provider_concurrency=dict(raw.get("provider_concurrency", {})),
    )


def _load_models(path: Path) -> List[str]:
    out: List[str] = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        out.append(line)
    return out


def _load_cost_table(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return dict(raw.get("models", {}))


def _format_cost(mean: float, std: float) -> str:
    lo = max(0.0, mean - std)
    hi = mean + std
    return f"~${mean:.2f} (range ${lo:.2f}–${hi:.2f})"


def _cost_estimate(
    models: List[str],
    rollouts: int,
    cost_table: Dict[str, Dict[str, Any]],
) -> Tuple[float, float, float, List[str]]:
    """Returns (mean_total, low_total, high_total, list of unknown models)."""
    mean = 0.0
    lo = 0.0
    hi = 0.0
    unknown: List[str] = []
    for m in models:
        info = cost_table.get(m)
        if not info:
            unknown.append(m)
            continue
        cm = float(info.get("cost_mean_usd", 0.0))
        cs = float(info.get("cost_std_usd", 0.0))
        mean += cm * rollouts
        lo += max(0.0, (cm - cs) * rollouts)
        hi += (cm + cs) * rollouts
    return mean, lo, hi, unknown


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=False) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def _seed_from_data(data_path: Path) -> int:
    try:
        with data_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        return int(payload.get("seed", 0))
    except Exception:  # noqa: BLE001 — callers fall back to 0
        return 0


# --- One-run worker -----------------------------------------------------------


def _execute_one(
    spec: _RunSpec,
    data_path: Path,
    cfg: _RunnerConfig,
    print_lock: threading.Lock,
) -> Tuple[_RunSpec, Optional[Dict[str, Any]], Optional[str]]:
    env = ThreatHuntEnv(data_path=data_path)
    try:
        result = run_harness(
            env,
            model=spec.model,
            max_queries=cfg.max_queries,
            max_iterations=cfg.max_iterations,
            temperature=cfg.temperature,
            timeout=cfg.timeout_s,
        )
    except Exception as exc:  # noqa: BLE001 — surface harness failures to caller
        return spec, None, f"harness exception: {exc!r}"
    finally:
        env.close()

    payload = {
        "schema_version": 1,
        "seed": result.get("seed", 0),
        "provider": spec.provider,
        "model": spec.model,
        "rollout": spec.rollout,
        "data_path": str(data_path),
        "config": {
            "max_queries": cfg.max_queries,
            "max_iterations": cfg.max_iterations,
            "temperature": cfg.temperature,
            "timeout_s": cfg.timeout_s,
        },
        "result": result,
    }

    try:
        _atomic_write_json(spec.out_path, payload)
    except Exception as exc:  # noqa: BLE001
        return spec, None, f"write failed: {exc!r}"

    with print_lock:
        out = result
        print(
            f"🟢 done {spec.model} #{spec.rollout}: "
            f"outcome={out['outcome']} ts={len(out['submitted_timestamps'])} "
            f"turns={out['turns']} cost=${out['cost_usd']:.4f} -> {spec.out_path.name}",
            file=sys.stderr,
        )
    return spec, payload, None


# --- Main ---------------------------------------------------------------------


def _build_run_specs(
    models: List[str],
    cfg: _RunnerConfig,
    seed: int,
    hunts_dir: Path,
    resume: bool,
) -> List[_RunSpec]:
    specs: List[_RunSpec] = []
    for m in models:
        provider = _parse_provider(m)
        slug = _slugify_model(m)
        for r in range(cfg.rollouts):
            out_path = hunts_dir / f"seed_{seed}_model_{slug}_rollout_{r}.json"
            if resume and out_path.exists():
                continue
            specs.append(_RunSpec(model=m, provider=provider, rollout=r, out_path=out_path))
    return specs


def _confirm(prompt: str) -> bool:
    try:
        ans = input(prompt).strip().lower()
    except EOFError:
        return False
    return ans in ("y", "yes")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the threat-hunt harness across models × rollouts.")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to sample.json.")
    p.add_argument("--models-file", type=Path, default=DEFAULT_MODELS, help="Path to models.txt.")
    p.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG, help="Path to runner_config.json."
    )
    p.add_argument(
        "--cost-file",
        type=Path,
        default=DEFAULT_COST,
        help="Path to benchmark/reference/cost.json.",
    )
    p.add_argument(
        "--hunts-dir", type=Path, default=DEFAULT_HUNTS_DIR, help="Output dir for hunt JSONs."
    )
    p.add_argument("--rollouts", type=int, default=None, help="Override rollouts from config.")
    p.add_argument(
        "--max-queries", type=int, default=None, help="Override max_queries from config."
    )
    p.add_argument("--yes", action="store_true", help="Skip the cost-estimate confirmation prompt.")
    p.add_argument(
        "--yes-unknown-cost",
        action="store_true",
        help="Allow models that are not in benchmark/reference/cost.json (debugging is on you).",
    )
    p.add_argument(
        "--resume", action="store_true", help="Skip runs whose hunt JSON already exists."
    )
    p.add_argument(
        "--max-workers",
        type=int,
        default=4,
        help="Upper bound on the global thread-pool size; per-provider concurrency takes precedence.",
    )
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    load_dotenv()
    args = parse_args(argv)

    ensure_unpacked(args.data.parent)
    if not args.data.exists():
        print(f"error: data file not found: {args.data}", file=sys.stderr)
        return 1

    cfg = _load_runner_config(args.config)
    if args.rollouts is not None:
        cfg.rollouts = args.rollouts
    if args.max_queries is not None:
        cfg.max_queries = args.max_queries

    models = _load_models(args.models_file)
    if not models:
        print(f"error: no models in {args.models_file}", file=sys.stderr)
        return 1

    cost_table = _load_cost_table(args.cost_file)
    seed = _seed_from_data(args.data)

    # Filter by API key availability ------------------------------------------------
    runnable: List[str] = []
    for m in models:
        provider = _parse_provider(m)
        ok, key_name = _provider_has_key(provider)
        if not ok:
            print(f"warn: skipping {m}: no env var set ({key_name})", file=sys.stderr)
            continue
        runnable.append(m)
    if not runnable:
        print("error: no runnable models (missing API keys)", file=sys.stderr)
        return 1

    # Cost estimate / unknown-model warning ----------------------------------------
    mean, lo, hi, unknown = _cost_estimate(runnable, cfg.rollouts, cost_table)
    n_total = len(runnable) * cfg.rollouts
    print(
        f"Plan: {len(runnable)} model(s) × {cfg.rollouts} rollout(s) = {n_total} run(s)",
        file=sys.stderr,
    )
    if unknown:
        msg = (
            "warn: cost not clear for the following models (debugging is on you):\n  - "
            + "\n  - ".join(unknown)
        )
        print(msg, file=sys.stderr)
        if not args.yes_unknown_cost:
            print(
                "error: pass --yes-unknown-cost to allow these, or remove them from models.txt.",
                file=sys.stderr,
            )
            return 2
    print(
        f"Expected cost: {_format_cost(mean, hi - mean)} (sum across known-cost models)",
        file=sys.stderr,
    )

    if not args.yes:
        if not _confirm("Continue? [y/N] "):
            print("aborted.", file=sys.stderr)
            return 1

    # Build run specs --------------------------------------------------------------
    specs = _build_run_specs(runnable, cfg, seed, args.hunts_dir, args.resume)
    if not specs:
        print("nothing to do (resume left no work).", file=sys.stderr)
        return 0
    print(f"executing {len(specs)} run(s) ...", file=sys.stderr)

    # Execute with provider-aware concurrency --------------------------------------
    print_lock = threading.Lock()
    provider_workers: Dict[str, int] = {
        p: max(1, int(n)) for p, n in cfg.provider_concurrency.items()
    }
    by_provider: Dict[str, List[_RunSpec]] = {}
    for s in specs:
        by_provider.setdefault(s.provider, []).append(s)

    n_failed = 0
    n_ok = 0
    futures = []
    pool_size = min(args.max_workers, max(1, sum(provider_workers.get(p, 1) for p in by_provider)))
    with ThreadPoolExecutor(max_workers=pool_size) as pool:
        for provider, plist in by_provider.items():
            limit = provider_workers.get(provider, 1)
            sem = threading.Semaphore(limit)

            def _wrapped(spec=None, sem=sem):
                with sem:
                    return _execute_one(spec, args.data, cfg, print_lock)

            for spec in plist:
                futures.append(pool.submit(_wrapped, spec=spec))
        for fut in as_completed(futures):
            spec, _payload, err = fut.result()
            if err:
                n_failed += 1
                with print_lock:
                    print(f"  FAIL {spec.model} #{spec.rollout}: {err}", file=sys.stderr)
            else:
                n_ok += 1

    print(f"runs complete: ok={n_ok} fail={n_failed}", file=sys.stderr)
    return 0 if n_failed == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
