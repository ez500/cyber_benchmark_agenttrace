"""Threat-hunting harness.

A harness drives a model through the gym until it submits its findings (or
terminates / is truncated). Swap this file with your own if you want to
benchmark a different agent implementation — see the README.

The public surface is a single function:

    result = run(env, model="openai/gpt-5")

Returning a `dict` the caller can print or persist.

This stub is a placeholder. Replace the body with the production implementation.
"""

from __future__ import annotations

from typing import Any, Dict

from benchmark.gym import ThreatHuntEnv


def run(env: ThreatHuntEnv, model: str) -> Dict[str, Any]:
    """Drive `env` using `model` and return a result dict."""
    obs, info = env.reset()

    # TODO(production): drive the model with a LiteLLM completion loop,
    # issue queries via `env.step`, detect when the agent has submitted
    # its answer, and build the final result payload.

    return {
        "model": model,
        "outcome": "stub",
        "turns": 0,
        "result": None,
        "briefing_preview": (obs or "")[:200],
        "env_info": info,
    }
