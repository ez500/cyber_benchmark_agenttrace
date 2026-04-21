"""Threat-hunting gym.

The gym wraps a single data file and exposes a Gymnasium-style interface so a
harness can query it and receive observations.

Usage (from `run.py`):

    env = ThreatHuntEnv(data_path="datasets/sample.json")
    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step(action)

Action space: a SQL query string (text).
Observation space: a text string containing the query result.

This stub is a placeholder. Replace the body with the production implementation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces


class ThreatHuntEnv(gym.Env):
    """Placeholder environment. Body intentionally minimal."""

    metadata = {"render_modes": ["human"]}

    def __init__(self, data_path: str | Path, render_mode: Optional[str] = None):
        super().__init__()
        self.data_path = Path(data_path)
        self.render_mode = render_mode

        self.action_space = spaces.Text(max_length=2000)
        self.observation_space = spaces.Text(max_length=50000)

        self._data: Optional[Dict[str, Any]] = None
        self._step_count = 0

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        super().reset(seed=seed)
        self._data = json.loads(self.data_path.read_text())
        self._step_count = 0

        briefing = self._data.get("briefing", "A threat-intel briefing goes here.")
        info = {"data_path": str(self.data_path)}
        return briefing, info

    def step(self, action: str) -> Tuple[str, float, bool, bool, Dict[str, Any]]:
        self._step_count += 1
        # TODO(production): execute `action` against the underlying log store,
        # return the query result as observation and the terminal reward when
        # the harness has found sufficient evidence.
        observation = ""
        reward = 0.0
        terminated = False
        truncated = False
        info: Dict[str, Any] = {"step": self._step_count}
        return observation, reward, terminated, truncated, info

    def render(self):
        return None

    def close(self):
        self._data = None
