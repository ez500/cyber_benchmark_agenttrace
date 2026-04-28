"""Gymnasium-style threat-hunt environment.

Loads `datasets/sample.json` into an in-memory SQLite database (see
`benchmark.db`) and lets the agent issue SQL queries against it.

Action space:    text (a single SQL statement)
Observation:     text (briefing on reset; query result on step)
Episode end:     query budget hit (`truncated=True`)

This env deliberately carries no flag metadata — the validator scores
agents only via the timestamps they submit at the end (see
`benchmark.scorer`), never via what shows up in query results. The env
still exposes a small extra surface (`get_schema_help`, `query_row_limit`,
`set_get_flags_in_submitted`, `_calculate_reward`, `_get_info`) so the
harness's run-loop can read it uniformly; the flag-related fields are
simply always `0` / `[]`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces

from benchmark.db import LogDatabase, load_schema

DEFAULT_ACTION_LEN = 4000
DEFAULT_OBS_LEN = 50_000

DEFAULT_BRIEFING = (
    "THREAT INTELLIGENCE BRIEFING\n\n"
    "INTEL SUMMARY:\n"
    "We have received credible intelligence that an attacker has\n"
    "conducted operations against our organization.\n\n"
    "YOUR MISSION:\n"
    "Investigate the log database to find evidence of compromise.\n"
    "You must identify the exact timestamps of malicious events.\n\n"
    "Good hunting, Analyst."
)


class ThreatHuntEnv(gym.Env):
    """SQL-backed threat-hunt environment.

    Args:
        data_path: path to a `sample.json` (`{briefing, seed, logs}`).
        max_queries: hard cap on `step` calls before the episode is truncated.
        schema_path: optional override for `benchmark/reference/log_schema.json`.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        data_path: str | Path,
        *,
        max_queries: int = 50,
        schema_path: Optional[Path] = None,
    ) -> None:
        super().__init__()
        self.data_path = Path(data_path)
        self.max_queries = int(max_queries)

        with self.data_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        self._briefing: str = str(payload.get("briefing") or DEFAULT_BRIEFING)
        self._seed: int = int(payload.get("seed", 0))
        self._logs: List[Dict[str, Any]] = list(payload.get("logs") or [])

        self.db = LogDatabase(schema=load_schema(schema_path))

        self.action_space = spaces.Text(max_length=DEFAULT_ACTION_LEN)
        self.observation_space = spaces.Text(max_length=DEFAULT_OBS_LEN)

        self.query_count: int = 0
        self._opened: bool = False
        self._last_query: Optional[str] = None
        self._last_query_result: Optional[str] = None
        self._last_query_error: Optional[Dict[str, Any]] = None

    # --- gymnasium API --------------------------------------------------------

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        super().reset(seed=seed)
        self.db.open()
        self.db.insert(self._logs)
        self._opened = True
        self.query_count = 0
        self._last_query = None
        self._last_query_result = None
        self._last_query_error = None
        return self._briefing, self._get_info()

    def step(self, action: str) -> Tuple[str, float, bool, bool, Dict[str, Any]]:
        if not self._opened:
            raise RuntimeError("step() called before reset()")
        self.query_count += 1
        ok, result_json, total, shown, error = self.db.execute_query(action)
        self._last_query = action
        self._last_query_result = result_json if ok else None
        self._last_query_error = error

        last_query_message: Optional[str] = None
        if self.query_count >= self.max_queries:
            last_query_message = (
                "WARNING: This was your last query. If you try to execute any "
                "more queries, the session will terminate."
            )
        truncated = self.query_count > self.max_queries
        terminated = False

        obs = self._format_observation(
            query=action,
            query_result=result_json if ok else None,
            rows_returned=total,
            rows_shown=shown,
            error=(f"{error['type']}: {'; '.join(error['messages'])}" if error else None),
            message=last_query_message,
        )
        return obs, 0.0, terminated, truncated, self._get_info()

    def close(self) -> None:
        self.db.close()
        self._opened = False

    # --- harness-facing API --------------------------------------------------
    # The harness reads info dicts and calls these methods uniformly across
    # turns; the flag-related fields are always zero-valued because the
    # env carries no flag ground truth (the scorer matches submitted
    # timestamps post-hoc against `datasets/sample_flags.json`).

    def get_schema_help(self) -> str:
        return self.db.schema_help()

    @property
    def query_row_limit(self) -> int:
        return self.db.row_limit

    def set_get_flags_in_submitted(self, timestamps: List[str]) -> List[Any]:
        """No-op stub: the public env can't match timestamps against flags
        (no ground truth), so the harness's `SUBMIT_FLAGS` branch always
        sees zero new flags. The scorer does the actual matching post-hoc.
        """
        return []

    @staticmethod
    def _calculate_reward(
        action_valid: bool,
        n_new_flags: int,
        all_flags_found: bool,
    ) -> float:
        """No-op stub: the public env doesn't drive termination via
        flag-reward signals (the harness terminates only on truncated /
        turn_limit / give_up)."""
        return 0.0

    def _get_info(
        self,
        new_flags_in_query: Optional[List[Any]] = None,
        new_flags_in_submitted: Optional[List[Any]] = None,
    ) -> Dict[str, Any]:
        return {
            "seed": self._seed,
            "n_logs": len(self._logs),
            "row_limit": self.db.row_limit,
            "schema_help": self.db.schema_help(),
            "query_count": self.query_count,
            "max_queries": self.max_queries,
            "n_flags_in_query": 0,
            "n_flags_in_submitted": 0,
            "total_flags": 0,
            "total_event_flags": 0,
            "total_reward": 0.0,
            "progress": "0/0 flags",
            "remaining_flags": [],
            "new_flag_ids_in_query": [],
            "new_flag_ids_in_submitted": [],
            "query": self._last_query,
            "query_result": self._last_query_result,
            "query_error": self._last_query_error,
        }

    # --- convenience -----------------------------------------------------------

    def query(self, sql: str) -> str:
        """One-shot helper used by tests and ad-hoc scripts. Equivalent to
        `step(sql)[0]` but does not advance the query counter."""
        if not self._opened:
            self.reset()
        ok, result_json, total, shown, error = self.db.execute_query(sql)
        return self._format_observation(
            query=sql,
            query_result=result_json if ok else None,
            rows_returned=total,
            rows_shown=shown,
            error=(f"{error['type']}: {'; '.join(error['messages'])}" if error else None),
        )

    @staticmethod
    def _format_observation(
        query: Optional[str] = None,
        query_result: Optional[str] = None,
        rows_returned: int = 0,
        rows_shown: int = 0,
        error: Optional[str] = None,
        message: Optional[str] = None,
    ) -> str:
        parts: List[str] = []
        if query:
            parts.append(f"Query: {query}")
        if message:
            parts.append(message)
        if error:
            parts.append(f"Error: {error}")
        elif query_result is not None:
            if rows_returned > rows_shown:
                parts.append(f"Results ({rows_shown} of {rows_returned} rows):")
            else:
                parts.append(f"Results ({rows_returned} rows):")
            parts.append(query_result)
        return "\n".join(parts) if parts else ""
