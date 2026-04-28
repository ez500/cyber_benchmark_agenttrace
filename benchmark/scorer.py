"""Scorer: convert a hunt result into a Way-5-equivalent coverage score.

Inputs:
  * `hunt`            — a `dict` shaped like the harness/runner output. We use
                        only `submitted_timestamps` (list[str]) and `per_turn`.
  * `sample_flags`    — the loaded `datasets/sample_flags.json` (or path).

Algorithm (per-(chain, step) → per-tactic → per-run):

  1. Normalize `submitted_timestamps` to canonical UTC ISO-8601.
  2. For each (chain_idx, step_idx) bucket in `flags`:
       coverable = ⋃ narrative_steps over flags with relevance ∈ {1, 2}
       detected  = ⋃ narrative_steps over flags whose `value` is in `submitted`
       ratio = |detected| / |coverable|   (skip if coverable is empty)
  3. For each tactic id `t` in `tactic_ids`:
       step_scores = [ratio[(c, s)] for (c, s) where step.tactics ∋ t and step has coverable]
       coverage_score_per_tactic[t] = mean(step_scores) if step_scores else NaN
  4. coverage_score_per_run = mean over tactics whose score is not NaN

Also computes a per-turn cumulative trace from `hunt["per_turn"]` for the
diff plot (plot_per_turn_coverage equivalent on this simplified contract).
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

# --- Helpers ------------------------------------------------------------------


def _canon_ts(ts: str) -> Optional[str]:
    """Canonicalize an ISO-8601 timestamp to UTC microsecond precision.

    Returns `None` if the string isn't parseable. Strings that already match
    are returned in canonical form (`YYYY-MM-DDTHH:MM:SS[.ffffff]Z`). We use
    canonical form as the matching key against `flag.value` (which is already
    canonical UTC in `sample_flags.json`).
    """
    if ts is None:
        return None
    s = str(ts).strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    iso = dt.isoformat().replace("+00:00", "Z")
    # Make sure we always report microsecond precision so it lines up with the
    # campaign's `value` strings.
    if "." not in iso and iso.endswith("Z"):
        iso = iso[:-1] + ".000000Z"
    return iso


def _canon_set(items: Iterable[str]) -> set:
    out = set()
    for x in items:
        c = _canon_ts(x)
        if c is not None:
            out.add(c)
    return out


def _load_flags(sample_flags: Union[Dict[str, Any], str, Path]) -> Dict[str, Any]:
    if isinstance(sample_flags, dict):
        return sample_flags
    return json.loads(Path(sample_flags).read_text(encoding="utf-8"))


# --- Core scoring -------------------------------------------------------------


def score_hunt(
    hunt: Dict[str, Any],
    sample_flags: Union[Dict[str, Any], str, Path],
) -> Dict[str, Any]:
    """Return a structured score for one hunt result."""
    flags_doc = _load_flags(sample_flags)
    flags = flags_doc.get("flags", [])
    chains = flags_doc.get("chains", [])
    declared_tactics: List[str] = list(flags_doc.get("tactic_ids", []))

    # Build (chain, step) -> step record (for tactics)
    step_tactics: Dict[Tuple[int, int], List[str]] = {}
    for chain in chains:
        cidx = int(chain["chain_idx"])
        for step in chain.get("steps", []):
            sidx = int(step["step_idx"])
            step_tactics[(cidx, sidx)] = list(step.get("tactics", []))

    submitted = _canon_set(hunt.get("submitted_timestamps") or [])

    # Aggregate flags per (chain, step) into coverable / detected narrative-step sets
    coverable_ns: Dict[Tuple[int, int], set] = defaultdict(set)
    detected_ns: Dict[Tuple[int, int], set] = defaultdict(set)
    flags_in_submitted: Dict[Tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)
    flags_total: Dict[Tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)
    for f in flags:
        cidx = int(f["chain_idx"])
        sidx = int(f["step_idx"])
        ns = list(f.get("narrative_steps") or [])
        coverable_ns[(cidx, sidx)].update(int(n) for n in ns)
        flags_total[(cidx, sidx)].append(f)
        v = _canon_ts(f.get("value"))
        if v is not None and v in submitted:
            detected_ns[(cidx, sidx)].update(int(n) for n in ns)
            flags_in_submitted[(cidx, sidx)].append(f)

    per_step_ratio: Dict[Tuple[int, int], float] = {}
    for key, cov in coverable_ns.items():
        if not cov:
            continue
        det = detected_ns.get(key, set())
        per_step_ratio[key] = len(det & cov) / len(cov)

    # Per-tactic mean over steps that mention it AND have coverable evidence
    by_tactic: Dict[str, List[float]] = defaultdict(list)
    for key, ratio in per_step_ratio.items():
        for tac in step_tactics.get(key, []):
            by_tactic[tac].append(ratio)

    coverage_per_tactic: Dict[str, float] = {}
    for tac in declared_tactics:
        scores = by_tactic.get(tac, [])
        coverage_per_tactic[tac] = (sum(scores) / len(scores)) if scores else math.nan

    # Run-level mean over visited (non-NaN) tactics
    visited = [s for s in coverage_per_tactic.values() if not math.isnan(s)]
    coverage_per_run = (sum(visited) / len(visited)) if visited else math.nan

    # Per-turn cumulative submitted count + cumulative coverage proxy -----------
    per_turn = list(hunt.get("per_turn") or [])
    cumulative_submitted = 0
    n_total_flags = sum(1 for f in flags)  # relevance ∈ {1,2}
    detected_flag_values = {_canon_ts(f["value"]) for f in flags}
    detected_flag_values.discard(None)
    per_turn_trace: List[Dict[str, Any]] = []

    # Reconstruct submission order from per_turn[].n_new_submitted assuming the
    # harness appended in order. We don't have per-turn timestamps, so the diff
    # plot uses the `n_new_submitted` series directly.
    for entry in per_turn:
        cumulative_submitted += int(entry.get("n_new_submitted", 0))
        per_turn_trace.append(
            {
                "turn": int(entry.get("turn", len(per_turn_trace) + 1)),
                "n_new_submitted": int(entry.get("n_new_submitted", 0)),
                "cumulative_submitted": cumulative_submitted,
                "queries_used": int(entry.get("queries_used", 0)),
            }
        )

    # Count detected flag IDs (flags whose value is in submitted) for parity
    n_detected = sum(len(v) for v in flags_in_submitted.values())

    return {
        "coverage_score_per_run": coverage_per_run,
        "coverage_score_per_tactic": coverage_per_tactic,
        "per_step_ratio": {f"{c}:{s}": r for (c, s), r in per_step_ratio.items()},
        "n_flags_total": n_total_flags,
        "n_flags_detected": n_detected,
        "flags_pct_detected": (n_detected / n_total_flags) if n_total_flags else 0.0,
        "submitted_count": len(submitted),
        "per_turn": per_turn_trace,
    }


def score_hunt_file(
    hunt_path: Union[str, Path], sample_flags: Union[Dict[str, Any], str, Path]
) -> Dict[str, Any]:
    """Convenience wrapper: read a hunt JSON written by the runner and score it.

    The runner writes `{ ..., "result": <harness output> }`; this function digs
    `result` out before scoring.
    """
    payload = json.loads(Path(hunt_path).read_text(encoding="utf-8"))
    hunt = payload.get("result", payload)
    score = score_hunt(hunt, sample_flags)
    score["model"] = payload.get("model") or hunt.get("model")
    score["provider"] = payload.get("provider")
    score["rollout"] = payload.get("rollout")
    score["seed"] = payload.get("seed", hunt.get("seed", 0))
    score["cost_usd"] = float(hunt.get("cost_usd", 0.0))
    score["turns"] = int(hunt.get("turns", 0))
    score["outcome"] = hunt.get("outcome")
    return score
