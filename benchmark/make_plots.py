"""Render the three validation plots from the hunts in `benchmark/hunts/`.

Outputs (under `outputs/`):

  * `diff.png` + `diff.json`     — per-turn cumulative coverage_score_per_run
                                   (one line per (model, rollout)) plus
                                   end-of-run outcome markers.
  * `pareto.png` + `pareto.json` — per-model mean cost vs mean coverage with
                                   std-deviation error bars and the convex
                                   pareto frontier.
  * `radar.png` + `radar.json`   — per-tactic mean coverage radar with one
                                   polygon per model.

Reads:
  * `datasets/sample_flags.json` — opaque ground truth.
  * `benchmark/reference/tactics.json` — TA#### -> human name mapping (for radar).
  * `benchmark/reference/cost.json`    — display_name + provider lookups (optional).

CLI:

    python -m benchmark.make_plots                       # use defaults
    python -m benchmark.make_plots --hunts-dir custom/   # override input dir
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import plotly.graph_objects as go

from benchmark.dataset_prep import ensure_unpacked
from benchmark.scorer import score_hunt

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent
DEFAULT_HUNTS_DIR = PKG / "hunts"
DEFAULT_FLAGS_PATH = ROOT / "datasets" / "sample_flags.json"
DEFAULT_TACTICS_PATH = PKG / "reference" / "tactics.json"
DEFAULT_COST_PATH = PKG / "reference" / "cost.json"
DEFAULT_OUTPUTS_DIR = ROOT / "outputs"

PALETTE = [
    "#11A579",
    "#3969AC",
    "#F2B701",
    "#E73F74",
    "#80BA5A",
    "#E68310",
    "#008695",
    "#CF1C90",
    "#f97b72",
    "#4b4b8f",
    "#A5AA99",
    "#7F3C8D",
]


# --- IO ----------------------------------------------------------------------


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_hunts(hunts_dir: Path) -> List[Dict[str, Any]]:
    out = []
    for fp in sorted(hunts_dir.glob("seed_*_model_*_rollout_*.json")):
        try:
            out.append(_load_json(fp))
        except Exception as exc:  # noqa: BLE001
            print(f"warn: skipping unreadable {fp}: {exc}", file=sys.stderr)
    return out


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _atomic_write_image(fig: go.Figure, path: Path, width: int, height: int) -> None:
    """Render the figure to PNG and atomically replace `path`.

    Kaleido derives format from the suffix, so we render straight to the final
    extension into a sibling temp file (`<name>.partial.png`) and rename. This
    keeps the write atomic even though we cannot use `*.tmp`.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix or ".png"
    tmp = path.with_name(path.stem + ".partial" + suffix)
    fig.write_image(str(tmp), width=width, height=height, scale=2, format=suffix.lstrip("."))
    tmp.replace(path)


# --- Helpers -----------------------------------------------------------------


def _model_color(model_to_idx: Dict[str, int], model: str) -> str:
    if model not in model_to_idx:
        model_to_idx[model] = len(model_to_idx)
    return PALETTE[model_to_idx[model] % len(PALETTE)]


def _model_display(model: str, cost_models: Dict[str, Any]) -> str:
    info = cost_models.get(model)
    if isinstance(info, dict) and info.get("display_name"):
        return str(info["display_name"])
    # Fallback: strip provider prefix
    return model.split("/", 1)[-1]


def _model_provider(model: str, cost_models: Dict[str, Any]) -> str:
    info = cost_models.get(model)
    if isinstance(info, dict) and info.get("provider"):
        return str(info["provider"])
    return model.split("/", 1)[0] if "/" in model else "unknown"


def _build_per_turn_curve(
    hunt_payload: Dict[str, Any],
    flags_doc: Dict[str, Any],
    max_turn: int,
) -> List[float]:
    """Re-score the hunt at every turn using the cumulative submission set."""
    result = hunt_payload.get("result", hunt_payload)
    per_turn = result.get("per_turn") or []
    cumulative: List[str] = []
    curve: List[float] = []
    for entry in per_turn:
        new = entry.get("new_timestamps") or []
        cumulative.extend([str(x) for x in new])
        score = score_hunt({"submitted_timestamps": list(cumulative), "per_turn": []}, flags_doc)
        s = score["coverage_score_per_run"]
        curve.append(0.0 if (s is None or (isinstance(s, float) and math.isnan(s))) else float(s))
    while len(curve) < max_turn:
        curve.append(curve[-1] if curve else 0.0)
    return curve[:max_turn]


# --- Diff plot ---------------------------------------------------------------


def build_diff(
    hunts: List[Dict[str, Any]],
    flags_doc: Dict[str, Any],
    cost_models: Dict[str, Any],
) -> Tuple[Dict[str, Any], go.Figure]:
    if not hunts:
        return {
            "x_axis_label": "Turn",
            "y_axis_label": "Coverage Score",
            "lines": [],
            "points": [],
        }, go.Figure()

    max_turn = max(int(h.get("result", h).get("turns", 0)) for h in hunts) or 1
    model_to_idx: Dict[str, int] = {}
    lines: List[Dict[str, Any]] = []
    points: List[Dict[str, Any]] = []

    for h in hunts:
        result = h.get("result", h)
        model = h.get("model") or result.get("model") or "unknown"
        rollout = h.get("rollout", 0)
        color = _model_color(model_to_idx, model)
        display = _model_display(model, cost_models)
        curve = _build_per_turn_curve(h, flags_doc, max_turn)
        x = list(range(1, len(curve) + 1))
        lines.append(
            {
                "x": [float(v) for v in x],
                "y": [float(v) for v in curve],
                "name": f"{display} #{rollout}",
                "llm": model,
                "display_name": display,
                "rollout": int(rollout),
                "color": color,
            }
        )
        outcome = str(result.get("outcome") or "")
        if outcome and curve:
            points.append({"x": float(len(curve)), "y": float(curve[-1]), "name": outcome})

    fig = go.Figure()
    for line in lines:
        fig.add_trace(
            go.Scatter(
                x=line["x"],
                y=line["y"],
                mode="lines",
                name=line["name"],
                line={"color": line["color"], "width": 2},
                hovertemplate="turn=%{x}<br>coverage=%{y:.3f}<extra>" + line["name"] + "</extra>",
            )
        )
    if points:
        fig.add_trace(
            go.Scatter(
                x=[p["x"] for p in points],
                y=[p["y"] for p in points],
                mode="markers",
                marker={"size": 8, "symbol": "x", "color": "#444"},
                text=[p["name"] for p in points],
                name="end-of-run",
                hovertemplate="turn=%{x}<br>coverage=%{y:.3f}<br>%{text}<extra></extra>",
            )
        )
    fig.update_layout(
        title="Per-turn cumulative coverage score",
        xaxis_title="Turn",
        yaxis_title="Coverage Score",
        yaxis_range=[0, 1.0],
        template="plotly_white",
        legend={"orientation": "v", "yanchor": "top", "y": 1.0, "xanchor": "left", "x": 1.02},
    )
    return {
        "x_axis_label": "Turn",
        "y_axis_label": "Coverage Score",
        "lines": lines,
        "points": points,
    }, fig


# --- Pareto plot -------------------------------------------------------------


def build_pareto(
    hunts: List[Dict[str, Any]],
    flags_doc: Dict[str, Any],
    cost_models: Dict[str, Any],
) -> Tuple[Dict[str, Any], go.Figure]:
    if not hunts:
        return {
            "title": None,
            "x_axis_label": "Mean Total Cost",
            "y_axis_label": "Mean Coverage Score (Per-Run Average)",
            "points": [],
            "pareto_frontier": [],
        }, go.Figure()

    by_model: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    for h in hunts:
        result = h.get("result", h)
        model = h.get("model") or result.get("model") or "unknown"
        cost = float(result.get("cost_usd", 0.0))
        score = score_hunt(result, flags_doc)["coverage_score_per_run"]
        if score is None or (isinstance(score, float) and math.isnan(score)):
            score = 0.0
        by_model[model].append((cost, float(score)))

    model_to_idx: Dict[str, int] = {}
    points: List[Dict[str, Any]] = []
    for model, samples in sorted(by_model.items()):
        xs = [s[0] for s in samples]
        ys = [s[1] for s in samples]
        x_mean = statistics.fmean(xs) if xs else 0.0
        y_mean = statistics.fmean(ys) if ys else 0.0
        x_err = statistics.pstdev(xs) if len(xs) > 1 else 0.0
        y_err = statistics.pstdev(ys) if len(ys) > 1 else 0.0
        color = _model_color(model_to_idx, model)
        points.append(
            {
                "llm": model,
                "display_name": _model_display(model, cost_models),
                "color": color,
                "provider": _model_provider(model, cost_models),
                "x": float(x_mean),
                "y": float(y_mean),
                "error_x": float(x_err),
                "error_y": float(y_err),
            }
        )

    # Compute upper-frontier: scan models sorted ascending by cost, keep
    # strictly increasing coverage points.
    sorted_pts = sorted(points, key=lambda p: (p["x"], -p["y"]))
    frontier: List[Dict[str, Any]] = []
    best_y = -math.inf
    for p in sorted_pts:
        if p["y"] > best_y:
            frontier.append(
                {
                    "llm": p["llm"],
                    "display_name": p["display_name"],
                    "color": p["color"],
                    "x": p["x"],
                    "y": p["y"],
                }
            )
            best_y = p["y"]

    fig = go.Figure()
    for p in points:
        fig.add_trace(
            go.Scatter(
                x=[p["x"]],
                y=[p["y"]],
                mode="markers",
                error_x={"type": "data", "array": [p["error_x"]], "thickness": 1.5},
                error_y={"type": "data", "array": [p["error_y"]], "thickness": 1.5},
                marker={"size": 12, "color": p["color"]},
                name=p["display_name"],
                hovertemplate=(
                    f"{p['display_name']} ({p['provider']})<br>"
                    "cost=$%{x:.2f}±%{error_x.array[0]:.2f}<br>"
                    "cov=%{y:.3f}±%{error_y.array[0]:.3f}<extra></extra>"
                ),
            )
        )
    if frontier:
        fig.add_trace(
            go.Scatter(
                x=[p["x"] for p in frontier],
                y=[p["y"] for p in frontier],
                mode="lines",
                line={"color": "#777", "dash": "dash", "width": 1.5},
                name="pareto frontier",
                hoverinfo="skip",
            )
        )
    fig.update_layout(
        title="Cost vs coverage",
        xaxis_title="Mean Total Cost (USD)",
        yaxis_title="Mean Coverage Score (Per-Run Average)",
        yaxis_range=[0, 1.0],
        template="plotly_white",
        legend={"orientation": "v", "yanchor": "top", "y": 1.0, "xanchor": "left", "x": 1.02},
    )
    return {
        "title": None,
        "x_axis_label": "Mean Total Cost (USD)",
        "y_axis_label": "Mean Coverage Score (Per-Run Average)",
        "points": points,
        "pareto_frontier": frontier,
    }, fig


# --- Radar plot --------------------------------------------------------------


def build_radar(
    hunts: List[Dict[str, Any]],
    flags_doc: Dict[str, Any],
    tactics_map: Dict[str, str],
    cost_models: Dict[str, Any],
) -> Tuple[Dict[str, Any], go.Figure]:
    declared = list(flags_doc.get("tactic_ids", []))
    if not hunts or not declared:
        return {
            "title": None,
            "categories": declared,
            "categories_display": [tactics_map.get(t, t) for t in declared],
            "metric_labels": {"scores": "score", "overall": "overall"},
            "radars": [],
        }, go.Figure()

    by_model_tactic: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for h in hunts:
        result = h.get("result", h)
        model = h.get("model") or result.get("model") or "unknown"
        score = score_hunt(result, flags_doc)
        per_tac = score.get("coverage_score_per_tactic") or {}
        for tac, val in per_tac.items():
            if val is None or (isinstance(val, float) and math.isnan(val)):
                continue
            by_model_tactic[model][tac].append(float(val))

    model_to_idx: Dict[str, int] = {}
    radars: List[Dict[str, Any]] = []
    for model, tac_map in sorted(by_model_tactic.items()):
        scores = []
        for tac in declared:
            samples = tac_map.get(tac, [])
            scores.append(statistics.fmean(samples) if samples else 0.0)
        overall = (
            statistics.fmean([s for s in scores if s > 0]) if any(s > 0 for s in scores) else 0.0
        )
        radars.append(
            {
                "name": _model_display(model, cost_models),
                "llm": model,
                "color": _model_color(model_to_idx, model),
                "scores": [float(round(s, 4)) for s in scores],
                "overall": float(round(overall, 4)),
            }
        )

    fig = go.Figure()
    cats_display = [tactics_map.get(t, t) for t in declared]
    closed_cats = cats_display + (cats_display[:1] if cats_display else [])
    for r in radars:
        closed = list(r["scores"]) + (r["scores"][:1] if r["scores"] else [])
        fig.add_trace(
            go.Scatterpolar(
                r=closed,
                theta=closed_cats,
                fill="toself",
                name=r["name"],
                line={"color": r["color"]},
                opacity=0.5,
                hovertemplate="%{theta}: %{r:.3f}<extra>" + r["name"] + "</extra>",
            )
        )
    fig.update_layout(
        title="Per-tactic coverage",
        template="plotly_white",
        polar={"radialaxis": {"range": [0, 1.0], "tickfont": {"size": 10}}},
        legend={"orientation": "v", "yanchor": "top", "y": 1.0, "xanchor": "left", "x": 1.02},
    )
    return {
        "title": None,
        "categories": declared,
        "categories_display": cats_display,
        "metric_labels": {"scores": "score", "overall": "overall"},
        "radars": radars,
    }, fig


# --- Main --------------------------------------------------------------------


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render diff/pareto/radar plots from hunt JSONs.")
    p.add_argument("--hunts-dir", type=Path, default=DEFAULT_HUNTS_DIR)
    p.add_argument("--flags", type=Path, default=DEFAULT_FLAGS_PATH)
    p.add_argument("--tactics", type=Path, default=DEFAULT_TACTICS_PATH)
    p.add_argument("--cost-file", type=Path, default=DEFAULT_COST_PATH)
    p.add_argument("--outputs-dir", type=Path, default=DEFAULT_OUTPUTS_DIR)
    p.add_argument("--width", type=int, default=1200)
    p.add_argument("--height", type=int, default=700)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    ensure_unpacked(args.flags.parent)
    if not args.flags.exists():
        print(f"error: flags file not found: {args.flags}", file=sys.stderr)
        return 1
    flags_doc = _load_json(args.flags)
    tactics_map: Dict[str, str] = {}
    if args.tactics.exists():
        tactics_map = _load_json(args.tactics).get("tactics", {})
    cost_models: Dict[str, Any] = {}
    if args.cost_file.exists():
        cost_models = _load_json(args.cost_file).get("models", {})

    hunts = _load_hunts(args.hunts_dir)
    if not hunts:
        print(
            f"error: no hunt JSONs found under {args.hunts_dir}.\n"
            "       run `python -m benchmark.runner` to produce some, then re-run.",
            file=sys.stderr,
        )
        return 1
    print(f"loaded {len(hunts)} hunt(s)", file=sys.stderr)

    diff_doc, diff_fig = build_diff(hunts, flags_doc, cost_models)
    pareto_doc, pareto_fig = build_pareto(hunts, flags_doc, cost_models)
    radar_doc, radar_fig = build_radar(hunts, flags_doc, tactics_map, cost_models)

    args.outputs_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(args.outputs_dir / "diff.json", diff_doc)
    _atomic_write_json(args.outputs_dir / "pareto.json", pareto_doc)
    _atomic_write_json(args.outputs_dir / "radar.json", radar_doc)

    _atomic_write_image(diff_fig, args.outputs_dir / "diff.png", args.width, args.height)
    _atomic_write_image(pareto_fig, args.outputs_dir / "pareto.png", args.width, args.height)
    _atomic_write_image(radar_fig, args.outputs_dir / "radar.png", args.width, args.height)

    print(
        f"wrote {args.outputs_dir}/{{diff,pareto,radar}}.{{json,png}}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
