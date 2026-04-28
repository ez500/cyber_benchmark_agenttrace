"""
Provider-agnostic response normalization + cost pricing.

This module owns the "given a LiteLLM ``ChatCompletion``, what does it mean?"
logic so the agent (``UniversalHunter``) stays focused on the hunt loop
(observation → think → SQL / submit / give up).

Everything here is pure: no I/O, no mutation of global state. Pass a response
in, get a dict or tuple out. Tests probe this module directly without
spinning up an agent.

Public API:

- :data:`KNOWN_PROVIDERS` — set of LiteLLM provider prefixes we recognize.
- :func:`extract_json_serializable` — shallow-safe recursive coercion of
  arbitrary provider objects to JSON-friendly dicts/lists/primitives.
  Reused anywhere a trace needs to serialize provider-specific shapes.
- :func:`provider_from_model_name` — "anthropic/claude-opus-4-7" → "anthropic".
- :func:`capture_llm_response_metadata` — provider-agnostic diagnostic dict
  (finish_reason, raw stop_reason, reasoning content, thinking blocks, ...).
- :func:`empty_content_nudge` — given the metadata dict, return a short
  user-role nudge to break an empty-content retry cycle (or ``None`` when
  the empty response is a safety refusal and the caller should abandon).
- :func:`validation_error_nudge` — given a list of Pydantic validator
  messages, return a nudge that echoes the specific rejection reason and
  teaches the correct JSON shape for whichever ``tool`` the model named.
  Use on non-empty responses that parsed as JSON but failed the
  ``HunterAction`` ``model_validator`` rules.
- :func:`compute_fallback_cost` — price a single response from
  :data:`LLM_PRICING` honoring ``cached_input`` rates.
- :func:`price_response` — picker that returns ``(cost_usd, cost_source)``
  from either LiteLLM's own ``response_cost`` or our fallback formula.
- :func:`normalize_usage_snapshot` — build the ``agent.usage_normalized``
  dict written to every trace step and the run outputs.
- :func:`aggregate_cost_source` — reduce the set of per-call cost sources
  seen during a run to a single label ("litellm" / "fallback" / "mixed" /
  "none").
"""

import json
from pathlib import Path
from typing import Any, Optional

# Per-token pricing for providers that LiteLLM doesn't price natively
# (currently open-weight providers like Fireworks). Loaded from
# `benchmark/reference/llm_pricing.json`, which is the single source of truth — refresh it
# whenever a new model needs fallback pricing. Empty dict if the file
# isn't present, so the validator still runs on LiteLLM-only models.
_PRICING_PATH = Path(__file__).resolve().parent / "reference" / "llm_pricing.json"
LLM_PRICING: dict[str, dict[str, float]] = (
    {
        k: dict(v)
        for k, v in json.loads(_PRICING_PATH.read_text(encoding="utf-8"))["pricing"].items()
    }
    if _PRICING_PATH.exists()
    else {}
)


# Every LiteLLM model string we route through `completion()` has the shape
# "<provider>/<model>" except a handful of OpenAI entries that go through bare
# names. Keep this list in sync with the models we actually run so the
# `model_type` field in usage snapshots stays meaningful (and doesn't turn into
# "gpt-4o" when someone calls the bare name).
KNOWN_PROVIDERS: set[str] = {
    "anthropic",
    "openai",
    "vertex_ai",
    "gemini",
    "fireworks_ai",
}


def extract_json_serializable(obj, visited=None):
    """Recursively coerce an object into JSON-serializable primitives.

    Used on provider-specific response objects (Anthropic ``thinking_blocks``,
    OpenAI ``reasoning_items``, ``provider_specific_fields`` dicts) so they can
    be written straight into the trace JSON without the caller having to
    know which SDK types are Pydantic, which are ``__slots__``-only, and which
    are bare dicts.

    Handles circular references by tracking visited object ids and returning
    a ``"<circular reference>"`` sentinel instead of recursing. Falls back to
    ``str(obj)`` for types without ``__dict__`` and emits a descriptive
    ``"<non-serializable: ...>"`` string only if even ``str()`` raises.

    Non-string dict keys are silently dropped (JSON requires string keys);
    non-serializable list items are silently dropped from their parent list.
    """
    if visited is None:
        visited = set()

    obj_id = id(obj)
    if obj_id in visited:
        return "<circular reference>"

    if obj is None:
        return None
    elif isinstance(obj, (str, int, float, bool)):
        return obj
    elif isinstance(obj, dict):
        visited.add(obj_id)
        result = {}
        for key, value in obj.items():
            try:
                if isinstance(key, str):
                    result[key] = extract_json_serializable(value, visited)
            except (TypeError, ValueError, RecursionError):
                continue
        visited.discard(obj_id)
        return result
    elif isinstance(obj, (list, tuple)):
        visited.add(obj_id)
        result_list: list = []
        for item in obj:
            try:
                result_list.append(extract_json_serializable(item, visited))
            except (TypeError, ValueError, RecursionError):
                continue
        visited.discard(obj_id)
        return result_list
    elif hasattr(obj, "__dict__"):
        visited.add(obj_id)
        try:
            result = extract_json_serializable(vars(obj), visited)
        except (TypeError, ValueError, RecursionError):
            result = str(type(obj).__name__)
        visited.discard(obj_id)
        return result
    else:
        try:
            return str(obj)
        except Exception as e:
            return f"<non-serializable: {type(obj).__name__}: {e.__str__()}>"


def provider_from_model_name(model_name: str) -> str:
    """Extract the provider family prefix from a LiteLLM model string.

    Returns the prefix before the first ``/``. Falls back to ``"openai"`` for
    bare OpenAI model strings (``"gpt-4o"``, ``"o3-mini"``, ...) since LiteLLM
    defaults to the OpenAI route when no provider prefix is given. Returns
    ``"unknown"`` for anything else we don't recognize, so callers can surface
    it instead of silently bucketing into the wrong provider.
    """
    if "/" in model_name:
        prefix = model_name.split("/", 1)[0]
        if prefix in KNOWN_PROVIDERS:
            return prefix
        return "unknown"
    return "openai"


def capture_llm_response_metadata(response) -> dict:
    """Provider-agnostic metadata snapshot from a LiteLLM ChatCompletion.

    Captures the fields needed to reconstruct *why* a turn succeeded, failed,
    or returned empty content, across all providers we route through LiteLLM:

    - ``finish_reason``: OpenAI-normalized enum
      (``stop`` / ``length`` / ``content_filter`` / ``tool_calls`` /
      ``guardrail_intervened`` / ...). Always populated by LiteLLM.
    - ``raw_stop_reason``: provider-native stop reason if LiteLLM surfaced it
      via ``provider_specific_fields``. Examples: Anthropic's ``end_turn`` /
      ``refusal`` / ``pause_turn`` / ``max_tokens`` / ``tool_use``, Gemini's
      ``SAFETY`` / ``RECITATION``. This is the only way to tell a Claude
      empty-``end_turn`` apart from a ``refusal`` (both map to different
      OpenAI ``finish_reason`` values but the fine-grained distinction lives
      here). Missing on providers that don't bubble it up.
    - ``content_length`` / ``has_empty_content``: so downstream analysis can
      spot content=None or content="" without string-loading the whole trace.
    - ``reasoning_content``: LiteLLM-normalized thinking/reasoning **text**.
      Populated on Anthropic Claude (adaptive thinking with
      ``display=summarized``), OpenAI o-series / gpt-5, Gemini with
      ``thinking_config``, and Fireworks variants that emit a separate
      reasoning channel. ``None`` when the provider either doesn't expose
      reasoning text or when it's inlined into ``content`` (DeepSeek-R1
      ``<think>...</think>`` tags — already covered by the ``content`` we
      store in ``history``).
    - ``thinking_blocks``: Anthropic-native structured thinking, a list of
      ``{"type": "thinking", "thinking": "...", "signature": "..."}`` dicts
      (or the encrypted ``redacted_thinking`` variant). Preserved as a list
      of plain dicts so the trace stays JSON-serializable.
    - ``reasoning_items``: OpenAI Responses-API reasoning item shape (newer
      than ``reasoning_content``; some gpt-5 configs ship both). Preserved
      raw for auditing.
    - ``provider_specific``: whatever else LiteLLM stashed in
      ``message.provider_specific_fields`` / ``choice.provider_specific_fields``
      (Anthropic ``stop_reason``, Gemini ``safety_ratings``, OpenAI
      ``refusal`` string on refusals, ...). Catch-all bucket so new providers
      don't silently drop diagnostics on the floor.
    - ``response_id`` / ``model``: LiteLLM response id and the model string
      the provider actually billed (may differ from what we asked for, e.g.
      Anthropic version aliases).

    All fields default to ``None`` / ``0`` on absence. Every value passes
    through :func:`extract_json_serializable` so the returned dict can be
    written straight into the trace JSON without ``TypeError``.
    """
    meta: dict = {
        "response_id": None,
        "model": None,
        "finish_reason": None,
        "raw_stop_reason": None,
        "content_length": 0,
        "has_empty_content": True,
        "reasoning_content": None,
        "thinking_blocks": None,
        "reasoning_items": None,
        "provider_specific": None,
    }
    if response is None:
        return meta

    meta["response_id"] = getattr(response, "id", None)
    meta["model"] = getattr(response, "model", None)

    choices = getattr(response, "choices", None) or []
    if not choices:
        return meta
    choice = choices[0]

    meta["finish_reason"] = getattr(choice, "finish_reason", None)
    message = getattr(choice, "message", None)
    if message is None:
        return meta

    content = getattr(message, "content", None)
    if isinstance(content, str):
        meta["content_length"] = len(content)
        meta["has_empty_content"] = len(content) == 0
    elif content is None:
        meta["content_length"] = 0
        meta["has_empty_content"] = True
    else:
        # Some providers (rare) return a list of content blocks. Fall back to
        # the repr-length so we at least flag "non-empty but not a string".
        meta["content_length"] = len(repr(content))
        meta["has_empty_content"] = False

    meta["reasoning_content"] = getattr(message, "reasoning_content", None)

    thinking_blocks = getattr(message, "thinking_blocks", None)
    if thinking_blocks:
        meta["thinking_blocks"] = extract_json_serializable(thinking_blocks)

    reasoning_items = getattr(message, "reasoning_items", None)
    if reasoning_items:
        meta["reasoning_items"] = extract_json_serializable(reasoning_items)

    msg_psf = getattr(message, "provider_specific_fields", None) or {}
    choice_psf = getattr(choice, "provider_specific_fields", None) or {}

    # Anthropic bubbles up the native `stop_reason` on either of these (LiteLLM
    # version-dependent); checking both keeps us robust across upgrades.
    for source in (msg_psf, choice_psf):
        if isinstance(source, dict) and source.get("stop_reason") is not None:
            meta["raw_stop_reason"] = source["stop_reason"]
            break

    merged_psf: dict = {}
    if isinstance(msg_psf, dict):
        merged_psf.update(msg_psf)
    if isinstance(choice_psf, dict):
        for k, v in choice_psf.items():
            merged_psf.setdefault(k, v)
    if merged_psf:
        meta["provider_specific"] = extract_json_serializable(merged_psf)

    return meta


def empty_content_nudge(response_meta: dict) -> Optional[str]:
    """Return a short user-role nudge to append before retrying an
    empty-content response, or ``None`` when the empty response is
    *unrecoverable* (safety refusal) and the caller should abandon the
    retry loop entirely.

    Context: Anthropic's handling-stop-reasons doc explicitly warns that
    "retrying empty responses without modification" is the wrong thing to
    do — the model stopped because it thought the turn was complete (or
    because safety tripped), and re-sending identical conversation just
    re-hits the same stop. The fix is to "break the cycle with new
    context", i.e. inject a new user message that nudges the model toward
    the schema the caller expects.

    Policy, by signal, in priority order:

    - ``finish_reason == "content_filter"`` **or** ``raw_stop_reason ==
      "refusal"`` → returns ``None``. LiteLLM uses OpenAI's
      ``content_filter`` enum for provider-side safety interventions
      (Anthropic's native ``refusal`` maps to it). Retrying with a JSON
      nudge won't help — the exact same prompt will re-trigger the filter
      and burn the retry budget. The caller should record the refusal in
      the trace and break out of the loop.
    - ``finish_reason == "length"`` → truncation. The model was actively
      producing content but hit ``max_tokens``. Nudge asks for a concise
      JSON-only response (no long reasoning) since the schema field
      ``reasoning`` is a short summary, not a chain-of-thought.
    - Otherwise (Anthropic empty-``end_turn``, generic empty, providers
      that don't bubble up ``raw_stop_reason``) → the Anthropic-docs
      default: "your previous response was empty, please respond with the
      required JSON". Mentions the schema keys so the model doesn't have
      to re-derive them from context.

    Only call this when ``response_meta.get("has_empty_content")`` is
    ``True``; returning a nudge for non-empty failures (e.g. JSON that
    parses but fails Pydantic validation) is out of scope here — that
    retry path already has the failed content itself to learn from.
    """
    finish_reason = response_meta.get("finish_reason")
    raw_stop_reason = response_meta.get("raw_stop_reason")

    if finish_reason == "content_filter" or raw_stop_reason == "refusal":
        return None

    if finish_reason == "length":
        return (
            "Your previous response was cut off by the max_tokens limit. "
            "Respond now with the required JSON only — keep `reasoning` "
            "to 1-2 short sentences and keep `sql_query` concise. Do not "
            "include any text outside the JSON object."
        )

    return (
        "Your previous response was empty. Respond now with the required "
        "JSON matching the HunterAction schema: "
        '{"reasoning": "<1-2 sentences>", '
        '"tool": "run_sql" | "submit_flags" | "give_up", '
        '"sql_query": "<SQL>" (only when tool=run_sql), '
        '"submitted_timestamps": ["<ISO ts>", ...] '
        "(only when tool=submit_flags)}. "
        "Do not include any text outside the JSON object."
    )


# Per-tool schema reminders used by `validation_error_nudge`. Kept as a module
# constant (not inline string concat) so the shapes are grep-able and any
# future tool addition is a single-point edit. Order matches
# `HunterAction.tool` enum in threat_hunt_agent.py.
_HUNTER_ACTION_TOOL_SHAPES: dict[str, str] = {
    "run_sql": (
        "For tool='run_sql' the JSON must be EXACTLY:\n"
        '  {"reasoning": "<1-2 sentences>", '
        '"tool": "run_sql", '
        '"sql_query": "<SQL query>"}\n'
        "Do NOT include `submitted_timestamps`."
    ),
    "submit_flags": (
        "For tool='submit_flags' the JSON must be EXACTLY:\n"
        '  {"reasoning": "<1-2 sentences>", '
        '"tool": "submit_flags", '
        '"submitted_timestamps": ["<ISO timestamp>", ...]}\n'
        "Do NOT include `sql_query` (not even as an empty string)."
    ),
    "give_up": (
        "For tool='give_up' the JSON must be EXACTLY:\n"
        '  {"reasoning": "<1-2 sentences>", "tool": "give_up"}\n'
        "Do NOT include `sql_query` or `submitted_timestamps`."
    ),
}

_HUNTER_ACTION_GENERIC_SHAPE: str = (
    "Respond with the required JSON matching the HunterAction schema: "
    '{"reasoning": "<1-2 sentences>", '
    '"tool": "run_sql" | "submit_flags" | "give_up", '
    '"sql_query": "<SQL>" (only when tool=run_sql), '
    '"submitted_timestamps": ["<ISO ts>", ...] '
    "(only when tool=submit_flags)}."
)


def validation_error_nudge(error_messages: list[str]) -> str:
    """Return a user-role nudge for a Pydantic *semantic* validation
    failure — the response parsed as JSON but was rejected by the
    ``HunterAction`` ``model_validator`` rules (see
    ``threat_hunt_agent.HunterAction``: e.g. ``sql_query must be empty
    when tool is 'submit_flags'``).

    Motivation: this is the same identical-retry anti-pattern
    :func:`empty_content_nudge` addresses, just one validation layer
    down. The model produced *something* but picked the wrong field
    combination for the chosen tool. Re-sending unchanged conversation
    won't help — the model needs to see *what* was wrong and what the
    correct shape looks like, in one place, without us having to design
    a teaching loop per-provider.

    Always returns a non-empty string (unlike
    :func:`empty_content_nudge`, which can return ``None`` on safety
    refusals). By the time this helper is called the model has already
    produced parseable JSON, which means it *can* produce it again if
    told what to correct — there's no "abandon retries" case at this
    layer.

    Structure of the returned nudge:

    1. **Echo the rejection reason.** The Pydantic error messages are
       surprisingly specific ("sql_query must be empty when tool is
       'submit_flags'"); they already name the offending field and
       tool. Copying them verbatim gives the model the exact signal the
       validator used without paraphrase drift.
    2. **Teach the correct shape for the named tool.** All six
       ``HunterAction`` validator rules mention one of ``run_sql`` /
       ``submit_flags`` / ``give_up`` in their error text, so matching
       on the tool substring in the joined error string reliably routes
       to the right schema block. If no tool is named (defensive — the
       current validator always names one), fall back to the generic
       schema reminder used by the empty-content default branch.
    3. **Reinforce "no text outside JSON".** Same instruction as the
       empty-content nudges; the stacking is deliberate.
    """
    joined = "; ".join(m for m in (error_messages or []) if m)
    header = (
        "Your previous response was rejected by validation: "
        + (joined if joined else "unknown error")
        + "."
    )

    # Routing priority: match the quoted tool name first ("when tool is
    # 'run_sql'") because every HunterAction validator rule names the
    # chosen tool verbatim, and it's unambiguously the tool the model
    # picked. Field-name matching (sql_query / submitted_timestamps) is
    # only a fallback for errors that somehow don't mention a tool — it's
    # lossy because half the field-name mentions describe the *missing*
    # field, not the chosen tool (e.g. "submitted_timestamps must be
    # empty when tool is 'run_sql'" is a run_sql error that mentions
    # submitted_timestamps).
    joined_lower = joined.lower()
    if "'run_sql'" in joined_lower:
        shape = _HUNTER_ACTION_TOOL_SHAPES["run_sql"]
    elif "'submit_flags'" in joined_lower:
        shape = _HUNTER_ACTION_TOOL_SHAPES["submit_flags"]
    elif "'give_up'" in joined_lower:
        shape = _HUNTER_ACTION_TOOL_SHAPES["give_up"]
    elif "submitted_timestamps" in joined_lower:
        shape = _HUNTER_ACTION_TOOL_SHAPES["submit_flags"]
    elif "sql_query" in joined_lower:
        shape = _HUNTER_ACTION_TOOL_SHAPES["run_sql"]
    else:
        shape = _HUNTER_ACTION_GENERIC_SHAPE

    return f"{header}\n\n{shape}\n\nDo not include any text outside the JSON object."


def compute_fallback_cost(
    model_name: str,
    prompt_tokens: int,
    completion_tokens: int,
    cached_prompt_tokens: int,
) -> Optional[float]:
    """Price a single LiteLLM response from ``LLM_PRICING`` when LiteLLM's own
    ``response_cost`` is unavailable (used for providers LiteLLM doesn't price
    natively — currently open-weight providers like Fireworks).

    Keeps the same cache-aware formula as
    :func:`research.analysis.utils._price_from_tokens` (uncached prompt *
    input_rate + cached prompt * cached_input_rate + completion * output_rate,
    per 1M tokens). Returns ``None`` when the model isn't in ``LLM_PRICING``
    so the caller can flag ``cost_source="none"`` in the trace and analysis
    can tell "priced by fallback" apart from "couldn't price at all".
    """
    price = LLM_PRICING.get(model_name)
    if price is None:
        return None
    cached = max(cached_prompt_tokens or 0, 0)
    uncached = max((prompt_tokens or 0) - cached, 0)
    cached_rate = price.get("cached_input", price["input"])
    return (
        uncached * price["input"]
        + cached * cached_rate
        + (completion_tokens or 0) * price["output"]
    ) / 1e6


def price_response(
    response,
    model_name: str,
    prompt_tokens: int,
    completion_tokens: int,
    cached_prompt_tokens: int,
) -> tuple[float, str]:
    """Return ``(cost_usd, cost_source)`` for one LiteLLM response.

    Picker order, applied live at call time so mid-run stdout shows real USD
    regardless of provider:

    1. LiteLLM's ``response._hidden_params["response_cost"]`` when > 0
       (Anthropic / OpenAI / Vertex — LiteLLM handles tiered pricing and
       cache discount internally). ``cost_source = "litellm"``.
    2. Our :func:`compute_fallback_cost` formula when ``model_name`` is in
       :data:`LLM_PRICING` (open-weight providers with a price sheet, e.g.
       Fireworks). ``cost_source = "fallback"``.
    3. Neither → ``(0.0, "none")``. Analysis code should filter "none" runs
       instead of treating them as genuinely zero-cost.
    """
    litellm_cost = 0.0
    hidden = getattr(response, "_hidden_params", None) or {}
    if isinstance(hidden, dict):
        litellm_cost = hidden.get("response_cost") or 0.0
    if litellm_cost > 0:
        return float(litellm_cost), "litellm"

    fallback = compute_fallback_cost(
        model_name=model_name,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_prompt_tokens=cached_prompt_tokens,
    )
    if fallback is None:
        return 0.0, "none"
    return float(fallback), "fallback"


def normalize_usage_snapshot(
    model_name: str,
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int,
    cached_prompt_tokens: int,
    reasoning_tokens: int,
    cost_usd: float,
    cost_source: str,
) -> dict[str, Any]:
    """Build the provider-uniform usage dict written to each step + the run
    outputs.

    The normalized schema is:

    - ``model_type``: provider family ("anthropic", "openai", "vertex_ai",
      "fireworks_ai", ...); derived from the LiteLLM model string so reports
      can group without re-parsing the name.
    - ``model_name``: full LiteLLM string (kept alongside ``model_type`` for
      trace self-description).
    - ``input_tokens`` / ``output_tokens``: provider-reported prompt /
      completion totals. **Cached and thinking are subsets**, not additive
      buckets — matches how providers bill (e.g. Anthropic charges for the
      full prompt, just at a reduced rate for the cached slice). Downstream
      consumers wanting a non-overlapping split do
      ``input - cached`` / ``output - thinking``.
    - ``cached_tokens``: prompt tokens served from cache (0 when provider
      doesn't report or cache isn't active).
    - ``thinking_tokens``: reasoning/thinking sub-total inside
      ``output_tokens`` (0 for non-reasoning models, or when
      ``display="omitted"`` hides the count).
    - ``total_tokens``: provider-reported total. Usually equals
      ``input_tokens + output_tokens`` but some providers (Anthropic) count
      thinking separately from completion, so we keep the raw value.
    - ``cost_usd``: normalized cost, computed via whichever path was
      available — see ``cost_source``.
    - ``cost_source``: audit trail for the cost number.

      * ``"litellm"`` — LiteLLM's ``response_cost`` (Anthropic/OpenAI/Vertex
        route; LiteLLM handles tiered pricing and cache discount internally).
      * ``"fallback"`` — our ``LLM_PRICING``-based formula (open-weight
        providers with a price sheet, e.g. Fireworks).
      * ``"none"`` — no pricing source available; ``cost_usd=0`` and the
        caller should treat this as missing-data, not free.
    """
    return {
        "model_type": provider_from_model_name(model_name),
        "model_name": model_name,
        "input_tokens": int(prompt_tokens or 0),
        "cached_tokens": int(cached_prompt_tokens or 0),
        "output_tokens": int(completion_tokens or 0),
        "thinking_tokens": int(reasoning_tokens or 0),
        "total_tokens": int(total_tokens or 0),
        "cost_usd": float(cost_usd or 0.0),
        "cost_source": cost_source,
    }


def aggregate_cost_source(sources: set) -> str:
    """Reduce the per-call cost sources seen during a run to a single label.

    ``"litellm"`` if every priced call came from LiteLLM's response_cost,
    ``"fallback"`` if every priced call came from our LLM_PRICING formula,
    ``"mixed"`` when both were observed (rare: can happen if a model is
    partially priced by LiteLLM for some responses but not others, e.g. an
    Anthropic alias LiteLLM doesn't know about yet mixed with ones it does).
    ``"none"`` when no call was priced at all.

    The "none" entries don't poison "litellm"/"fallback" — they just mean
    *that* call wasn't priced. The overall run is still "litellm" if every
    *priced* call came from LiteLLM.
    """
    priced = sources - {"none"}
    if not priced:
        return "none"
    if len(priced) == 1:
        return next(iter(priced))
    return "mixed"
