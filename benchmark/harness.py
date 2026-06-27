"""Model-agnostic threat-hunter agent using LiteLLM.

The agent issues SQL queries against the gym's in-memory log database,
submits candidate timestamps when it has evidence, and gives up when it
runs out of leads. Multi-model orchestration, atomic per-rollout JSON
output, and config loading all live in `benchmark.runner`; this module
just runs one episode.

Behavior contract:
  * Pydantic-structured outputs via `HunterAction` (no LiteLLM tool-calling).
  * Per-turn nudge / retry logic for empty completions, validation errors,
    and connectivity errors (separately budgeted).
  * `set_get_flags_in_submitted` is a no-op stub on the public env (no
    flag ground truth); submitted timestamps are buffered locally and
    scored post-hoc by `benchmark.scorer`.
  * The `qwen*` provider gets an extra system-prompt block pinning the
    JSON output shape because its SFT dialect ignores `response_format`.

Environment variables:
    OPENAI_API_KEY      - For OpenAI models
    ANTHROPIC_API_KEY   - For Claude models
    GEMINI_API_KEY      - For Google models
    LITELLM_MAX_BUDGET  - Max spend per session (USD)
    LITELLM_MAX_TOKENS  - Max tokens per request (default: 4096)
    LITELLM_DEBUG       - "1" -> INFO logs, "2" -> full DEBUG stream
                          (raw request/response + retry reasons).
"""

import os

# LITELLM_DEBUG must be mapped to LITELLM_LOG *before* `import litellm`, because
# LiteLLM reads the env var during module initialization to configure its
# "LiteLLM" logger. Setting the env var after import (or using the now-
# deprecated `litellm.set_verbose = True`) triggers a warning on every call and
# doesn't reliably take effect.
_LITELLM_DEBUG = os.getenv("LITELLM_DEBUG", "")
if _LITELLM_DEBUG == "2":
    # Full DEBUG stream: raw request/response payloads, retries, etc.
    os.environ.setdefault("LITELLM_LOG", "DEBUG")
elif _LITELLM_DEBUG == "1":
    # One-line INFO log per call; enough to see which provider returned a
    # RateLimitError / 5xx behind a cryptic red warning.
    os.environ.setdefault("LITELLM_LOG", "INFO")

import time  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import traceback  # noqa: E402
from enum import StrEnum  # noqa: E402
from typing import Any, Dict, List, Optional, Tuple  # noqa: E402, F401
from pydantic import (  # noqa: E402
    BaseModel,
    Field,
    ValidationError,
    model_validator,
)
from litellm import completion  # noqa: E402
import litellm  # noqa: E402

from benchmark.gym import ThreatHuntEnv  # noqa: E402
from benchmark.llm_router import (  # noqa: E402
    aggregate_cost_source,
    capture_llm_response_metadata,
    empty_content_nudge,
    price_response,
    validation_error_nudge,
)

# Per-run / per-turn budgets and provider-specific completion kwargs.
# Refresh whenever a new model needs an override; `LLM_REQUEST_TIMEOUT`
# is the per-call timeout the runner forwards to `litellm.request_timeout`.
EMIT_LEGACY_USAGE_FIELDS: bool = False
LITELLM_INTERNAL_RETRIES: int = 3
LLM_REQUEST_TIMEOUT: int = 60
MAX_AGENT_ERRORS_PER_TURN: int = 5
MAX_CONNECTIVITY_ERRORS_PER_TURN: int = 5
VERTEX_KWARGS: dict = {
    "extra_headers": {"X-Vertex-AI-LLM-Shared-Request-Type": "priority"},
    "vertex_ai_config": {"thinking_config": {"thinking_level": "HIGH"}},
}
MODEL_COMPLETION_OVERRIDES: dict[str, dict] = {
    "anthropic/claude-opus-4-7": {
        "reasoning_effort": "high",
        "thinking": {"type": "adaptive", "display": "summarized"},
        "max_tokens": 32000,
        "timeout": 600,
    },
}

# For "2" also flip the in-process flag so legacy code paths still using
# `litellm.debug_mode` emit their stdout dump. `set_verbose` path is gone --
# LITELLM_LOG=INFO already covers it without the deprecation warning.
if _LITELLM_DEBUG == "2":
    litellm._turn_on_debug()

# Per-turn progress and retry warnings route through the standard logging
# library so they:
#   1. Stream live when the runner is attached to a pipe or file (Python
#      buffers `stdout` block-wise for non-TTY but logging goes via
#      line-buffered stderr — prints to stdout would appear only after the
#      whole run finishes in a `python ... | tee` setup).
#   2. Land in any log file the caller has configured next to the runner's
#      INFO-level events, so diagnosing a failed run later means reading
#      one file, not correlating stdout + log.
logger = logging.getLogger("benchmark.harness")


class AgentTool(StrEnum):
    RUN_SQL = "run_sql"
    SUBMIT_FLAGS = "submit_flags"
    GIVE_UP = "give_up"


class TurnOutcome(StrEnum):
    SUCCESS = "success"
    ERROR = "error"


class RunOutcome(StrEnum):
    IN_PROGRESS = "in_progress"
    TERMINATED = "terminated"
    GAVE_UP = "gave_up"
    TRUNCATED = "truncated"
    TURN_LIMIT = "turn_limit"
    ERROR = "error"


class DuringTurnError(StrEnum):
    AGENT_ERROR = "agent_error"
    CONNECTIVITY_ERROR = "connectivity_error"


litellm.num_retries = LITELLM_INTERNAL_RETRIES
litellm.request_timeout = LLM_REQUEST_TIMEOUT


def _error_messages(e: Exception) -> list[str]:
    if hasattr(e, "errors"):  # Pydantic validation errors
        return [err["msg"] for err in e.errors()]
    return [str(e)]  # Other exception types


class ToolCallStatus(BaseModel):
    """Tracks the outcome of an LLM call attempt (retries, errors)."""

    success: bool
    n_agent_retries: int = 0
    errors: list[dict] = []


class HunterAction(BaseModel):
    """The agent's decision structure (forced structured output)."""

    reasoning: str = Field(
        ...,
        description="Your internal monologue. You MUST always write your full step-by-step reasoning here: what you found, what it means, what you should do next. Do NOT leave this field empty.",
    )
    tool: AgentTool = Field(
        ..., description="The action to take: 'run_sql', 'submit_flags', or 'give_up'"
    )
    sql_query: Optional[str] = Field(
        None, description="Valid SQL query. Required if tool is 'run_sql'."
    )
    submitted_timestamps: Optional[List[str]] = Field(
        None,
        description="List of ISO timestamp strings of events that appear malicious. Required if tool is 'submit_flags'.",
    )

    @model_validator(mode="after")
    def validate_tool_fields(self) -> "HunterAction":
        if self.tool == AgentTool.RUN_SQL:
            if not self.sql_query or not self.sql_query.strip():
                raise ValueError("sql_query is required when tool is 'run_sql'")
            if self.submitted_timestamps:
                raise ValueError("submitted_timestamps must be empty when tool is 'run_sql'")
        elif self.tool == AgentTool.SUBMIT_FLAGS:
            if not self.submitted_timestamps:
                raise ValueError("submitted_timestamps is required when tool is 'submit_flags'")
            if self.sql_query:
                raise ValueError("sql_query must be empty when tool is 'submit_flags'")
        elif self.tool == AgentTool.GIVE_UP:
            if self.sql_query:
                raise ValueError("sql_query must be empty when tool is 'give_up'")
            if self.submitted_timestamps:
                raise ValueError("submitted_timestamps must be empty when tool is 'give_up'")
        return self


class UniversalHunter:
    """
    Model-agnostic threat hunter agent.

    Uses LiteLLM to provide a unified interface across different LLM providers
    (OpenAI, Anthropic, Google) with automatic structured output translation.
    """

    def __init__(
        self,
        model_name: str = "gpt-4o",
        max_tokens: Optional[int] = None,
        max_budget: Optional[float] = None,
        max_agent_errors_per_turn: int = MAX_AGENT_ERRORS_PER_TURN,
        max_connectivity_errors_per_turn: int = MAX_CONNECTIVITY_ERRORS_PER_TURN,
    ):
        """
        Initialize the hunter agent.

        Args:
            model_name: Model identifier (e.g., "claude-opus-4-7")
            max_tokens: Maximum tokens per request (default: 4096)
            max_budget: Maximum budget in USD
            max_agent_errors_per_turn: Max validation/execution errors before giving up on a turn
            max_connectivity_errors_per_turn: Max connectivity errors before giving up on a turn
        """
        self.model_name = model_name
        self.max_agent_errors_per_turn = max_agent_errors_per_turn
        self.max_connectivity_errors_per_turn = max_connectivity_errors_per_turn
        self.history = []
        self.total_cost = 0.0
        self.total_tokens = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        # Reasoning tokens are a sub-slice of completion_tokens reported by
        # thinking-capable providers (OpenAI "o"/gpt-5, Claude adaptive
        # thinking, Gemini). Cached prompt tokens are a sub-slice of
        # prompt_tokens charged at a reduced rate. Both are None on providers
        # that don't report them, but we accumulate 0 so the JSON trace always
        # has a numeric value.
        self.total_reasoning_tokens = 0
        self.total_cached_prompt_tokens = 0

        # Source of the most-recent cost increment: "litellm" when LiteLLM's
        # response_cost fired (Anthropic / OpenAI / Vertex), "fallback" when
        # we priced from LLM_PRICING locally (open-weight providers with a
        # price sheet, e.g. Fireworks), "none" when neither worked
        # (unknown model → cost=0, flagged so analysis can distinguish
        # "truly free" from "missing price data"). Aggregated across a
        # run in `cost_source` of the normalized usage dict via
        # `llm_router.aggregate_cost_source`.
        self._last_cost_source: str = "none"
        self._cost_sources_seen: set[str] = set()

        # Populated by `think()` on every LiteLLM response (success or
        # validation-retry). `last_response_metadata` holds the metadata of
        # the accepted turn (None if the turn failed out). See
        # `benchmark.llm_router.capture_llm_response_metadata` for the
        # exact schema — includes finish_reason, provider-native
        # stop_reason, reasoning/thinking text+blocks, and a
        # provider-specific catch-all. Used by per-turn diagnostics in
        # the trace.
        self.last_response_metadata: Optional[dict] = None

        # Configure LiteLLM limits
        if max_budget is not None:
            litellm.max_budget = max_budget
        elif os.getenv("LITELLM_MAX_BUDGET"):
            litellm.max_budget = float(os.getenv("LITELLM_MAX_BUDGET"))

        self.max_tokens = max_tokens or int(os.getenv("LITELLM_MAX_TOKENS", "4096"))

    def think(self, observation: str) -> tuple[Optional[HunterAction], ToolCallStatus]:
        """
        Process an observation and return an action.

        Args:
            observation: The current state/observation from the environment

        Returns:
            Tuple of (HunterAction or None on total failure, ToolCallStatus).
        """
        self.history.append({"role": "user", "content": observation})

        base_delay = 2.0
        errors = []

        # Reset per-turn capture. `last_response_metadata` is set to the
        # accepted response's metadata on success, or left at None if every
        # retry fails (in which case the per-retry metadata is preserved
        # inside `errors[i].response_metadata` for post-mortem analysis).
        self.last_response_metadata = None

        # Accumulated user-role nudges for this turn's retries. Appended to
        # (not mutating) `self.history` when the previous call returned
        # empty content, per Anthropic's handling-stop-reasons guidance
        # ("break the cycle with new context" instead of re-sending an
        # identical conversation). Nudges are discarded on a successful
        # parse — only the original user observation and the accepted
        # assistant response are persisted to `self.history`, so next
        # turn's prompt doesn't carry per-retry scaffolding.
        pending_nudges: list[dict] = []

        # Marks the turn as short-circuited by a provider-side safety
        # refusal (finish_reason=content_filter / stop_reason=refusal).
        # Retrying identical prompt content re-hits the filter, so the
        # loop exits immediately and the turn is returned as a failure
        # with the refusal recorded in `errors[-1].response_metadata`.
        refusal_detected = False

        agent_retries = 0
        connectivity_retries = 0
        while (
            not refusal_detected
            and agent_retries < self.max_agent_errors_per_turn
            and connectivity_retries < self.max_connectivity_errors_per_turn
        ):
            try:
                # Prepare completion kwargs. Nudges (if any) are appended
                # *outside* of `self.history` so they only apply to the
                # current call: a successful parse commits just the
                # original observation + accepted assistant response to
                # history. The nudge list is ordered oldest-first so the
                # model sees the progression of hints across retries.
                completion_kwargs = {
                    "model": self.model_name,
                    "messages": self.history + pending_nudges,
                    "response_format": HunterAction,
                    "max_tokens": self.max_tokens,
                }

                if self.model_name.startswith("vertex_ai/"):
                    completion_kwargs.update(VERTEX_KWARGS)

                # Applied last so per-model tweaks (e.g. claude-opus-4-7's
                # reasoning_effort="max" + longer timeout) override the
                # generic defaults without touching the other branches.
                overrides = MODEL_COMPLETION_OVERRIDES.get(self.model_name)
                if overrides:
                    completion_kwargs.update(overrides)

                response = completion(**completion_kwargs)

                # Capture provider-agnostic response metadata once, here, so
                # every downstream branch (success, validation-retry, final
                # trace emission) sees the same dict. Cheap: just field
                # reads off the LiteLLM Message object. See
                # `benchmark.llm_router.capture_llm_response_metadata`.
                response_meta = capture_llm_response_metadata(response)

                # Tokens first — we need them to price this response when
                # LiteLLM didn't (open-weight providers / anything not in
                # LiteLLM's model_prices_and_context_window.json).
                prompt_this_call = 0
                completion_this_call = 0
                cached_this_call = 0
                if hasattr(response, "usage") and response.usage:
                    usage = response.usage
                    self.total_tokens += usage.total_tokens or 0
                    prompt_this_call = usage.prompt_tokens or 0
                    completion_this_call = usage.completion_tokens or 0
                    self.total_prompt_tokens += prompt_this_call
                    self.total_completion_tokens += completion_this_call

                    # Reasoning/cached sub-totals are additive (already
                    # counted inside prompt_tokens / completion_tokens by the
                    # provider) but exposing them separately is what makes
                    # thinking and cache discount visible downstream.
                    comp_details = getattr(usage, "completion_tokens_details", None)
                    if comp_details is not None:
                        rt = getattr(comp_details, "reasoning_tokens", None)
                        if rt:
                            self.total_reasoning_tokens += rt
                    prompt_details = getattr(usage, "prompt_tokens_details", None)
                    if prompt_details is not None:
                        ct = getattr(prompt_details, "cached_tokens", None)
                        if ct:
                            cached_this_call = ct
                            self.total_cached_prompt_tokens += ct

                # Cost: delegate the litellm → fallback → none picker to the
                # router so this branch stays about bookkeeping. `cost_source`
                # is what ends up in `agent.usage_normalized["cost_source"]`.
                cost, cost_source = price_response(
                    response=response,
                    model_name=self.model_name,
                    prompt_tokens=prompt_this_call,
                    completion_tokens=completion_this_call,
                    cached_prompt_tokens=cached_this_call,
                )
                self._last_cost_source = cost_source
                self._cost_sources_seen.add(cost_source)
                self.total_cost += cost

                # Parse output
                content_str = response.choices[0].message.content

                # Emit a cognitive trace event for this LLM call. The
                # auto-extractor in agenttrace only fires on string returns
                # of instrumented functions; UniversalHunter.think returns
                # a (HunterAction, ToolCallStatus) tuple, which the extractor
                # ignores. Recording it directly here is the highest-signal
                # event for an LLM benchmark (per-turn model/tokens/cost +
                # reasoning text), so do it explicitly rather than relying on
                # tag-based heuristics.
                try:  # noqa: SIM105 — tracing must never crash the harness
                    import agenttrace as _tracer  # local import, optional dep
                    _alog = _tracer.get_logger()
                    if _alog is not None:
                        try:
                            parsed_reasoning = json.loads(content_str).get("reasoning")
                        except Exception:
                            parsed_reasoning = None
                        _alog.record_cognitive(
                            thought=parsed_reasoning,
                            model=self.model_name,
                            prompt_tokens=prompt_this_call or None,
                            completion_tokens=completion_this_call or None,
                            total_tokens=(prompt_this_call + completion_this_call) or None,
                            completion_summary=content_str[:500] if content_str else None,
                            finish_reason=response_meta.get("finish_reason"),
                            raw_stop_reason=response_meta.get("raw_stop_reason"),
                            cost_usd=cost,
                            cost_source=cost_source,
                        )
                except Exception:
                    pass

                action = HunterAction.model_validate_json(content_str)

                # Anthropic extended-thinking multi-turn continuity: per
                # docs.anthropic.com/.../extended-thinking, when you send
                # the next user turn back, the previous assistant's
                # thinking blocks must be preserved in the content array
                # (along with the text) or Anthropic rejects the
                # signature verification. LiteLLM passes list-content
                # through to the Anthropic adapter natively, so all we
                # do is reshape our own history entry. For all other
                # providers (OpenAI, Fireworks, ...), plain string
                # content is the correct shape and `thinking_blocks`
                # would just be ignored or re-serialized incorrectly.
                thinking_blocks = response_meta.get("thinking_blocks")
                if thinking_blocks and self.model_name.startswith("anthropic/"):
                    self.history.append(
                        {
                            "role": "assistant",
                            "content": [
                                *thinking_blocks,
                                {"type": "text", "text": content_str},
                            ],
                        }
                    )
                else:
                    self.history.append({"role": "assistant", "content": content_str})

                # Accepted response — this metadata is what lands on the turn
                # step in the trace. Retry-level metadata (if any) already
                # lives on `errors[].response_metadata`.
                self.last_response_metadata = response_meta

                status = ToolCallStatus(success=True, n_agent_retries=agent_retries, errors=errors)
                return action, status

            except ValidationError as e:
                try:
                    reasoning = json.loads(content_str)["reasoning"]
                except Exception:
                    reasoning = content_str
                err = {
                    "turn_error": DuringTurnError.AGENT_ERROR,
                    "type": type(e).__name__,
                    "messages": _error_messages(e),
                    "reasoning": reasoning,
                    # Snapshot the provider's view of why this retry failed
                    # (finish_reason, raw stop_reason, thinking blocks, ...).
                    # Critical for distinguishing "model returned garbage
                    # JSON" from "model returned empty content with
                    # stop_reason=end_turn" (see Anthropic's handling-stop-
                    # reasons docs) vs "provider-side safety refusal".
                    "response_metadata": response_meta,
                }
                errors.append(err)
                agent_retries += 1

                # Retry-context policy, forked on whether the model
                # produced content at all. Both branches break the
                # identical-retry anti-pattern by appending a user-role
                # nudge (or short-circuiting on safety refusals). Policy
                # lives in `llm_router.*_nudge` so every provider goes
                # through one place.
                diag_suffix = ""
                if response_meta.get("has_empty_content"):
                    # Empty content (Anthropic empty-`end_turn`, Gemini
                    # safety drops, `finish_reason=length` truncations).
                    # The plain Pydantic error ("JSON input should be
                    # string") is uninformative on its own — append the
                    # signals that actually tell you which failure mode
                    # fired, then consult the helper.
                    fr = response_meta.get("finish_reason")
                    rsr = response_meta.get("raw_stop_reason")
                    diag_suffix = (
                        f" [empty_content finish_reason={fr}"
                        f"{' raw_stop_reason=' + str(rsr) if rsr else ''}]"
                    )
                    nudge = empty_content_nudge(response_meta)
                    if nudge is None:
                        refusal_detected = True
                        diag_suffix += " [refusal: abandoning retries]"
                    else:
                        pending_nudges.append({"role": "user", "content": nudge})
                else:
                    # Non-empty but invalid — HunterAction.model_validator
                    # rejected the response (e.g. minimax-m2p7's "sql_query
                    # must be empty when tool is 'submit_flags'"). The
                    # model DID produce parseable JSON with the right top-
                    # level keys; it just picked the wrong field
                    # combination for the chosen tool. Echo the exact
                    # rejection reason + the correct shape for that tool
                    # back as a user nudge so the retry has a concrete
                    # target to fix, not a blind re-guess.
                    pending_nudges.append(
                        {
                            "role": "user",
                            "content": validation_error_nudge(err["messages"]),
                        }
                    )
                msg = f"⚠️ [{self.model_name}] {err['type']} (agent error {agent_retries}/{self.max_agent_errors_per_turn}): {'; '.join(err['messages'])}{diag_suffix}"
                logger.warning(msg)
                if not refusal_detected and agent_retries < self.max_agent_errors_per_turn:
                    time.sleep(base_delay * (2**agent_retries))

            except Exception as e:
                err = {
                    "turn_error": DuringTurnError.CONNECTIVITY_ERROR,
                    "type": type(e).__name__,
                    "messages": _error_messages(e),
                }
                errors.append(err)
                connectivity_retries += 1
                delay = base_delay * (2**connectivity_retries)
                msg = f"⚠️ [{self.model_name}] {err['type']} (connectivity error {connectivity_retries}/{self.max_connectivity_errors_per_turn}): {'; '.join(err['messages'])}"
                if not (
                    isinstance(e, litellm.RateLimitError)
                    or (isinstance(e, litellm.BadRequestError) and "too_many_requests" in str(e))
                ):
                    msg += f"\n   Traceback: {traceback.format_exc()}"
                logger.warning(msg)
                if connectivity_retries < self.max_connectivity_errors_per_turn:
                    time.sleep(delay)

        if refusal_detected:
            logger.error(
                f"❌ [{self.model_name}] Failed after provider-side refusal "
                f"({agent_retries} agent + {connectivity_retries} connectivity "
                "errors; retry loop short-circuited to avoid re-triggering "
                "the content filter)"
            )
        else:
            logger.error(
                f"❌ [{self.model_name}] Failed after {agent_retries} agent + "
                f"{connectivity_retries} connectivity errors"
            )
        status = ToolCallStatus(success=False, n_agent_retries=agent_retries, errors=errors)
        return None, status


def run_benchmark(
    env: ThreatHuntEnv,
    model_name: str,
    max_agent_queries: int = 20,
    max_agent_errors_per_turn: int = MAX_AGENT_ERRORS_PER_TURN,
    max_connectivity_errors_per_turn: int = MAX_CONNECTIVITY_ERRORS_PER_TURN,
    max_tokens: Optional[int] = None,
    max_budget: Optional[float] = None,
    verbose: bool = True,
    **kwargs,
) -> Dict[str, Any]:
    """
    Run a single benchmark episode.

    Args:
        env: ThreatHuntEnv instance
        model_name: Model identifier (e.g., "claude-opus-4-7")
        max_agent_queries: Communicated to the agent in the system prompt. Loop termination is driven by the gym (truncated/terminated) and error crashes.
        max_agent_errors_per_turn: Max validation/execution errors before giving up on a turn
        max_connectivity_errors_per_turn: Max connectivity errors before giving up on a turn
        max_tokens: Max tokens per request
        max_budget: Max budget in USD
        verbose: Print per-turn progress to stdout

    Returns:
        Dict with keys: model, outcome, turns, submitted_timestamps,
        cost_usd, input_tokens, output_tokens, elapsed_s, per_turn,
        error, max_queries, queries_used, seed.
    """
    started_at = time.time()
    agent = UniversalHunter(
        model_name,
        max_tokens=max_tokens,
        max_budget=max_budget,
        max_agent_errors_per_turn=max_agent_errors_per_turn,
        max_connectivity_errors_per_turn=max_connectivity_errors_per_turn,
    )
    obs, info = env.reset()

    # System prompt with schema
    system_prompt = f"""
You are an expert Threat Hunter investigating a potential security breach.

MISSION:
Find all pieces of evidence of malicious activity in the log database.
Evidence includes the exact timestamps of malicious events — always include
the timestamp column in your SELECT statements so the precise times of
suspicious activity are visible in the results. There may be multiple
timestamp columns; timestamps to submit must have 6-digit microsecond precision with Z
suffix (e.g. 2026-01-14T00:14:37.439282Z). Always return the raw timestamp
value, do NOT truncate or reformat it.

{env.get_schema_help()}

IMPORTANT: Query results are limited to {env.query_row_limit} rows. If a query
returns more, only the first {env.query_row_limit} rows will be shown. Use
WHERE clauses and ORDER BY to focus on the most relevant data, and use SQL
LIMIT/OFFSET if you need to paginate through larger result sets.

AVAILABLE ACTIONS:
- run_sql: Execute a SQL query to search the database. This action costs a turn.
- submit_flags: Submit a list of timestamps of events you believe are malicious. This action does not cost a turn.
- give_up: End the hunt early.

Be efficient. Each sql query costs a turn. You have maximum {max_agent_queries} queries to complete the mission.
"""

    # Fireworks's qwen3p6-plus ignores the response_format schema LiteLLM passes
    # (both loose json_object + schema and strict json_schema + strict=True still
    # produce its SFT tool-call dialect like {"sql": "..."} or
    # {"action": "run_sql", "action_input": "..."}). Repro on seed 0 shows an
    # explicit key enumeration in the system prompt deterministically pins the
    # output to HunterAction's shape. Scope the nudge to qwen* so other models'
    # prompts are untouched; if another provider regresses the same way we can
    # broaden the match.
    if "qwen" in model_name.lower():
        system_prompt += """

OUTPUT FORMAT (strict):
Return a single JSON object with exactly these top-level keys:
  - "reasoning" (string, required)
  - "tool" (string, required; one of "run_sql", "submit_flags", "give_up")
  - "sql_query" (string; required when tool is "run_sql")
  - "submitted_timestamps" (array of strings; required when tool is "submit_flags")
Do NOT use any other top-level keys. In particular, do NOT use "sql",
"action", "action_input", "call", "args", "name", or "arguments".
"""

    agent.history.append({"role": "system", "content": system_prompt})

    # The env has no flag ground truth (so it can't tell which submitted
    # timestamps are correct); the harness collects the raw timestamps
    # here and `benchmark.scorer` matches them post-hoc against
    # `datasets/sample_flags.json`.
    submitted_timestamps: List[str] = []
    submitted_set: set = set()
    per_turn: List[Dict[str, Any]] = []

    done = False
    turns = 0
    action_tool = None

    while not done:
        turns += 1

        # Delay between turns to avoid rate limits
        if turns > 1:
            time.sleep(1.0)

        # Track turn timing
        turn_start_time = time.time()

        action, tool_call_status = agent.think(obs)

        turn_end_time = time.time()

        terminated, truncated = False, False
        agent_error_this_turn_overflow = False
        reward = 0  # noqa: F841 — the env's reward is always 0 (no flag ground truth); the variable is kept so the env-step tuple unpack below stays readable.

        if action is None:
            obs = None
            done = True
            info = env._get_info()
        else:
            # Agent-side errors (bad SQL, garbled timestamps) are caught,
            # counted toward max_agent_errors_per_turn, and fed back to the
            # agent as observation text so it can retry.
            #
            # System-side errors (corrupt database data, bad flag values)
            # are NOT caught here — they propagate and crash the run so the
            # root cause (morph bug, regex problem, etc.) is surfaced.
            #
            # RUN_SQL: env.step() catches SQL syntax errors internally and
            # returns them via info["query_error"].  Flag checking against
            # query results (_check_timestamp) is intentionally unwrapped —
            # a crash there means the database contains unparseable
            # timestamps, which is a system bug.
            #
            # SUBMIT_FLAGS: the try/except wraps set_get_flags_in_submitted
            # so garbled agent input is caught, but if a flag's own value
            # is corrupt, parse_iso_timestamp will crash before the
            # candidate loop in _check_timestamp, and that crash propagates
            # through here — correctly surfacing the system bug.
            if action.tool == AgentTool.RUN_SQL:
                obs, reward, terminated, truncated, info = env.step(action.sql_query)
                query_error = info["query_error"]
                if query_error:
                    query_error["turn_error"] = DuringTurnError.AGENT_ERROR
                    tool_call_status.errors.append(query_error)
                    n_agent_errors_this_turn = sum(
                        1
                        for e in tool_call_status.errors
                        if e.get("turn_error") == DuringTurnError.AGENT_ERROR
                    )
                    if n_agent_errors_this_turn >= max_agent_errors_per_turn:
                        done = True
                        agent_error_this_turn_overflow = True

            elif action.tool == AgentTool.SUBMIT_FLAGS:
                timestamps = action.submitted_timestamps
                submit_error = None
                try:
                    new_flags_in_submitted = env.set_get_flags_in_submitted(timestamps)
                except Exception as e:
                    new_flags_in_submitted = []
                    submit_error = {
                        "turn_error": DuringTurnError.AGENT_ERROR,
                        "type": type(e).__name__,
                        "messages": [str(e)],
                    }
                    tool_call_status.errors.append(submit_error)
                    n_agent_errors_this_turn = sum(
                        1
                        for err in tool_call_status.errors
                        if err.get("turn_error") == DuringTurnError.AGENT_ERROR
                    )
                    if n_agent_errors_this_turn >= max_agent_errors_per_turn:
                        done = True
                        agent_error_this_turn_overflow = True
                info = env._get_info(new_flags_in_submitted=new_flags_in_submitted)
                reward = env._calculate_reward(  # noqa: F841 — stub returns 0 (see `reward = 0` above).
                    action_valid=(submit_error is None),
                    n_new_flags=len(new_flags_in_submitted),
                    all_flags_found=info["n_flags_in_submitted"] == info["total_event_flags"],
                )
                obs = (
                    f"Error submitting timestamps: {submit_error['type']}: "
                    f"{'; '.join(submit_error['messages'])}"
                    if submit_error
                    else f"Submitted {len(timestamps)} timestamps."
                )

            elif action.tool == AgentTool.GIVE_UP:
                obs = "Agent gave up."
                done = True
                info = env._get_info()

            else:
                raise ValueError(f"Unknown action tool: {action.tool!r}")

        turn_limit_exceeded = turns >= 1.5 * max_agent_queries
        done = done or terminated or truncated or turn_limit_exceeded

        action_tool = action.tool if action else None
        turn_outcome = (
            TurnOutcome.ERROR
            if action is None or agent_error_this_turn_overflow
            else TurnOutcome.SUCCESS
        )

        # Per-turn trace for plotting (per-turn coverage curves). Carries
        # only the timestamps the agent submitted *new* this turn; the
        # scorer matches them against ground truth at score time.
        new_timestamps_this_turn: List[str] = []
        if action is not None and action.tool == AgentTool.SUBMIT_FLAGS:
            for ts in action.submitted_timestamps or []:
                if isinstance(ts, str) and ts not in submitted_set:
                    submitted_set.add(ts)
                    submitted_timestamps.append(ts)
                    new_timestamps_this_turn.append(ts)
        per_turn.append(
            {
                "turn": turns,
                "tool": str(action_tool) if action_tool is not None else None,
                "duration_s": turn_end_time - turn_start_time,
                "outcome": str(turn_outcome),
                "new_timestamps": new_timestamps_this_turn,
                "input_tokens": agent.total_prompt_tokens,
                "output_tokens": agent.total_completion_tokens,
                "cost_usd": agent.total_cost,
            }
        )

        if verbose:
            model_short = model_name.split("/")[-1]
            seed = kwargs.get("seed", 0)
            rollout = kwargs.get("rollout_id", 0)
            # Provider-uniform log shape: always print `in / cached / out /
            # think / total / cost` in the same order, for every model.
            # Zeros are shown (not suppressed) so scanning the stream across
            # Anthropic / OpenAI / Vertex / Fireworks yields a fixed-width
            # comparison. `cost_src` surfaces whether USD came from LiteLLM
            # ("lm") or our LLM_PRICING fallback ("fb") — catches price
            # regressions at a glance (e.g. a Fireworks model showing "lm"
            # is suspicious because LiteLLM doesn't price Fireworks).
            cost_src = aggregate_cost_source(agent._cost_sources_seen)
            cost_src_short = {
                "litellm": "lm",
                "fallback": "fb",
                "mixed": "mx",
                "none": "--",
            }.get(cost_src, cost_src)
            logger.info(
                f"[{model_short} s{seed} r{rollout} t{turns}] tool={action_tool} "
                f"submitted_total={len(submitted_timestamps)} "
                f"in={agent.total_prompt_tokens:,} "
                f"cached={agent.total_cached_prompt_tokens:,} "
                f"out={agent.total_completion_tokens:,} "
                f"think={agent.total_reasoning_tokens:,} "
                f"total={agent.total_tokens:,} "
                f"cost=${agent.total_cost:.4f}[{cost_src_short}] "
                f"turn_time={turn_end_time - turn_start_time:.1f}s "
                f"outcome={turn_outcome}"
            )

    if terminated:
        run_outcome = RunOutcome.TERMINATED  # gym: all flags found
    elif truncated:
        run_outcome = RunOutcome.TRUNCATED  # gym: query limit exceeded
    elif turn_limit_exceeded:
        run_outcome = RunOutcome.TURN_LIMIT  # 1.5x total turn safety cap
    elif action is not None and action.tool == AgentTool.GIVE_UP:
        run_outcome = RunOutcome.GAVE_UP  # agent chose to stop
    elif action is None or agent_error_this_turn_overflow:
        run_outcome = RunOutcome.ERROR  # LLM failed or too many SQL errors
    else:
        run_outcome = RunOutcome.IN_PROGRESS  # shouldn't normally reach here

    return {
        "model": model_name,
        "outcome": str(run_outcome),
        "turns": turns,
        "submitted_timestamps": submitted_timestamps,
        "cost_usd": float(agent.total_cost),
        "input_tokens": int(agent.total_prompt_tokens),
        "output_tokens": int(agent.total_completion_tokens),
        "elapsed_s": time.time() - started_at,
        "per_turn": per_turn,
        "error": None,
        "max_queries": max_agent_queries,
        "queries_used": int(getattr(env, "query_count", 0)),
        "seed": int(kwargs.get("seed", getattr(env, "_seed", 0))),
    }


def run(
    env: ThreatHuntEnv,
    *,
    model: str,
    max_queries: int = 20,
    max_iterations: Optional[int] = None,
    temperature: float = 0.0,
    timeout: Optional[float] = None,
    seed: int = 0,
    rollout_id: int = 0,
    verbose: bool = False,
    **extra,
) -> Dict[str, Any]:
    """Validator-facing entry point.

    Thin wrapper around `run_benchmark` that adapts the runner's kwarg
    naming. `temperature` is accepted for symmetry with the runner config
    but is intentionally not forwarded — the agent uses each model's
    default sampling so scores stay comparable across runs. `timeout` is
    forwarded as `litellm.request_timeout` for the duration of this run.
    """
    if timeout is not None:
        litellm.request_timeout = float(timeout)

    return run_benchmark(
        env,
        model_name=model,
        max_agent_queries=int(max_queries),
        verbose=verbose,
        seed=seed,
        rollout_id=rollout_id,
    )
