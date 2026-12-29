"""Tool-output bounding and context compaction for bundled chat programs."""

import time
from typing import TYPE_CHECKING

from openai import APIError, APIStatusError, AsyncOpenAI

if TYPE_CHECKING:
    # The harness bundles this module into the generated script before execution.
    from verifiers.v1.harnesses.utils.core import chat  # noqa: TC004

RESERVE_TOKENS = 16_384
"""Compact when this many tokens remain below the model context window."""

COMPACTION_ATTEMPTS = 3
"""Default summary replies per compaction before it fails: an empty, cut-off or
tool-calling reply is resampled."""

TOOL_OUTPUT_MAX_BYTES = 20_000
"""Middle-out truncation budget for one tool result before it enters the conversation."""

CODEX_COMPACTION_PROMPT = """You are performing a CONTEXT CHECKPOINT COMPACTION. Create a handoff summary for another LLM that will resume the task.

Include:
- Current progress and key decisions made
- Important context, constraints, or user preferences
- What remains to be done (clear next steps)
- Any critical data, examples, or references needed to continue

Be concise, structured, and focused on helping the next LLM seamlessly continue the work."""

CHECKPOINT_COMPACTION_PROMPT = f"""{CODEX_COMPACTION_PROMPT}

Reply with the summary as plain text. Do not call any tools - summarize from the conversation as it stands."""

POST_COMPACTION_FRAMING = """Another language model started to solve this problem and produced \
a summary of its thinking process. You also have access to the state of the tools that \
were used by that language model. Use this to build on the work \
that has already been done and avoid duplicating work. Here is \
the summary produced by the other language model, use the \
information in this summary to assist with your own analysis:"""

CONTEXT_OVERFLOW_MARKERS = (
    # OpenAI error code "context_length_exceeded"; OpenRouter relays the raw body.
    "context_length_exceeded",
    # OpenAI Responses/Completions: "Your input exceeds the context window of this model".
    "exceeds the context window",
    # OpenAI chat: "Input tokens exceed the configured limit of N tokens. Please reduce
    # the length of the messages."; Groq words it the same way.
    "reduce the length of the messages",
    # vLLM: "This model's maximum context length is N tokens"; the renderers pre-flight:
    # "Prompt length (N) exceeds maximum context length (M)"; Mistral uses the same words.
    "maximum context length",
    # Anthropic: "prompt is too long: N tokens > M maximum".
    "prompt is too long",
    # Anthropic byte-size overflow: HTTP 413 {"type": "request_too_large"}.
    "request_too_large",
    # HTTP proxies reject an oversized body with 413 "Request Entity Too Large".
    "request entity too large",
    # Google: "The input token count (N) exceeds the maximum number of tokens allowed (M)".
    "exceeds the maximum number of tokens",
    # xAI: "This model's maximum prompt length is N but the request contains M tokens".
    "maximum prompt length is",
)

CONTEXT_WINDOW_FIELDS = (
    "max_model_len",
    "context_length",
    "context_window",
    "max_context_length",
)


class CompactionFailed(Exception):
    """Every checkpoint attempt failed - the caller ends the run cleanly instead."""


class CompactionFormatViolation(CompactionFailed):
    """The model answered every checkpoint attempt, but never with a usable summary."""


def is_context_overflow(error: APIStatusError) -> bool:
    details = f"{error} {error.body or ''}"
    # An overflow is deterministic: a 400, or a 413 for a byte-size cap.
    return error.status_code in (400, 413) and any(
        marker in details.casefold() for marker in CONTEXT_OVERFLOW_MARKERS
    )


def default_threshold(context_window: int) -> int:
    """Leave a fixed reserve below the window; small windows keep at least half."""
    return max(context_window - RESERVE_TOKENS, context_window // 2)


async def discover_threshold(client: AsyncOpenAI, model: str) -> int | None:
    """The compaction threshold, when the provider's model card advertises a context window.

    `models.list()` keeps provider extensions in each card's `model_extra`; a raw
    `cast_to` parse breaks on one Python version or another."""
    try:
        page = await client.models.list()
    except APIError:
        return None
    for card in page.data:
        if card.id != model:
            continue
        extra = card.model_extra or {}
        for field in CONTEXT_WINDOW_FIELDS:
            value = extra.get(field)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return default_threshold(value)
        break
    return None


def compactable(messages: list[dict]) -> bool:
    """Whether compaction can reclaim anything - some history beyond the task exists."""
    first_user = next(
        (i for i, m in enumerate(messages) if m.get("role") == "user"), None
    )
    return any(
        m.get("role") != "system" and i != first_user for i, m in enumerate(messages)
    )


def bound_tool_message(message: dict) -> dict:
    """Bound a tool message before it enters the conversation."""
    content = message.get("content")
    if isinstance(content, str):
        return {**message, "content": truncate_tool_output(content)}
    # Multimodal results come back as content-part lists; only plain text is truncated.
    return message


def truncate_tool_output(text: str) -> str:
    """Keep the head and tail of an oversized tool result and say what was cut."""
    data = text.encode("utf-8")
    if len(data) <= TOOL_OUTPUT_MAX_BYTES:
        return text
    keep = TOOL_OUTPUT_MAX_BYTES // 2
    head = data[:keep].decode("utf-8", errors="ignore")
    tail = data[-keep:].decode("utf-8", errors="ignore")
    return (
        f"Warning: truncated output (original token count: {estimated_tokens(text)})\n"
        f"Total output lines: {text.count(chr(10)) + 1}\n\n"
        f"{head}\n[... {len(data) - 2 * keep} bytes truncated ...]\n{tail}"
    )


def estimated_tokens(chars: str) -> int:
    """Rough token count at four characters per token."""
    return (len(chars) + 3) // 4


def context_tokens(completion) -> int:
    usage = completion.usage
    if usage is None:
        return 0
    return (usage.prompt_tokens or 0) + (usage.completion_tokens or 0)


def _format_duration(seconds: float) -> str:
    remaining = max(0, round(seconds))
    if remaining >= 60:
        minutes, secs = divmod(remaining, 60)
        return f"~{minutes}m {secs}s" if secs else f"~{minutes}m"
    return f"~{remaining}s"


def format_budget_notice(
    compaction_count: int,
    *,
    turns_used: int = 0,
    max_turns: int | None = None,
    output_tokens_used: int = 0,
    max_output_tokens: int | None = None,
    total_tokens_used: int = 0,
    max_total_tokens: int | None = None,
    elapsed_seconds: float | None = None,
    timeout_seconds: float | None = None,
) -> str:
    """Compact status line reporting checkpoint number and remaining rollout budgets."""
    parts: list[str] = []
    if max_turns is not None:
        parts.append(f"turns remaining: {max(0, max_turns - turns_used)}/{max_turns}")
    if max_output_tokens is not None:
        rem_out = max(0, max_output_tokens - output_tokens_used)
        parts.append(f"output tokens remaining: ~{rem_out:,}/{max_output_tokens:,}")
    if max_total_tokens is not None:
        rem_tot = max(0, max_total_tokens - total_tokens_used)
        parts.append(f"total tokens remaining: ~{rem_tot:,}/{max_total_tokens:,}")
    if timeout_seconds is not None and elapsed_seconds is not None:
        rem_sec = max(0.0, timeout_seconds - elapsed_seconds)
        parts.append(f"time remaining: {_format_duration(rem_sec)}")
    header = f"Context checkpoint #{compaction_count}"
    return f"[{header} — {', '.join(parts)}]" if parts else f"[{header}]"


class Compactor:
    """Compact once and retry once when a model turn exhausts its context."""

    def __init__(
        self,
        client,
        model,
        tools,
        enabled,
        threshold,
        attempts,
        *,
        budget_notice: bool = False,
        max_turns: int | None = None,
        max_output_tokens: int | None = None,
        max_total_tokens: int | None = None,
        rollout_timeout: float | None = None,
    ):
        self.client = client
        self.model = model
        self.tools = tools
        self.enabled = enabled
        self.threshold = threshold
        self.attempts = attempts
        self.budget_notice = budget_notice
        self.max_turns = max_turns
        self.max_output_tokens = max_output_tokens
        self.max_total_tokens = max_total_tokens
        self.rollout_timeout = rollout_timeout
        self.compacted = False
        self.compaction_count = 0
        self.turns_used = 0
        self.output_tokens_used = 0
        self.total_tokens_used = 0
        self._prev_seq_tokens = 0
        self._start_time = time.monotonic()
        self.last_good = 0
        """Length of the fallback prefix. Adding a checkpoint can still overflow."""

    def _record_usage(self, completion) -> None:
        self.turns_used += 1
        usage = completion.usage
        if usage is None:
            return
        prompt_tok = usage.prompt_tokens or 0
        comp_tok = usage.completion_tokens or 0
        new_input = max(0, prompt_tok - self._prev_seq_tokens)
        self.output_tokens_used += comp_tok
        self.total_tokens_used += new_input + comp_tok
        self._prev_seq_tokens = prompt_tok + comp_tok

    def reached(self, completion, extra_tokens: int = 0) -> bool:
        return (
            self.enabled
            and self.threshold is not None
            and context_tokens(completion) + extra_tokens >= self.threshold
        )

    def note_good(self, messages: list[dict]) -> None:
        self.last_good = len(messages)

    async def complete(self, messages: list[dict]):
        try:
            completion = await chat(self.client, self.model, messages, self.tools)
        except APIStatusError as error:
            if (
                not self.enabled
                or self.threshold is None
                or not is_context_overflow(error)
            ):
                raise
            if not compactable(messages):
                if self.compacted:
                    # The conversation is already a compaction floor and still
                    # overflows - out of moves, end cleanly.
                    raise CompactionFailed(
                        "the compacted conversation still overflows"
                    ) from error
                raise
        else:
            self._record_usage(completion)
            choice = completion.choices[0]
            if not self.reached(completion):
                # This exact prompt was accepted below the threshold.
                self.note_good(messages)
                return completion, messages
            if choice.finish_reason != "length" or not compactable(messages):
                return completion, messages

        messages = await self.compact(messages)
        try:
            completion = await chat(self.client, self.model, messages, self.tools)
        except APIStatusError as error:
            # A large tool response may still exceed the available space.
            if is_context_overflow(error):
                raise CompactionFailed(
                    "the rebuilt conversation still overflows"
                ) from error
            raise
        self._record_usage(completion)
        return completion, messages

    async def compact(self, messages: list[dict]) -> list[dict]:
        # Retry an overflowing checkpoint once on a shorter prefix. Only model
        # replies count toward the reply budget.
        base = messages
        replies = 0
        while replies < self.attempts:
            checkpoint = [
                *base,
                {"role": "user", "content": CHECKPOINT_COMPACTION_PROMPT},
            ]
            try:
                completion = await chat(
                    self.client,
                    self.model,
                    checkpoint,
                    self.tools,
                    tool_choice="none",
                )
            except APIStatusError as error:
                if not is_context_overflow(error):
                    raise
                if not 0 < self.last_good < len(base):
                    raise CompactionFailed(
                        "the checkpoint over the last good snapshot still overflows"
                    ) from error
                base = messages[: self.last_good]
                continue
            self._record_usage(completion)
            replies += 1
            choice = completion.choices[0]
            message = choice.message
            # Reasoning never enters the summary: only the reply's final text
            # counts, so a reply that lives entirely in the reasoning channel
            # is resampled like an empty one, and so is one the length limit cut off.
            text = (message.content or "").strip()
            if choice.finish_reason == "stop" and not message.tool_calls and text:
                self.compaction_count += 1
                framed = POST_COMPACTION_FRAMING + "\n\n" + text
                if self.budget_notice:
                    notice = format_budget_notice(
                        self.compaction_count,
                        turns_used=self.turns_used,
                        max_turns=self.max_turns,
                        output_tokens_used=self.output_tokens_used,
                        max_output_tokens=self.max_output_tokens,
                        total_tokens_used=self.total_tokens_used,
                        max_total_tokens=self.max_total_tokens,
                        elapsed_seconds=time.monotonic() - self._start_time,
                        timeout_seconds=self.rollout_timeout,
                    )
                    framed = framed + "\n\n" + notice
                rebuilt = [
                    message for message in base if message.get("role") == "system"
                ]
                rebuilt.append({"role": "user", "content": framed})
                self.note_good(rebuilt)
                # The summary cannot cover actions after the fallback prefix.
                # Keep their calls and results together, with the original IDs.
                rebuilt.extend(messages[len(base) :])
                self.compacted = True
                self._prev_seq_tokens = 0
                return rebuilt
        raise CompactionFormatViolation(
            f"no usable summary after {self.attempts} attempts"
        )
