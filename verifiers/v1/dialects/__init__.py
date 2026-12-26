from verifiers.v1.dialects.anthropic import AnthropicDialect
from verifiers.v1.dialects.base import Dialect, StreamParser
from verifiers.v1.dialects.chat import (
    FINISH_REASONS,
    ChatDialect,
    parse_message,
    parse_tools,
)
from verifiers.v1.dialects.gemini_generate_content import GeminiGenerateContentDialect
from verifiers.v1.dialects.gemini_interactions import GeminiInteractionsDialect
from verifiers.v1.dialects.responses import ResponsesDialect

DIALECTS: tuple[Dialect, ...] = (
    ChatDialect(),
    ResponsesDialect(),
    AnthropicDialect(),
    GeminiInteractionsDialect(),
    GeminiGenerateContentDialect(),
)
"""The registered dialects, all served simultaneously by the interception server, which resolves
the wire format from the route a request arrived on."""

__all__ = [
    "DIALECTS",
    "FINISH_REASONS",
    "AnthropicDialect",
    "ChatDialect",
    "Dialect",
    "GeminiGenerateContentDialect",
    "GeminiInteractionsDialect",
    "ResponsesDialect",
    "StreamParser",
    "parse_message",
    "parse_tools",
]
