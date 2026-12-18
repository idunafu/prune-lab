"""Model-agnostic canonical record schema for calibration data."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass
class CanonicalMessage:
    role: str  # "system" | "developer" | "user" | "assistant" | "tool"
    content: str = ""
    thinking: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    name: str | None = None


@dataclass
class CanonicalRecord:
    format: Literal["chat", "raw_text"]
    source_name: str
    category: str
    language: str
    messages: list[CanonicalMessage] | None = None
    tools: list[dict[str, Any]] | None = None
    text: str | None = None
    reasoning_effort: str | None = None
    preformatted_harmony: bool = False
    extra: dict[str, Any] = field(default_factory=dict)
