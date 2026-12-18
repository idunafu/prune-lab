"""Streaming HF / local dataset loaders and heterogeneous schema normalization."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from prune_lab.config.data_config import DataSourceConfig
from prune_lab.data.schema import CanonicalMessage, CanonicalRecord

_THINK_RE = re.compile(r"<think>(.*?)</think>\s*", re.DOTALL)
_ROLE_MAP = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "model": "assistant",
    "system": "system",
    "developer": "developer",
    "tool": "tool",
    "observation": "tool",
    "function": "tool",
    "function_call": "assistant",
}


def _split_inline_think(text: str) -> tuple[str | None, str]:
    """Extract inline <think>...</think> blocks into (thinking, content)."""
    if not text:
        return None, ""
    matches = _THINK_RE.findall(text)
    if not matches:
        return None, text
    thinking = "\n".join(m.strip() for m in matches if m.strip())
    remaining = _THINK_RE.sub("", text).strip()
    return (thinking or None), remaining


def _parse_tools(raw_tools: Any) -> list[dict[str, Any]] | None:
    if raw_tools is None:
        return None
    if isinstance(raw_tools, str):
        raw_tools = raw_tools.strip()
        if not raw_tools:
            return None
        try:
            parsed = json.loads(raw_tools)
        except json.JSONDecodeError:
            return None
        raw_tools = parsed
    if isinstance(raw_tools, list) and raw_tools:
        return [t for t in raw_tools if isinstance(t, dict)]
    return None


def _extract_block_text(content_raw: Any) -> str:
    if content_raw is None:
        return ""
    if isinstance(content_raw, list):
        parts: list[str] = []
        for blk in content_raw:
            if isinstance(blk, dict):
                val = (
                    blk.get("text")
                    or blk.get("content")
                    or blk.get("instructions")
                    or blk.get("model_identity")
                    or ""
                )
                parts.append(str(val))
            else:
                parts.append(str(blk))
        return "\n".join(p for p in parts if p)
    return str(content_raw)


def _is_native_harmony_messages(raw_messages: list[Any]) -> bool:
    """Detect llm-jp-4.1 / OpenAI Harmony structured message dicts."""
    for item in raw_messages:
        if not isinstance(item, dict):
            continue
        if "channel" in item or "recipient" in item:
            return True
        c = item.get("content")
        if (
            isinstance(c, list)
            and c
            and isinstance(c[0], dict)
            and ("model_identity" in c[0] or "instructions" in c[0])
        ):
            return True
    return False


def _harmony_messages_to_text(raw_messages: list[Any]) -> str:
    """Serialize structured Harmony messages (llm-jp-4.1-thinking-sft-data) to native Harmony text."""
    parts: list[str] = []
    last_idx = len(raw_messages) - 1
    for i, item in enumerate(raw_messages):
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "user").strip().lower()
        channel = item.get("channel")
        recipient = item.get("recipient")
        content_type = item.get("content_type")
        name = item.get("name")
        content_raw = item.get("content")

        if role == "system" and isinstance(content_raw, list) and content_raw and isinstance(content_raw[0], dict):
            meta = content_raw[0]
            sys_lines = [str(meta.get("model_identity", "You are LLM-jp-4, a large language model trained by LLM-jp."))]
            if meta.get("knowledge_cutoff"):
                sys_lines.append(f"Knowledge cutoff: {meta['knowledge_cutoff']}")
            if meta.get("reasoning_effort"):
                sys_lines.append(f"\nReasoning: {str(meta['reasoning_effort']).lower()}")
            sys_lines.append("\n# Valid channels: analysis, commentary, final. Channel must be included for every message.")
            body = "\n".join(sys_lines)
            parts.append(f"<|start|>system<|message|>{body}<|end|>")
            continue

        body = _extract_block_text(content_raw)
        if role == "developer":
            parts.append(f"<|start|>developer<|message|>{body}<|end|>")
        elif role == "user":
            parts.append(f"<|start|>user<|message|>{body}<|end|>")
        elif role == "tool":
            src_name = str(name or "functions.tool")
            ch = f"<|channel|>{channel}" if channel else ""
            parts.append(f"<|start|>{src_name} to=assistant{ch}<|message|>{body}<|end|>")
        elif role == "assistant":
            header = "<|start|>assistant"
            if channel:
                header += f"<|channel|>{channel}"
            if recipient:
                header += f" to={recipient}"
            if content_type:
                ct = str(content_type).strip()
                header += f" {ct}" if ct.startswith("<|constrain|>") else f" <|constrain|>{ct}"
            if recipient:
                end_tok = "<|call|>"
            elif channel == "final" and i == last_idx:
                end_tok = "<|return|>"
            else:
                end_tok = "<|end|>"
            parts.append(f"{header}<|message|>{body}{end_tok}")
        else:
            parts.append(f"<|start|>{role}<|message|>{body}<|end|>")
    return "".join(parts)


def _normalize_message_list(raw_messages: list[Any]) -> list[CanonicalMessage]:
    out: list[CanonicalMessage] = []
    last_tool_names: list[str] = []
    tool_result_cursor = 0

    for item in raw_messages:
        if not isinstance(item, dict):
            continue
        raw_role = str(item.get("role") or item.get("from") or "user").strip().lower()
        role = _ROLE_MAP.get(raw_role, raw_role)

        content_raw = item.get("content")
        if content_raw is None:
            content_raw = item.get("value", "")
        content = _extract_block_text(content_raw)

        thinking_raw = item.get("thinking") or item.get("reasoning_content") or item.get("reasoning")
        thinking = str(thinking_raw).strip() if thinking_raw else None

        if role == "assistant" and thinking is None and "<think>" in content:
            thinking, content = _split_inline_think(content)

        tool_calls = item.get("tool_calls")
        if isinstance(tool_calls, str):
            try:
                tool_calls = json.loads(tool_calls)
            except json.JSONDecodeError:
                tool_calls = None
        if tool_calls is not None and not isinstance(tool_calls, list):
            tool_calls = None

        # Harmony templates forbid setting BOTH content and thinking when tool_calls are present
        if role == "assistant" and tool_calls:
            if thinking and content.strip():
                thinking = f"{thinking}\n{content.strip()}"
                content = ""
            elif not thinking and content.strip():
                thinking = content.strip()
                content = ""
            last_tool_names = []
            tool_result_cursor = 0
            for tc in tool_calls:
                if isinstance(tc, dict):
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    fname = fn.get("name") if isinstance(fn, dict) else None
                    if fname:
                        last_tool_names.append(str(fname))

        msg_name = item.get("name")
        if role == "tool" and not msg_name:
            if tool_result_cursor < len(last_tool_names):
                msg_name = last_tool_names[tool_result_cursor]
                tool_result_cursor += 1
            elif last_tool_names:
                msg_name = last_tool_names[-1]
            else:
                msg_name = "tool"

        out.append(
            CanonicalMessage(
                role=role,
                content=content,
                thinking=thinking,
                tool_calls=tool_calls,
                name=str(msg_name) if msg_name else None,
            )
        )
    return out


def normalize_row(
    row: dict[str, Any],
    source: DataSourceConfig,
    default_reasoning_effort: str | None = None,
) -> CanonicalRecord | None:
    """Normalize a single raw dataset row into a CanonicalRecord."""
    if source.filter_field and source.filter_values:
        val = row.get(source.filter_field)
        if str(val) not in set(source.filter_values):
            return None

    effort = source.reasoning_effort if source.reasoning_effort is not None else default_reasoning_effort

    if source.format == "raw_text":
        text_key = source.text_field or "text"
        text = row.get(text_key)
        if not text:
            for fallback in ("content", "document", "body"):
                if row.get(fallback):
                    text = row[fallback]
                    break
        if not text or not isinstance(text, str) or not text.strip():
            return None
        is_harmony = "<|start|>assistant" in text and "<|message|>" in text
        return CanonicalRecord(
            format="raw_text",
            source_name=source.name,
            category=source.category,
            language=source.language,
            text=text,
            reasoning_effort=effort,
            preformatted_harmony=is_harmony,
        )

    # Chat format
    tools = _parse_tools(row.get(source.tools_field) if source.tools_field else row.get("tools"))

    # 1. Explicit chosen field (e.g. DPO datasets)
    if source.chosen_field and source.chosen_field in row:
        chosen = row[source.chosen_field]
        if isinstance(chosen, list):
            msgs = _normalize_message_list(chosen)
            if msgs:
                return CanonicalRecord(
                    format="chat",
                    source_name=source.name,
                    category=source.category,
                    language=source.language,
                    messages=msgs,
                    tools=tools,
                    reasoning_effort=effort,
                )

    # 2. Message list columns (also handles JSON-encoded lists such as llm-jp-4.1-thinking-sft-data)
    msg_candidates = [source.messages_field] if source.messages_field else ["messages", "conversations", "trajectory"]
    for key in msg_candidates:
        if not key or key not in row:
            continue
        raw_val = row[key]
        if isinstance(raw_val, str) and raw_val.lstrip().startswith("["):
            try:
                raw_val = json.loads(raw_val)
            except json.JSONDecodeError:
                raw_val = None
        if isinstance(raw_val, list) and raw_val:
            if _is_native_harmony_messages(raw_val):
                harmony_text = _harmony_messages_to_text(raw_val)
                if harmony_text:
                    return CanonicalRecord(
                        format="raw_text",
                        source_name=source.name,
                        category=source.category,
                        language=source.language,
                        text=harmony_text,
                        reasoning_effort=effort,
                        preformatted_harmony=True,
                    )
            msgs = _normalize_message_list(raw_val)
            if msgs:
                return CanonicalRecord(
                    format="chat",
                    source_name=source.name,
                    category=source.category,
                    language=source.language,
                    messages=msgs,
                    tools=tools,
                    reasoning_effort=effort,
                )

    # 3. Pre-formatted Harmony text column (e.g. llm-jp-4.1-thinking-sft-data text field)
    text_key = source.text_field or "text"
    if text_key in row and isinstance(row[text_key], str) and "<|start|>assistant" in row[text_key]:
        return CanonicalRecord(
            format="raw_text",
            source_name=source.name,
            category=source.category,
            language=source.language,
            text=row[text_key],
            reasoning_effort=effort,
            preformatted_harmony=True,
        )

    # 4. Prompt + response pair columns
    prompt_keys = [source.prompt_field] if source.prompt_field else ["prompt", "instruction", "input", "question"]
    resp_keys = [source.response_field] if source.response_field else ["response", "output", "answer", "completion"]
    prompt_val = next((row[k] for k in prompt_keys if k and row.get(k)), None)
    resp_val = next((row[k] for k in resp_keys if k and row.get(k)), None)
    if prompt_val is not None and resp_val is not None:
        resp_str = str(resp_val)
        thinking = None
        if source.thinking_field and row.get(source.thinking_field):
            thinking = str(row[source.thinking_field]).strip() or None
        elif "<think>" in resp_str:
            thinking, resp_str = _split_inline_think(resp_str)
        msgs = [
            CanonicalMessage(role="user", content=str(prompt_val)),
            CanonicalMessage(role="assistant", content=resp_str, thinking=thinking),
        ]
        return CanonicalRecord(
            format="chat",
            source_name=source.name,
            category=source.category,
            language=source.language,
            messages=msgs,
            tools=tools,
            reasoning_effort=effort,
        )

    return None


def _iter_local_rows(path: Path) -> Iterator[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)
    elif suffix == ".json":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            yield from data
        elif isinstance(data, dict):
            yield data
    elif suffix == ".parquet":
        table = pq.read_table(path)
        yield from table.to_pylist()
    else:
        raise ValueError(f"Unsupported local dataset format: {path}")


def iter_source_records(
    source: DataSourceConfig,
    seed: int = 42,
    default_reasoning_effort: str | None = None,
) -> Iterator[CanonicalRecord]:
    """Stream and normalize records from either a local file or Hugging Face Hub dataset."""
    if source.local_path:
        raw_iter: Iterator[dict[str, Any]] = _iter_local_rows(Path(source.local_path))
    else:
        from datasets import load_dataset

        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        kwargs: dict[str, Any] = {
            "path": source.repo_id,
            "split": source.split,
            "streaming": source.streaming,
            "token": token,
        }
        if source.subset:
            kwargs["name"] = source.subset
        ds = load_dataset(**kwargs)
        if source.streaming and source.shuffle_buffer_size > 0:
            ds = ds.shuffle(seed=seed, buffer_size=source.shuffle_buffer_size)
        elif not source.streaming:
            ds = ds.shuffle(seed=seed)
        raw_iter = iter(ds)

    for row in raw_iter:
        rec = normalize_row(row, source, default_reasoning_effort=default_reasoning_effort)
        if rec is not None:
            yield rec
