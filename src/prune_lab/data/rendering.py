"""Chat template rendering and assistant_mask generation (Harmony, <think>, and raw_text)."""

from __future__ import annotations

import inspect
import json
import re
from typing import Any

from prune_lab.data.schema import CanonicalMessage, CanonicalRecord

# Harmony assistant payload span (excludes control/stop tokens — default for HOPE calibration):
# <|start|>assistant [...optional <|channel|>, to=..., <|constrain|>...] <|message|> [CONTENT] (<|end|> | <|call|> | <|return|> | EOF)
_HARMONY_ASSISTANT_SPAN_RE = re.compile(
    r"<\|start\|>assistant(?:(?!<\|(?:start|message|end|call|return)\|>).)*?<\|message\|>(.*?)(?=<\|end\|>|<\|call\|>|<\|return\|>|$)",
    re.DOTALL,
)

# Harmony full assistant generation span (includes channel headers and <|end|>/<|call|>/<|return|> stop tokens — for recovery SFT/KD):
_HARMONY_ASSISTANT_FULL_SPAN_RE = re.compile(
    r"<\|start\|>assistant(.*?(?:<\|end\|>|<\|call\|>|<\|return\|>))",
    re.DOTALL,
)


def _special_token_id_set(tokenizer: Any) -> set[int]:
    ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    for attr in ("bos_token_id", "eos_token_id", "pad_token_id"):
        val = getattr(tokenizer, attr, None)
        if val is not None:
            ids.add(int(val))
    return ids


def _mask_harmony_text(
    tokenizer: Any,
    text: str,
    max_seq_len: int,
    *,
    include_assistant_control_tokens: bool = False,
) -> tuple[list[int], list[int]]:
    """Tokenize Harmony-formatted text and mark assistant spans as 1.

    When `include_assistant_control_tokens=False` (default, HOPE calibration), only assistant
    payload tokens are marked 1 (special/control tokens excluded).
    When `include_assistant_control_tokens=True` (Stage 2 recovery KD+CE), assistant channel
    headers, consecutive `<|start|>assistant` switches, and stop tokens (`<|end|>`, `<|call|>`,
    `<|return|>`) are all marked 1 so the model learns exact channel transitions and EOS.
    """
    if include_assistant_control_tokens:
        spans: list[tuple[int, int]] = []
        prev_end = -1
        for m in _HARMONY_ASSISTANT_FULL_SPAN_RE.finditer(text):
            # Include `<|start|>assistant` on consecutive assistant channels (e.g. analysis -> final)
            span_s = m.start(0) if m.start(0) == prev_end else m.start(1)
            span_e = m.end(1)
            if span_e > span_s:
                spans.append((span_s, span_e))
            prev_end = span_e
    else:
        spans = [
            (m.start(1), m.end(1))
            for m in _HARMONY_ASSISTANT_SPAN_RE.finditer(text)
            if m.end(1) > m.start(1)
        ]

    special_ids = _special_token_id_set(tokenizer)

    if getattr(tokenizer, "is_fast", False):
        enc = tokenizer(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=max_seq_len,
            return_offsets_mapping=True,
        )
        input_ids: list[int] = list(enc["input_ids"])
        offsets: list[tuple[int, int]] = list(enc["offset_mapping"])
        mask = [0] * len(input_ids)
        for idx, (tok_id, (s, e)) in enumerate(zip(input_ids, offsets)):
            if not include_assistant_control_tokens:
                if e <= s or tok_id in special_ids:
                    continue
                for span_s, span_e in spans:
                    if s >= span_s and e <= span_e:
                        mask[idx] = 1
                        break
            else:
                for span_s, span_e in spans:
                    if (span_s <= s < e <= span_e) or (e == s and span_s <= s < span_e):
                        mask[idx] = 1
                        break
        return input_ids, mask

    # Slow tokenizer fallback: segment text by spans and encode piece by piece
    input_ids = []
    mask = []
    cursor = 0
    for span_s, span_e in spans:
        if span_s > cursor:
            prefix_ids = tokenizer.encode(text[cursor:span_s], add_special_tokens=False)
            input_ids.extend(prefix_ids)
            mask.extend([0] * len(prefix_ids))
        body_ids = tokenizer.encode(text[span_s:span_e], add_special_tokens=False)
        input_ids.extend(body_ids)
        if include_assistant_control_tokens:
            mask.extend([1] * len(body_ids))
        else:
            mask.extend([0 if tid in special_ids else 1 for tid in body_ids])
        cursor = span_e
    if cursor < len(text):
        tail_ids = tokenizer.encode(text[cursor:], add_special_tokens=False)
        input_ids.extend(tail_ids)
        mask.extend([0] * len(tail_ids))

    return input_ids[:max_seq_len], mask[:max_seq_len]


def _message_to_template_dict(msg: CanonicalMessage) -> dict[str, Any]:
    d: dict[str, Any] = {"role": msg.role, "content": msg.content}
    if msg.thinking:
        # Support both `thinking` (Harmony / HF v5) and `reasoning_content` conventions
        d["thinking"] = msg.thinking
        d["reasoning_content"] = msg.thinking
    if msg.tool_calls:
        d["tool_calls"] = msg.tool_calls
    if msg.name:
        d["name"] = msg.name
    return d


def _call_chat_template(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    reasoning_effort: str | None = None,
    add_generation_prompt: bool = False,
    tokenize: bool = False,
) -> Any:
    kwargs: dict[str, Any] = {
        "tokenize": tokenize,
        "add_generation_prompt": add_generation_prompt,
    }
    if tools:
        kwargs["tools"] = tools

    # Pass reasoning_effort when supported by tokenizer/template (e.g. llm-jp-4.1 Harmony)
    if reasoning_effort:
        sig = inspect.signature(tokenizer.apply_chat_template)
        if "reasoning_effort" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            kwargs["reasoning_effort"] = reasoning_effort

    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("reasoning_effort", None)
        kwargs.pop("tools", None)
        return tokenizer.apply_chat_template(messages, **kwargs)


def _render_fallback_chat(
    tokenizer: Any,
    messages: list[CanonicalMessage],
    max_seq_len: int,
) -> tuple[list[int], list[int]]:
    """Fallback renderer when a tokenizer has no chat_template configured."""
    special_ids = _special_token_id_set(tokenizer)
    input_ids: list[int] = []
    mask: list[int] = []
    bos = getattr(tokenizer, "bos_token_id", None)
    if bos is not None:
        input_ids.append(int(bos))
        mask.append(0)

    for msg in messages:
        header = f"\n### {msg.role}:\n"
        header_ids = tokenizer.encode(header, add_special_tokens=False)
        input_ids.extend(header_ids)
        mask.extend([0] * len(header_ids))

        body_parts: list[str] = []
        if msg.thinking:
            body_parts.append(f"<think>\n{msg.thinking}\n</think>\n")
        if msg.content:
            body_parts.append(msg.content)
        if msg.tool_calls:
            body_parts.append(json.dumps(msg.tool_calls, ensure_ascii=False))
        body_ids = tokenizer.encode("".join(body_parts), add_special_tokens=False)
        input_ids.extend(body_ids)
        if msg.role == "assistant":
            mask.extend([0 if tid in special_ids else 1 for tid in body_ids])
        else:
            mask.extend([0] * len(body_ids))

    return input_ids[:max_seq_len], mask[:max_seq_len]


def render_record(
    tokenizer: Any,
    record: CanonicalRecord,
    max_seq_len: int,
    *,
    include_assistant_control_tokens: bool = False,
) -> tuple[list[int], list[int]]:
    """Render a CanonicalRecord into (input_ids, assistant_mask) capped at max_seq_len."""
    special_ids = _special_token_id_set(tokenizer)

    if record.preformatted_harmony and record.text:
        return _mask_harmony_text(
            tokenizer,
            record.text,
            max_seq_len,
            include_assistant_control_tokens=include_assistant_control_tokens,
        )

    if record.format == "raw_text":
        text = record.text or ""
        ids = tokenizer.encode(text, add_special_tokens=True, truncation=True, max_length=max_seq_len)
        mask = [0 if tid in special_ids else 1 for tid in ids]
        return list(ids), mask

    messages = record.messages or []
    if not messages:
        return [], []

    if not getattr(tokenizer, "chat_template", None):
        return _render_fallback_chat(tokenizer, messages, max_seq_len)

    tmpl_msgs = [_message_to_template_dict(m) for m in messages]
    full_rendered = _call_chat_template(
        tokenizer,
        tmpl_msgs,
        tools=record.tools,
        reasoning_effort=record.reasoning_effort,
        add_generation_prompt=False,
        tokenize=False,
    )

    # Harmony templates emit explicit channel markers; use exact span parser
    if isinstance(full_rendered, str) and "<|start|>assistant" in full_rendered and "<|message|>" in full_rendered:
        return _mask_harmony_text(
            tokenizer,
            full_rendered,
            max_seq_len,
            include_assistant_control_tokens=include_assistant_control_tokens,
        )

    # Generic chat template: derive assistant token spans via incremental prefix diffs
    full_ids: list[int] = list(
        tokenizer.encode(full_rendered, add_special_tokens=False, truncation=True, max_length=max_seq_len)
    )
    mask = [0] * len(full_ids)

    for i, msg in enumerate(messages):
        if msg.role != "assistant":
            continue
        prefix_text = _call_chat_template(
            tokenizer,
            tmpl_msgs[:i],
            tools=record.tools,
            reasoning_effort=record.reasoning_effort,
            add_generation_prompt=True,
            tokenize=False,
        )
        upto_text = _call_chat_template(
            tokenizer,
            tmpl_msgs[: i + 1],
            tools=record.tools,
            reasoning_effort=record.reasoning_effort,
            add_generation_prompt=False,
            tokenize=False,
        )
        start_idx = len(tokenizer.encode(prefix_text, add_special_tokens=False))
        end_idx = len(tokenizer.encode(upto_text, add_special_tokens=False))
        for pos in range(min(start_idx, len(full_ids)), min(end_idx, len(full_ids))):
            if include_assistant_control_tokens or full_ids[pos] not in special_ids:
                mask[pos] = 1

    return full_ids, mask


def format_mask_preview(
    tokenizer: Any,
    input_ids: list[int],
    assistant_mask: list[int],
    max_tokens_preview: int = 256,
) -> str:
    """Create a human-readable preview showing masked-out vs included spans."""
    ids = input_ids[:max_tokens_preview]
    msk = assistant_mask[:max_tokens_preview]
    if not ids:
        return "(empty)"

    chunks: list[str] = []
    cur_flag = msk[0]
    cur_ids = [ids[0]]
    for tid, flag in zip(ids[1:], msk[1:]):
        if flag == cur_flag:
            cur_ids.append(tid)
        else:
            decoded = tokenizer.decode(cur_ids, skip_special_tokens=False)
            chunks.append(f"«{decoded}»" if cur_flag == 1 else f"[0:{decoded}]")
            cur_flag = flag
            cur_ids = [tid]
    decoded = tokenizer.decode(cur_ids, skip_special_tokens=False)
    chunks.append(f"«{decoded}»" if cur_flag == 1 else f"[0:{decoded}]")
    suffix = " ... (truncated)" if len(input_ids) > max_tokens_preview else ""
    return "".join(chunks) + suffix
