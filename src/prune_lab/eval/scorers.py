"""Automated scorers for MC, MGSM math, HumanEval execution, JSON Tool Call, and creative/multilingual health."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter
from typing import Any

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
_HARMONY_FINAL_RE = re.compile(
    r"<\|channel\|>\s*final(?:(?!<\|(?:start|message|end|call|return)\|>).)*?<\|message\|>(.*?)(?=<\|end\|>|<\|return\|>|<\|call\|>|$)",
    re.DOTALL,
)
_HARMONY_TOOL_RE = re.compile(
    r"(?:to=([a-zA-Z_][a-zA-Z0-9_.-]*)\s*(?:<\|channel\|>\s*commentary)?|<\|channel\|>\s*commentary\s+to=([a-zA-Z_][a-zA-Z0-9_.-]*))"
    r"(?:(?!<\|(?:start|message|end|call|return)\|>).)*?<\|message\|>\s*(.*?)(?=<\|call\|>|<\|end\|>|<\|return\|>|$)",
    re.DOTALL,
)
_HARMONY_ANALYSIS_RE = re.compile(
    r"<\|channel\|>\s*analysis(?:(?!<\|(?:start|message|end|call|return)\|>).)*?<\|message\|>(.*?)(?=<\|end\|>|<\|start\|>|$)",
    re.DOTALL,
)


def parse_harmony_raw(text: str) -> tuple[str, str, list[dict[str, Any]]]:
    """Extract (final_content, reasoning, tool_calls) from raw Harmony text if Harmony markers exist."""
    if not text or "<|message|>" not in text:
        return text or "", "", []

    reasoning_parts = [m.group(1).strip() for m in _HARMONY_ANALYSIS_RE.finditer(text) if m.group(1).strip()]
    final_parts = [m.group(1).strip() for m in _HARMONY_FINAL_RE.finditer(text) if m.group(1).strip()]

    tool_calls: list[dict[str, Any]] = []
    for m in _HARMONY_TOOL_RE.finditer(text):
        fname = (m.group(1) or m.group(2) or "").strip()
        raw_args = m.group(3).strip()
        if fname:
            tool_calls.append({"type": "function", "function": {"name": fname, "arguments": raw_args}})

    return "\n".join(final_parts).strip(), "\n".join(reasoning_parts).strip(), tool_calls


def strip_thinking(text: str) -> str:
    """Remove inline <think>...</think> or raw Harmony analysis channels to get final text."""
    if text and "<|message|>" in text:
        final_text, _, _ = parse_harmony_raw(text)
        return final_text
    return _THINK_BLOCK_RE.sub("", text or "").strip()


def score_multiple_choice(content: str, reference: dict[str, Any]) -> dict[str, Any]:
    final_text = strip_thinking(content)
    gold = str(reference["answer_letter"]).strip().upper()
    valid = [str(x).upper() for x in reference.get("valid_letters", ["A", "B", "C", "D"])]
    letter_pat = "|".join(re.escape(v) for v in valid)

    pred: str | None = None
    # Priority 1: explicit "Answer: X" / "答え: X" / "正解: X"
    explicit = re.findall(
        rf"(?:Answer|答え|正解|解答)\s*[:：]\s*\**\s*({letter_pat})\b",
        final_text,
        flags=re.IGNORECASE,
    )
    if explicit:
        pred = explicit[-1].upper()
    else:
        # Priority 2: standalone choice letter near the end
        tail = final_text[-120:]
        matches = re.findall(rf"(?<![A-Za-z])({letter_pat})(?![A-Za-z])", tail)
        if matches:
            pred = matches[-1].upper()

    correct = pred == gold
    return {
        "score": 1.0 if correct else 0.0,
        "correct": correct,
        "predicted": pred,
        "gold": gold,
        "empty_final": len(final_text) == 0,
    }


def score_math_number(content: str, reference: dict[str, Any]) -> dict[str, Any]:
    final_text = strip_thinking(content)
    gold = float(reference["answer_number"])

    pred: float | None = None
    # Priority 1: Answer: <num> or \boxed{<num>}
    for pat in (
        r"(?:Answer|答え|正解|解答)\s*[:：]\s*[^\d\-]*(-?\d+(?:,\d{3})*(?:\.\d+)?)",
        r"\\boxed\{\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)\s*\}",
    ):
        found = re.findall(pat, final_text, flags=re.IGNORECASE)
        if found:
            try:
                pred = float(found[-1].replace(",", ""))
                break
            except ValueError:
                pass

    if pred is None:
        nums = _NUM_RE.findall(final_text)
        if nums:
            try:
                pred = float(nums[-1].replace(",", ""))
            except ValueError:
                pred = None

    correct = pred is not None and abs(pred - gold) <= 1e-4
    return {
        "score": 1.0 if correct else 0.0,
        "correct": correct,
        "predicted": pred,
        "gold": gold,
        "empty_final": len(final_text) == 0,
    }


def _extract_python_code(text: str, prompt: str, entry_point: str) -> str:
    blocks = _CODE_BLOCK_RE.findall(text)
    code = blocks[-1] if blocks else text
    code = code.strip("\n")
    if f"def {entry_point}" in code:
        return code
    # If the model returned only the function body, indent/append it to the prompt
    if not code.startswith((" ", "\t")):
        indented = "\n".join(("    " + line if line.strip() else "") for line in code.splitlines())
    else:
        indented = code
    return f"{prompt}\n{indented}"


def score_humaneval(
    content: str,
    reference: dict[str, Any],
    timeout_seconds: float = 3.0,
) -> dict[str, Any]:
    final_text = strip_thinking(content)
    prompt = str(reference["prompt"])
    test_code = str(reference["test"])
    entry_point = str(reference["entry_point"])

    candidate = _extract_python_code(final_text, prompt, entry_point)

    syntax_ok = True
    try:
        compile(candidate, "<candidate>", "exec")
    except SyntaxError:
        syntax_ok = False

    passed = False
    error_type = ""
    if syntax_ok:
        full_script = f"{candidate}\n\n{test_code}\n\ncheck({entry_point})\n"
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", full_script],
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
            passed = proc.returncode == 0
            if not passed:
                err_lines = [ln for ln in proc.stderr.strip().splitlines() if ln.strip()]
                error_type = err_lines[-1][:120] if err_lines else f"exit_{proc.returncode}"
        except subprocess.TimeoutExpired:
            error_type = "TimeoutExpired"
    else:
        error_type = "SyntaxError"

    return {
        "score": 1.0 if passed else 0.0,
        "passed": passed,
        "syntax_ok": syntax_ok,
        "error": error_type,
        "empty_final": len(final_text) == 0,
    }


def _extract_tool_call_from_response(
    content: str,
    api_tool_calls: list[dict[str, Any]] | None,
) -> tuple[str | None, dict[str, Any] | None, bool]:
    """Return (tool_name, arguments_dict, json_valid)."""
    if not api_tool_calls and content and "<|message|>" in content:
        _, _, parsed_tcs = parse_harmony_raw(content)
        if parsed_tcs:
            api_tool_calls = parsed_tcs

    if api_tool_calls:
        first = api_tool_calls[0]
        fn = first.get("function") if isinstance(first.get("function"), dict) else first
        name = fn.get("name")
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, dict):
            return (str(name) if name else None), raw_args, True
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args)
                return (str(name) if name else None), (parsed if isinstance(parsed, dict) else None), isinstance(parsed, dict)
            except json.JSONDecodeError:
                return (str(name) if name else None), None, False

    final_text = strip_thinking(content)
    blocks = _JSON_BLOCK_RE.findall(final_text)
    candidates = list(blocks)
    if not candidates and "{" in final_text and "}" in final_text:
        s = final_text.find("{")
        e = final_text.rfind("}")
        if e > s:
            candidates.append(final_text[s : e + 1])

    for raw in candidates:
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            if "name" in obj and isinstance(obj.get("arguments"), dict):
                return str(obj["name"]), obj["arguments"], True
            if "tool" in obj and isinstance(obj.get("arguments"), dict):
                return str(obj["tool"]), obj["arguments"], True
            if "function" in obj and isinstance(obj["function"], dict):
                fn = obj["function"]
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        return str(fn.get("name")), None, False
                return str(fn.get("name")), (args if isinstance(args, dict) else None), isinstance(args, dict)
    return None, None, False


def score_tool_call(
    content: str,
    api_tool_calls: list[dict[str, Any]] | None,
    reference: dict[str, Any],
) -> dict[str, Any]:
    should_call = bool(reference.get("should_call", True))
    name, args, json_valid = _extract_tool_call_from_response(content, api_tool_calls)

    if not should_call:
        abstained = name is None and not api_tool_calls
        return {
            "score": 1.0 if abstained else 0.0,
            "should_call": False,
            "abstained": abstained,
            "json_valid": True,
            "name_match": abstained,
            "args_match": abstained,
            "empty_final": len(strip_thinking(content)) == 0 and not api_tool_calls,
        }

    expected_name = str(reference["expected_name"])
    # Handle Harmony `functions.xxx` prefix gracefully
    norm_name = name.split(".")[-1] if name else None
    name_match = norm_name == expected_name

    req_args = list(reference.get("required_args", []))
    expected_vals: dict[str, Any] = dict(reference.get("expected_values", {}))

    args_match = False
    if json_valid and isinstance(args, dict):
        has_req = all(k in args and args[k] is not None and str(args[k]).strip() != "" for k in req_args)
        vals_ok = True
        for k, exp_v in expected_vals.items():
            if k not in args:
                vals_ok = False
                break
            got_v = args[k]
            if isinstance(exp_v, (int, float)):
                try:
                    vals_ok = abs(float(got_v) - float(exp_v)) < 1e-4
                except (TypeError, ValueError):
                    vals_ok = False
            else:
                vals_ok = str(got_v).strip().lower() == str(exp_v).strip().lower()
            if not vals_ok:
                break
        args_match = has_req and vals_ok

    full_ok = json_valid and name_match and args_match
    return {
        "score": 1.0 if full_ok else 0.0,
        "should_call": True,
        "json_valid": json_valid,
        "name_match": name_match,
        "args_match": args_match,
        "predicted_name": name,
        "expected_name": expected_name,
        "empty_final": len(strip_thinking(content)) == 0 and not api_tool_calls,
    }


def _ngram_repetition_ratio(text: str, n: int = 4) -> float:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) < n + 4:
        return 0.0
    grams = [cleaned[i : i + n] for i in range(len(cleaned) - n + 1)]
    counts = Counter(grams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return repeated / max(len(grams), 1)


def _check_script_health(text: str, lang: str) -> bool:
    if lang == "ja":
        return bool(re.search(r"[\u3040-\u309f\u30a0-\u30ff]", text)) and bool(re.search(r"[\u4e00-\u9fff]", text))
    if lang == "zh":
        return bool(re.search(r"[\u4e00-\u9fff]", text))
    if lang == "ko":
        return bool(re.search(r"[\uac00-\ud7af]", text))
    if lang == "ru":
        return bool(re.search(r"[\u0400-\u04ff]", text))
    # Western European languages
    return bool(re.search(r"[A-Za-zÀ-ÿ]{3,}", text))


def score_creative_multilingual(content: str, reference: dict[str, Any]) -> dict[str, Any]:
    final_text = strip_thinking(content)
    lang = str(reference.get("lang", "ja"))
    min_chars = int(reference.get("min_chars", 40))

    has_replacement = "\ufffd" in final_text
    length_ok = len(final_text) >= min_chars
    script_ok = _check_script_health(final_text, lang)
    rep_ratio = _ngram_repetition_ratio(final_text, n=6 if lang in ("ja", "zh", "ko") else 12)
    no_loop = rep_ratio < 0.25

    # Detect unintended English drift during Japanese creative writing
    ascii_ratio = sum(1 for ch in final_text if "a" <= ch.lower() <= "z") / max(len(final_text), 1)
    no_en_drift = (ascii_ratio < 0.20) if reference.get("check_ja_style") else True

    healthy = (not has_replacement) and length_ok and script_ok and no_loop and no_en_drift
    return {
        "score": 1.0 if healthy else 0.0,
        "healthy": healthy,
        "length": len(final_text),
        "length_ok": length_ok,
        "script_ok": script_ok,
        "no_loop": no_loop,
        "repetition_ratio": round(rep_ratio, 4),
        "has_replacement_char": has_replacement,
        "no_en_drift": no_en_drift,
        "empty_final": len(final_text) == 0,
    }
