"""Concurrent OpenAI-compatible API benchmark runner (supports llama-server & vLLM)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from tqdm import tqdm

from prune_lab.config.eval_config import ApiEvalConfig, EvalTaskConfig
from prune_lab.eval.report import build_api_eval_markdown
from prune_lab.eval.scorers import (
    parse_harmony_raw,
    score_creative_multilingual,
    score_humaneval,
    score_math_number,
    score_multiple_choice,
    score_tool_call,
)
from prune_lab.eval.tasks import EvalItem, load_eval_items


def _request_chat_completion(
    *,
    api_base: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    temperature: float,
    timeout_seconds: float,
    api_key: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    reasoning_effort: str | None = None,
    skip_special_tokens: bool | None = None,
    retries: int = 2,
) -> dict[str, Any]:
    url = api_base.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
        payload["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}
    if skip_special_tokens is not None:
        payload["skip_special_tokens"] = skip_special_tokens

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            elapsed = time.perf_counter() - t0
            msg = body["choices"][0]["message"]
            raw_content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            tool_calls = msg.get("tool_calls")
            if raw_content and "<|message|>" in raw_content:
                h_final, h_reason, h_tcs = parse_harmony_raw(raw_content)
                content = h_final
                if not reasoning and h_reason:
                    reasoning = h_reason
                if not tool_calls and h_tcs:
                    tool_calls = h_tcs
            else:
                content = raw_content
            return {
                "content": content,
                "reasoning": reasoning,
                "tool_calls": tool_calls,
                "finish_reason": body["choices"][0].get("finish_reason"),
                "usage": body.get("usage", {}),
                "latency_s": round(elapsed, 3),
                "error": None,
            }
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError) as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
    return {
        "content": "",
        "reasoning": "",
        "tool_calls": None,
        "finish_reason": "error",
        "usage": {},
        "latency_s": 0.0,
        "error": f"{type(last_err).__name__}: {last_err}",
    }


def _score_item(item: EvalItem, resp: dict[str, Any], code_exec_timeout: float) -> dict[str, Any]:
    content = str(resp.get("content") or "")
    if item.task_name in ("jcommonsenseqa", "mmmlu_ja"):
        return score_multiple_choice(content, item.reference)
    if item.task_name == "mgsm_ja":
        return score_math_number(content, item.reference)
    if item.task_name == "humaneval":
        return score_humaneval(content, item.reference, timeout_seconds=code_exec_timeout)
    if item.task_name == "tool_call_light":
        return score_tool_call(content, resp.get("tool_calls"), item.reference)
    if item.task_name == "creative_multilingual_light":
        return score_creative_multilingual(content, item.reference)
    raise ValueError(f"Unsupported task: {item.task_name}")


def _aggregate_task(task_name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(len(rows), 1)
    scores = [float(r["scoring"]["score"]) for r in rows]
    empty_finals = sum(1 for r in rows if r["scoring"].get("empty_final"))
    api_errors = sum(1 for r in rows if r["response"].get("error"))
    latencies = [float(r["response"].get("latency_s", 0.0)) for r in rows]

    summary: dict[str, Any] = {
        "count": len(rows),
        "score": round(sum(scores) / n, 4),
        "empty_final_rate": round(empty_finals / n, 4),
        "api_error_count": api_errors,
        "mean_latency_s": round(sum(latencies) / n, 3),
    }

    if task_name == "humaneval":
        summary["pass_at_1"] = summary["score"]
        summary["syntax_ok_rate"] = round(sum(1 for r in rows if r["scoring"].get("syntax_ok")) / n, 4)
    elif task_name == "tool_call_light":
        summary["json_valid_rate"] = round(sum(1 for r in rows if r["scoring"].get("json_valid")) / n, 4)
        summary["name_match_rate"] = round(sum(1 for r in rows if r["scoring"].get("name_match")) / n, 4)
        summary["args_match_rate"] = round(sum(1 for r in rows if r["scoring"].get("args_match")) / n, 4)
    elif task_name == "creative_multilingual_light":
        summary["replacement_char_count"] = sum(
            1 for r in rows if r["scoring"].get("has_replacement_char")
        )
        summary["no_loop_rate"] = round(sum(1 for r in rows if r["scoring"].get("no_loop")) / n, 4)
        summary["script_ok_rate"] = round(sum(1 for r in rows if r["scoring"].get("script_ok")) / n, 4)
        summary["mean_repetition_ratio"] = round(
            sum(float(r["scoring"].get("repetition_ratio", 0.0)) for r in rows) / n, 4
        )
    return summary


def run_api_eval(
    config: ApiEvalConfig,
    *,
    task_items_override: dict[str, list[EvalItem]] | None = None,
) -> dict[str, Any]:
    """Run all enabled lightweight benchmark tasks against an OpenAI-compatible server."""
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config.to_yaml(out_dir / "eval_config.snapshot.yaml")

    all_records: list[dict[str, Any]] = []
    task_summaries: dict[str, dict[str, Any]] = {}

    enabled_tasks: list[EvalTaskConfig] = [t for t in config.tasks if t.enabled]
    for tcfg in enabled_tasks:
        items = (
            task_items_override[tcfg.name]
            if (task_items_override and tcfg.name in task_items_override)
            else load_eval_items(tcfg)
        )
        task_rows: list[dict[str, Any]] = []

        def _eval_one(it: EvalItem, max_toks: int = tcfg.max_tokens) -> dict[str, Any]:
            resp = _request_chat_completion(
                api_base=config.api_base,
                model=config.model,
                messages=it.messages,
                max_tokens=max_toks,
                temperature=config.temperature,
                timeout_seconds=config.timeout_seconds,
                api_key=config.api_key,
                tools=it.tools,
                reasoning_effort=config.reasoning_effort,
                skip_special_tokens=config.skip_special_tokens,
            )
            sc = _score_item(it, resp, code_exec_timeout=config.code_exec_timeout)
            return {
                "task": it.task_name,
                "item_id": it.item_id,
                "messages": it.messages,
                "reference": it.reference,
                "response": resp,
                "scoring": sc,
            }

        with ThreadPoolExecutor(max_workers=config.concurrency) as pool:
            futures = [pool.submit(_eval_one, it) for it in items]
            for fut in tqdm(as_completed(futures), total=len(futures), desc=f"Eval [{tcfg.name}]", unit="q"):
                task_rows.append(fut.result())

        # Deterministic ordering by item_id
        task_rows.sort(key=lambda r: r["item_id"])
        task_summaries[tcfg.name] = _aggregate_task(tcfg.name, task_rows)
        all_records.extend(task_rows)

    macro_scores = [v["score"] for v in task_summaries.values()]
    result: dict[str, Any] = {
        "mode": "api",
        "api_base": config.api_base,
        "model": config.model,
        "macro_average": round(sum(macro_scores) / max(len(macro_scores), 1), 4),
        "tasks": task_summaries,
    }

    with open(out_dir / "eval_results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    with open(out_dir / "eval_outputs.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(rec, ensure_ascii=False) + "\n" for rec in all_records)

    report_md = build_api_eval_markdown(result, sample_records=all_records)
    (out_dir / "eval_report.md").write_text(report_md, encoding="utf-8")
    return result
