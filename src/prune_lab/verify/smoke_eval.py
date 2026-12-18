"""Multifaceted generation smoke tests (via OpenAI-compatible vLLM/llama.cpp API or local HF)."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

import torch
import yaml

DEFAULT_SMOKE_PROMPTS: list[dict[str, str]] = [
    {
        "id": "coding_python",
        "category": "coding",
        "prompt": "Write a concise Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` with docstring and edge case handling.",
    },
    {
        "id": "tool_json_ja",
        "category": "agent_tool",
        "prompt": "次の要望をJSON形式のツール呼び出し引数に変換して出力してください。ツール名: `search_flights`, 引数: `origin`, `destination`, `date`。要望: 「来週月曜日の2026-12-21に東京(HND)から札幌(CTS)へ行く便を探して」",
    },
    {
        "id": "creative_ja",
        "category": "creative_ja",
        "prompt": "冬の夜の古い駅舎で、最終電車を待つ主人公の情景を、比喩表現を交えて300文字程度の自然な日本語の小説文体で書いてください。",
    },
    {
        "id": "multilingual_short",
        "category": "multilingual",
        "prompt": "Translate 'The pruned mixture-of-experts model runs smoothly on a single GPU.' into Japanese, Chinese (Simplified), Korean, and German.",
    },
]


def _call_openai_chat(
    api_base: str,
    model_name: str,
    prompt: str,
    max_tokens: int = 256,
) -> str:
    url = api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    content = msg.get("content") or ""
    if reasoning:
        return f"[thinking]\n{reasoning}\n[/thinking]\n{content}"
    return str(content)


def run_smoke_eval(
    model_dir_or_name: str,
    *,
    prompts_path: str | Path | None = None,
    api_base: str | None = None,
    max_new_tokens: int = 192,
    device: str = "cuda",
    dtype: str = "bfloat16",
) -> list[dict[str, Any]]:
    """Run multifaceted smoke prompts against an OpenAI-compatible server or local HF model."""
    if prompts_path:
        with open(prompts_path, encoding="utf-8") as f:
            prompts = yaml.safe_load(f)
    else:
        prompts = DEFAULT_SMOKE_PROMPTS

    results: list[dict[str, Any]] = []

    if api_base:
        for item in prompts:
            text = _call_openai_chat(api_base, model_dir_or_name, item["prompt"], max_tokens=max_new_tokens)
            results.append(
                {
                    "id": item["id"],
                    "category": item.get("category", "general"),
                    "output": text,
                    "has_replacement_char": "\ufffd" in text,
                }
            )
        return results

    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = getattr(torch, dtype, torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(model_dir_or_name)
    model = AutoModelForCausalLM.from_pretrained(model_dir_or_name, torch_dtype=torch_dtype)
    target_dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    model.to(target_dev)
    model.eval()

    for item in prompts:
        msgs = [{"role": "user", "content": item["prompt"]}]
        if getattr(tokenizer, "chat_template", None):
            prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            prompt_str = item["prompt"]
        enc = tokenizer(prompt_str, return_tensors="pt").to(target_dev)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        out_ids = gen[0, enc["input_ids"].shape[1] :]
        text = tokenizer.decode(out_ids, skip_special_tokens=False)
        results.append(
            {
                "id": item["id"],
                "category": item.get("category", "general"),
                "output": text,
                "has_replacement_char": "\ufffd" in text,
            }
        )
    return results
