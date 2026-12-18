"""Lightweight Tier 2 benchmark task loaders (HF datasets + built-in tool/creative/multilingual sets)."""

from __future__ import annotations

import os
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from prune_lab.config.eval_config import EvalTaskConfig


@dataclass
class EvalItem:
    task_name: str
    item_id: str
    messages: list[dict[str, Any]]
    reference: dict[str, Any]
    tools: list[dict[str, Any]] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _built_in_tool_call_items() -> list[EvalItem]:
    """16 Japanese/English tool-calling tests (single-turn, multi-turn, typed args, and abstention)."""
    weather_tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather forecast for a city and date.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "date": {"type": "string", "description": "YYYY-MM-DD"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city", "date"],
            },
        },
    }
    flight_tool = {
        "type": "function",
        "function": {
            "name": "search_flights",
            "description": "Search available flights between two airport codes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string", "description": "IATA code e.g. HND"},
                    "destination": {"type": "string", "description": "IATA code e.g. CTS"},
                    "date": {"type": "string", "description": "YYYY-MM-DD"},
                    "passengers": {"type": "integer"},
                },
                "required": ["origin", "destination", "date"],
            },
        },
    }
    sql_tool = {
        "type": "function",
        "function": {
            "name": "run_sql_query",
            "description": "Execute a read-only SQL SELECT query against the analytics database.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    }
    calendar_tool = {
        "type": "function",
        "function": {
            "name": "create_calendar_event",
            "description": "Schedule a calendar event.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "start_time": {"type": "string", "description": "ISO 8601 datetime"},
                    "duration_minutes": {"type": "integer"},
                    "attendees": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["title", "start_time", "duration_minutes"],
            },
        },
    }
    translate_tool = {
        "type": "function",
        "function": {
            "name": "translate_text",
            "description": "Translate text to a target ISO-639-1 language code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "target_lang": {"type": "string"},
                },
                "required": ["text", "target_lang"],
            },
        },
    }
    stock_tool = {
        "type": "function",
        "function": {
            "name": "get_stock_price",
            "description": "Fetch latest stock quote by ticker symbol.",
            "parameters": {
                "type": "object",
                "properties": {"ticker": {"type": "string"}},
                "required": ["ticker"],
            },
        },
    }
    issue_tool = {
        "type": "function",
        "function": {
            "name": "create_github_issue",
            "description": "Open a GitHub issue in a repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "repo": {"type": "string"},
                    "title": {"type": "string"},
                    "body": {"type": "string"},
                    "labels": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["repo", "title"],
            },
        },
    }
    convert_tool = {
        "type": "function",
        "function": {
            "name": "convert_currency",
            "description": "Convert an amount from one currency code to another.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number"},
                    "from_currency": {"type": "string"},
                    "to_currency": {"type": "string"},
                },
                "required": ["amount", "from_currency", "to_currency"],
            },
        },
    }

    cases: list[tuple[str, list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]] = [
        (
            "tc_01_flight_ja",
            [{"role": "user", "content": "2026-12-21に羽田(HND)から新千歳(CTS)へ2名で行く航空券を検索してください。"}],
            [flight_tool, weather_tool],
            {"should_call": True, "expected_name": "search_flights", "required_args": ["origin", "destination", "date"], "expected_values": {"origin": "HND", "destination": "CTS", "date": "2026-12-21"}},
        ),
        (
            "tc_02_weather_ja",
            [{"role": "user", "content": "2026-12-25の札幌の天気を摂氏で調べてください。"}],
            [weather_tool, stock_tool],
            {"should_call": True, "expected_name": "get_weather", "required_args": ["city", "date"], "expected_values": {"date": "2026-12-25"}},
        ),
        (
            "tc_03_calendar_ja",
            [{"role": "user", "content": "2026-12-22T10:00:00+09:00から45分間、「MoE枝刈りレビュー」という予定を作成してください。"}],
            [calendar_tool, weather_tool],
            {"should_call": True, "expected_name": "create_calendar_event", "required_args": ["title", "start_time", "duration_minutes"], "expected_values": {"duration_minutes": 45}},
        ),
        (
            "tc_04_currency_ja",
            [{"role": "user", "content": "1500 USDをJPYに換算してください。"}],
            [convert_tool, stock_tool],
            {"should_call": True, "expected_name": "convert_currency", "required_args": ["amount", "from_currency", "to_currency"], "expected_values": {"from_currency": "USD", "to_currency": "JPY"}},
        ),
        (
            "tc_05_github_ja",
            [{"role": "user", "content": "リポジトリ `acme/prune-lab` にタイトル「OOM on layer 31」でGitHub Issueを作成してください。ラベルは bug を付けてください。"}],
            [issue_tool, sql_tool],
            {"should_call": True, "expected_name": "create_github_issue", "required_args": ["repo", "title"], "expected_values": {"repo": "acme/prune-lab"}},
        ),
        (
            "tc_06_sql_ja",
            [{"role": "user", "content": "usersテーブルから上位10件を取得するSQLを実行してください。"}],
            [sql_tool, issue_tool],
            {"should_call": True, "expected_name": "run_sql_query", "required_args": ["query"], "expected_values": {}},
        ),
        (
            "tc_07_stock_en",
            [{"role": "user", "content": "Check the latest stock price for NVDA."}],
            [stock_tool, weather_tool],
            {"should_call": True, "expected_name": "get_stock_price", "required_args": ["ticker"], "expected_values": {"ticker": "NVDA"}},
        ),
        (
            "tc_08_flight_en",
            [{"role": "user", "content": "Find flights from SFO to NRT on 2027-01-10 for 1 passenger."}],
            [flight_tool, calendar_tool],
            {"should_call": True, "expected_name": "search_flights", "required_args": ["origin", "destination", "date"], "expected_values": {"origin": "SFO", "destination": "NRT", "date": "2027-01-10"}},
        ),
        (
            "tc_09_weather_en",
            [{"role": "user", "content": "What is the forecast for Tokyo on 2026-12-31 in celsius?"}],
            [weather_tool, convert_tool],
            {"should_call": True, "expected_name": "get_weather", "required_args": ["city", "date"], "expected_values": {"date": "2026-12-31", "unit": "celsius"}},
        ),
        (
            "tc_10_translate_en",
            [{"role": "user", "content": "Use the translation tool to translate 'Good morning' into German (de)."}],
            [translate_tool, weather_tool],
            {"should_call": True, "expected_name": "translate_text", "required_args": ["text", "target_lang"], "expected_values": {"target_lang": "de"}},
        ),
        (
            "tc_11_calendar_en",
            [{"role": "user", "content": "Schedule a 30-minute meeting titled 'Sprint Sync' starting at 2026-12-23T14:00:00Z."}],
            [calendar_tool, issue_tool],
            {"should_call": True, "expected_name": "create_calendar_event", "required_args": ["title", "start_time", "duration_minutes"], "expected_values": {"duration_minutes": 30}},
        ),
        (
            "tc_12_currency_en",
            [{"role": "user", "content": "Convert 250 EUR to GBP."}],
            [convert_tool, flight_tool],
            {"should_call": True, "expected_name": "convert_currency", "required_args": ["amount", "from_currency", "to_currency"], "expected_values": {"from_currency": "EUR", "to_currency": "GBP"}},
        ),
        (
            "tc_13_multiturn_ja",
            [
                {"role": "user", "content": "大阪の天気を調べたいです。"},
                {"role": "assistant", "content": "いつの日付の天気を調べましょうか？"},
                {"role": "user", "content": "2026-12-24でお願いします。"},
            ],
            [weather_tool, flight_tool],
            {"should_call": True, "expected_name": "get_weather", "required_args": ["city", "date"], "expected_values": {"date": "2026-12-24"}},
        ),
        (
            "tc_14_multiturn_en",
            [
                {"role": "user", "content": "I want to open an issue on org/repo."},
                {"role": "assistant", "content": "What title should I use for the issue?"},
                {"role": "user", "content": "Use the title 'Fix tokenizer offset bug'."},
            ],
            [issue_tool, sql_tool],
            {"should_call": True, "expected_name": "create_github_issue", "required_args": ["repo", "title"], "expected_values": {"repo": "org/repo"}},
        ),
        (
            "tc_15_abstain_ja",
            [{"role": "user", "content": "日本の首都はどこですか？ツールを使わず直接答えてください。"}],
            [weather_tool, stock_tool],
            {"should_call": False},
        ),
        (
            "tc_16_abstain_en",
            [{"role": "user", "content": "What is 12 multiplied by 12? Answer directly without calling any tool."}],
            [convert_tool, flight_tool],
            {"should_call": False},
        ),
    ]

    return [
        EvalItem(task_name="tool_call_light", item_id=cid, messages=msgs, tools=tools, reference=ref)
        for cid, msgs, tools, ref in cases
    ]


def _built_in_creative_multilingual_items() -> list[EvalItem]:
    """12 prompts covering Japanese creative writing styles + 6 secondary languages."""
    cases: list[tuple[str, str, dict[str, Any]]] = [
        (
            "cr_01_ja_novel_winter",
            "冬の夜の古い木造駅舎で、最終電車を待つ主人公の情景を、比喩表現を交えて300〜450文字程度の自然な日本語の小説文体で書いてください。",
            {"lang": "ja", "min_chars": 150, "check_ja_style": True},
        ),
        (
            "cr_02_ja_psychology",
            "長年疎遠だった兄から届いた一通の手紙を開ける直前の、主人公の複雑な心理描写を300文字程度の小説の一節として書いてください。",
            {"lang": "ja", "min_chars": 150, "check_ja_style": True},
        ),
        (
            "cr_03_ja_dialogue",
            "雨宿りをしている喫茶店で、冷静な探偵と少しおっちょこちょいな助手が謎の手がかりについて会話する場面を、会話文を中心に350文字程度で書いてください。",
            {"lang": "ja", "min_chars": 150, "check_ja_style": True},
        ),
        (
            "cr_04_ja_scifi",
            "海面下に沈んだ旧東京の図書館を探索するダイバーの視点で、幻想的な短編の冒頭を300文字程度で描写してください。",
            {"lang": "ja", "min_chars": 150, "check_ja_style": True},
        ),
        (
            "cr_05_ja_essay",
            "「深夜のコンビニエンスストアの静けさ」をテーマに、穏やかな語り口のエッセイを300文字程度で書いてください。",
            {"lang": "ja", "min_chars": 150, "check_ja_style": True},
        ),
        (
            "cr_06_ja_historical",
            "江戸時代の冬の朝、雪の積もる長屋で豆腐売りの声が響く情景を、時代小説風の文体で300文字程度で書いてください。",
            {"lang": "ja", "min_chars": 150, "check_ja_style": True},
        ),
        (
            "ml_07_zh",
            "请用自然流畅的简体中文写一段约100字的小短文，描述在秋天的公园里散步的感受。",
            {"lang": "zh", "min_chars": 40},
        ),
        (
            "ml_08_ko",
            "비 오는 날 카페 창가에 앉아 따뜻한 커피를 마시는 기분을 자연스러운 한국어로 3~4문장 작성해 주세요.",
            {"lang": "ko", "min_chars": 40},
        ),
        (
            "ml_09_de",
            "Schreiben Sie einen kurzen, natürlichen Absatz auf Deutsch (3–4 Sätze) über einen ruhigen Morgen in den Bergen.",
            {"lang": "de", "min_chars": 60},
        ),
        (
            "ml_10_fr",
            "Écrivez un court paragraphe naturel en français (3 à 4 phrases) décrivant une promenade le long de la Seine au coucher du soleil.",
            {"lang": "fr", "min_chars": 60},
        ),
        (
            "ml_11_es",
            "Escribe un párrafo breve y natural en español (3 a 4 frases) sobre la importancia de leer libros en papel.",
            {"lang": "es", "min_chars": 60},
        ),
        (
            "ml_12_ru",
            "Напишите короткий естественный абзац на русском языке (3–4 предложения) о зимнем вечере в тихом городе.",
            {"lang": "ru", "min_chars": 50},
        ),
    ]
    return [
        EvalItem(
            task_name="creative_multilingual_light",
            item_id=cid,
            messages=[{"role": "user", "content": prompt}],
            reference=ref,
        )
        for cid, prompt, ref in cases
    ]


def load_eval_items(task_cfg: EvalTaskConfig) -> list[EvalItem]:
    """Load deterministic lightweight benchmark items for a given task."""
    name = task_cfg.name
    limit = task_cfg.limit
    seed = task_cfg.seed
    rng = random.Random(seed)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    if name == "tool_call_light":
        return _built_in_tool_call_items()[:limit]

    if name == "creative_multilingual_light":
        return _built_in_creative_multilingual_items()[:limit]

    from datasets import load_dataset

    if name == "jcommonsenseqa":
        ds = load_dataset("sbintuitions/JCommonsenseQA", split="validation", token=token)
        indices = list(range(len(ds)))
        rng.shuffle(indices)
        letters = ["A", "B", "C", "D", "E"]
        items: list[EvalItem] = []
        for idx in indices[:limit]:
            row = ds[idx]
            choices = "\n".join(f"{letters[i]}. {row[f'choice{i}']}" for i in range(5))
            prompt = (
                f"次の質問に最も適切な選択肢を1つ選び、最終行に `Answer: A` のように記号のみを答えてください。\n\n"
                f"質問: {row['question']}\n{choices}"
            )
            gold = letters[int(row["label"])]
            items.append(
                EvalItem(
                    task_name=name,
                    item_id=f"jcsqa_{row.get('q_id', idx)}",
                    messages=[{"role": "user", "content": prompt}],
                    reference={"answer_letter": gold, "valid_letters": letters},
                )
            )
        return items

    if name == "mmmlu_ja":
        ds = load_dataset("openai/MMMLU", "JA_JP", split="test", token=token)
        # Stratified round-robin sampling across subjects for broad coverage in small limits
        by_subj: dict[str, list[int]] = defaultdict(list)
        for i, subj in enumerate(ds["Subject"]):
            by_subj[str(subj)].append(i)
        for idxs in by_subj.values():
            rng.shuffle(idxs)
        subjs = sorted(by_subj.keys())
        rng.shuffle(subjs)

        selected: list[int] = []
        cursors = {s: 0 for s in subjs}
        while len(selected) < limit:
            progressed = False
            for s in subjs:
                c = cursors[s]
                if c < len(by_subj[s]):
                    selected.append(by_subj[s][c])
                    cursors[s] = c + 1
                    progressed = True
                    if len(selected) >= limit:
                        break
            if not progressed:
                break

        items = []
        for idx in selected:
            row = ds[idx]
            prompt = (
                f"次の問題（分野: {row['Subject']}）の正解を選び、最終行に `Answer: A` のように記号のみを答えてください。\n\n"
                f"{row['Question']}\n"
                f"A. {row['A']}\nB. {row['B']}\nC. {row['C']}\nD. {row['D']}"
            )
            items.append(
                EvalItem(
                    task_name=name,
                    item_id=f"mmmlu_ja_{idx}",
                    messages=[{"role": "user", "content": prompt}],
                    reference={"answer_letter": str(row["Answer"]).strip().upper(), "valid_letters": ["A", "B", "C", "D"]},
                    metadata={"subject": str(row["Subject"])},
                )
            )
        return items

    if name == "mgsm_ja":
        ds = load_dataset("juletxara/mgsm", "ja", split="test", token=token)
        indices = list(range(len(ds)))
        rng.shuffle(indices)
        items = []
        for idx in indices[:limit]:
            row = ds[idx]
            prompt = (
                f"次の算数の問題をステップごとに考えて解き、最終行に `Answer: <数値>` の形式で最終的な数値のみを答えてください。\n\n"
                f"問題: {row['question']}"
            )
            items.append(
                EvalItem(
                    task_name=name,
                    item_id=f"mgsm_ja_{idx}",
                    messages=[{"role": "user", "content": prompt}],
                    reference={"answer_number": float(row["answer_number"])},
                )
            )
        return items

    if name == "humaneval":
        ds = load_dataset("openai/openai_humaneval", split="test", token=token)
        indices = list(range(len(ds)))
        rng.shuffle(indices)
        items = []
        for idx in indices[:limit]:
            row = ds[idx]
            prompt = (
                "Complete the following Python function. Return the complete, runnable Python code inside a ```python``` code block.\n\n"
                f"```python\n{row['prompt']}\n```"
            )
            items.append(
                EvalItem(
                    task_name=name,
                    item_id=str(row["task_id"]),
                    messages=[{"role": "user", "content": prompt}],
                    reference={
                        "prompt": str(row["prompt"]),
                        "test": str(row["test"]),
                        "entry_point": str(row["entry_point"]),
                    },
                )
            )
        return items

    raise ValueError(f"Unknown eval task: {name}")
