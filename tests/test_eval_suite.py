"""Tests for Tier 1 (streaming PPL/KL) and Tier 2 (scorers, mock OpenAI API runner, compare CLI)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch
from typer.testing import CliRunner

from prune_lab.cli.main import app
from prune_lab.config.eval_config import ApiEvalConfig, EvalTaskConfig
from prune_lab.config.prune_config import ExecutionConfig, PruneRunConfig, PruningConfig
from prune_lab.engine.runner import run_pruning
from prune_lab.eval.api_runner import run_api_eval
from prune_lab.eval.ppl_kl import build_teacher_cache, evaluate_ppl_kl
from prune_lab.eval.scorers import (
    score_creative_multilingual,
    score_humaneval,
    score_math_number,
    score_multiple_choice,
    score_tool_call,
)
from prune_lab.eval.tasks import EvalItem, load_eval_items
from tests.test_qwen3_moe_e2e import _make_calibration_parquet, _make_mini_qwen3_moe_checkpoint


def test_scorers_mc_and_math() -> None:
    mc_ok = score_multiple_choice(
        "<think>考えてみよう。Bが正しい。</think>\n答え: B",
        {"answer_letter": "B", "valid_letters": ["A", "B", "C", "D", "E"]},
    )
    assert mc_ok["correct"] is True
    assert mc_ok["score"] == 1.0

    mc_ng = score_multiple_choice("Answer: C", {"answer_letter": "A", "valid_letters": ["A", "B", "C", "D"]})
    assert mc_ng["correct"] is False

    math_ok = score_math_number("途中式: 1000 + 234 = 1234\nAnswer: 1,234", {"answer_number": 1234.0})
    assert math_ok["correct"] is True

    math_boxed = score_math_number("したがって \\boxed{42} です。", {"answer_number": 42.0})
    assert math_boxed["correct"] is True


def test_scorer_humaneval_execution_and_timeout() -> None:
    ref = {
        "prompt": "def add_two(a: int, b: int) -> int:\n    \"\"\"Return a + b.\"\"\"\n",
        "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n",
        "entry_point": "add_two",
    }
    ok = score_humaneval("```python\ndef add_two(a: int, b: int) -> int:\n    return a + b\n```", ref)
    assert ok["passed"] is True
    assert ok["syntax_ok"] is True

    wrong = score_humaneval("```python\ndef add_two(a: int, b: int) -> int:\n    return a - b\n```", ref)
    assert wrong["passed"] is False
    assert wrong["syntax_ok"] is True

    bad_syn = score_humaneval("```python\ndef add_two(a, b)\n    return a + b\n```", ref)
    assert bad_syn["syntax_ok"] is False
    assert bad_syn["passed"] is False

    inf_loop = score_humaneval(
        "```python\ndef add_two(a: int, b: int) -> int:\n    while True:\n        pass\n```",
        ref,
        timeout_seconds=0.5,
    )
    assert inf_loop["passed"] is False
    assert inf_loop["error"] == "TimeoutExpired"


def test_scorer_tool_call_and_creative_multilingual() -> None:
    ref = {
        "should_call": True,
        "expected_name": "search_flights",
        "required_args": ["origin", "destination", "date"],
        "expected_values": {"origin": "HND", "destination": "CTS", "date": "2026-12-21"},
    }
    # Native API tool_calls with Harmony `functions.` prefix
    tc_ok = score_tool_call(
        "",
        [
            {
                "function": {
                    "name": "functions.search_flights",
                    "arguments": json.dumps({"origin": "HND", "destination": "CTS", "date": "2026-12-21"}),
                }
            }
        ],
        ref,
    )
    assert tc_ok["score"] == 1.0
    assert tc_ok["empty_final"] is False

    # Abstention test
    abstain_ok = score_tool_call("日本の首都は東京です。", None, {"should_call": False})
    assert abstain_ok["score"] == 1.0

    # Creative Japanese healthy text
    ja_text = (
        "冬の夜風が古い木造駅舎の戸を小さく叩く。改札の蛍光灯は淡い琥珀色に滲み、"
        "最終電車を待つホームの端には白い息が静かに溶けていった。遠くの踏切が鳴り始めると、"
        "レールの軋みが冬の静寂をゆっくりと切り裂いて近づいてくる。"
        "鞄の持ち手を握り直した指先に、どこか懐かしい温もりが残っていた。"
    )
    cr_ok = score_creative_multilingual(ja_text, {"lang": "ja", "min_chars": 100, "check_ja_style": True})
    assert cr_ok["healthy"] is True

    # Loop collapse detection
    loop_bad = score_creative_multilingual("雪が降る夜だ。" * 30, {"lang": "ja", "min_chars": 50})
    assert loop_bad["no_loop"] is False
    assert loop_bad["healthy"] is False

    # UTF-8 replacement char detection
    utf8_bad = score_creative_multilingual("今天秋天的公园很美\ufffd" * 5, {"lang": "zh", "min_chars": 20})
    assert utf8_bad["has_replacement_char"] is True
    assert utf8_bad["healthy"] is False


def test_tier1_streaming_ppl_and_kl_on_synthetic_qwen3_moe(tmp_path: Path) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    orig_dir = _make_mini_qwen3_moe_checkpoint(tmp_path / "orig_eval")
    eval_parquet = _make_calibration_parquet(tmp_path / "eval_heldout.parquet", num_samples=8, seed=99)

    # Prune 50% so KL > 0 is measurable
    run_res = run_pruning(
        PruneRunConfig(
            model_id=str(orig_dir),
            calibration_data=str(eval_parquet),
            output_dir=str(tmp_path / "pruned_50"),
            execution=ExecutionConfig(mode="sequential", dtype="float32", device=device, batch_size=4),
            pruning=PruningConfig(target_prune_ratio=0.50),
        )
    )

    cache_path = tmp_path / "teacher_cache.npz"
    build_teacher_cache(
        orig_model_id=orig_dir,
        eval_data_path=eval_parquet,
        cache_path=cache_path,
        top_k=32,
        batch_size=4,
        device_str=device,
        dtype_str="float32",
    )
    assert cache_path.exists()

    # Self-check: orig vs orig must have KL ~ 0 and top1_match == 1.0
    self_res = evaluate_ppl_kl(
        pruned_model_id=orig_dir,
        eval_data_path=eval_parquet,
        teacher_cache_path=cache_path,
        top_k=32,
        batch_size=4,
        device_str=device,
        dtype_str="float32",
    )
    assert self_res["overall"]["kl_div"] < 1e-4
    assert abs(self_res["overall"]["delta_ppl"]) < 1e-3
    assert self_res["overall"]["top1_match"] == 1.0

    # Pruned vs orig: must compute per-category & per-language PPL and positive KL
    pruned_res = evaluate_ppl_kl(
        pruned_model_id=run_res["model_dir"],
        eval_data_path=eval_parquet,
        teacher_cache_path=cache_path,
        output_json_path=tmp_path / "eval_ppl_50.json",
        top_k=32,
        batch_size=4,
        device_str=device,
        dtype_str="float32",
    )
    assert pruned_res["overall"]["kl_div"] > 0.0
    assert "coding" in pruned_res["by_category"]
    assert "ja" in pruned_res["by_language"]


def test_tier2_api_runner_and_compare_cli(tmp_path: Path) -> None:
    class _MockOpenAIHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            tools = body.get("tools")
            user_msg = body["messages"][-1]["content"]

            if tools and "羽田(HND)" in user_msg:
                msg: dict[str, object] = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "search_flights",
                                "arguments": json.dumps(
                                    {"origin": "HND", "destination": "CTS", "date": "2026-12-21", "passengers": 2}
                                ),
                            },
                        }
                    ],
                }
            elif "冬の夜" in user_msg:
                msg = {
                    "role": "assistant",
                    "content": (
                        "冬の夜の古い木造駅舎には、遠くの踏切の音が微かに響いていた。"
                        "待合室のストーブは小さく赤く燃え、窓ガラスに張り付いた霜が淡い光を返している。"
                        "最終電車の前照灯が闇を切り裂いて近づくたび、ホームに立つ影が少しずつ長く伸びていった。"
                        "白い息をひとつ吐き出し、主人公は静かに切符を握りしめた。"
                        "冷え切った空気の向こうから、ゆっくりと車輪の響きが近づいてくるのを感じていた。"
                    ),
                }
            else:
                msg = {"role": "assistant", "content": "Answer: A"}

            resp = json.dumps({"choices": [{"message": msg, "finish_reason": "stop"}], "usage": {}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    server = HTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base_out = tmp_path / "eval_base"
        cand_out = tmp_path / "eval_cand"
        tc_items = load_eval_items(EvalTaskConfig(name="tool_call_light", limit=1))
        cr_items = load_eval_items(EvalTaskConfig(name="creative_multilingual_light", limit=1))
        mc_items = [
            EvalItem(
                task_name="jcommonsenseqa",
                item_id="q1",
                messages=[{"role": "user", "content": "Test question"}],
                reference={"answer_letter": "A", "valid_letters": ["A", "B", "C", "D", "E"]},
            )
        ]

        cfg = ApiEvalConfig(
            api_base=f"http://127.0.0.1:{port}/v1",
            model="mock-model",
            concurrency=2,
            output_dir=str(base_out),
            tasks=[
                EvalTaskConfig(name="jcommonsenseqa", limit=1),
                EvalTaskConfig(name="tool_call_light", limit=1),
                EvalTaskConfig(name="creative_multilingual_light", limit=1),
            ],
        )
        res = run_api_eval(
            cfg,
            task_items_override={
                "jcommonsenseqa": mc_items,
                "tool_call_light": tc_items,
                "creative_multilingual_light": cr_items,
            },
        )
        assert res["macro_average"] == 1.0
        assert (base_out / "eval_report.md").exists()
        assert (base_out / "eval_outputs.jsonl").exists()

        # Run second copy and test `prune-lab eval --mode compare` CLI
        cfg.output_dir = str(cand_out)
        run_api_eval(
            cfg,
            task_items_override={
                "jcommonsenseqa": mc_items,
                "tool_call_light": tc_items,
                "creative_multilingual_light": cr_items,
            },
        )

        runner = CliRunner()
        cmp_res = runner.invoke(
            app,
            [
                "eval",
                "--mode",
                "compare",
                "--base",
                str(base_out / "eval_results.json"),
                "--candidate",
                str(cand_out / "eval_results.json"),
            ],
        )
        assert cmp_res.exit_code == 0, cmp_res.output
        assert "Benchmark Comparison" in cmp_res.output
    finally:
        server.shutdown()
        server.server_close()
