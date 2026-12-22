"""Tests for calibration data loaders, Harmony/<think> masking, and Parquet dataset batching."""

from __future__ import annotations

import json
from pathlib import Path

from prune_lab.config.data_config import DataPrepConfig, DataSourceConfig
from prune_lab.data.dataset import CalibrationDataset, prepare_calibration_dataset
from prune_lab.data.loaders import normalize_row
from prune_lab.data.rendering import render_record


class _WhitespaceTokenizer:
    """Minimal deterministic tokenizer for testing Harmony & fallback masking without network."""

    is_fast = False
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0
    all_special_ids: tuple[int, ...] = (0, 1, 2)
    chat_template = None

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {"<pad>": 0, "<bos>": 1, "<eos>": 2}
        self._inv: dict[int, str] = {0: "<pad>", 1: "<bos>", 2: "<eos>"}

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        truncation: bool = False,
        max_length: int | None = None,
    ) -> list[int]:
        ids: list[int] = [1] if add_special_tokens else []
        for tok in text.split():
            if tok not in self._vocab:
                tid = len(self._vocab)
                self._vocab[tok] = tid
                self._inv[tid] = tok
            ids.append(self._vocab[tok])
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        toks = [self._inv.get(i, "?") for i in ids if not (skip_special_tokens and i in self.all_special_ids)]
        return " ".join(toks)


def test_harmony_assistant_mask_includes_analysis_and_final_only() -> None:
    tok = _WhitespaceTokenizer()
    harmony_text = (
        "<|start|>system<|message|>You are helpful.<|end|>"
        "<|start|>user<|message|>What is 2+2?<|end|>"
        "<|start|>assistant<|channel|>analysis<|message|>step one add two and two<|end|>"
        "<|start|>assistant<|channel|>final<|message|>The answer is 4.<|return|>"
    )
    src = DataSourceConfig(name="h", local_path="dummy.jsonl", format="chat", target_tokens=100)
    rec = normalize_row({"text": harmony_text}, src)
    assert rec is not None
    assert rec.preformatted_harmony is True

    ids, mask = render_record(tok, rec, max_seq_len=256)
    included_tokens = [tok.decode([tid]) for tid, m in zip(ids, mask) if m == 1]
    excluded_tokens = [tok.decode([tid]) for tid, m in zip(ids, mask) if m == 0]

    assert "step" in included_tokens
    assert "answer" in included_tokens
    assert "4." in included_tokens
    assert "helpful." not in included_tokens
    assert "2+2?" not in included_tokens
    assert any("system" in t for t in excluded_tokens)


def test_inline_think_split_and_local_prepare_data(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "sample.jsonl"
    rows = [
        {
            "messages": [
                {"role": "user", "content": "Explain quicksort briefly."},
                {
                    "role": "assistant",
                    "content": "<think>Pick pivot and partition array recursively.</think>\nQuicksort uses divide and conquer.",
                },
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "Write a short haiku about winter snow."},
                {"role": "assistant", "content": "Cold silent white snow falls softly across dark pines."},
            ]
        },
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    raw_jsonl = tmp_path / "wiki.jsonl"
    raw_jsonl.write_text(
        json.dumps({"text": "Wikipedia multilingual knowledge article about mixture of experts models."}) + "\n",
        encoding="utf-8",
    )

    out_parquet = tmp_path / "calib.parquet"
    cfg = DataPrepConfig(
        model_id="dummy",
        output_path=str(out_parquet),
        max_seq_len=128,
        min_seq_len=4,
        sources=[
            DataSourceConfig(
                name="chat_src",
                local_path=str(jsonl_path),
                format="chat",
                category="coding",
                language="en",
                target_tokens=500,
            ),
            DataSourceConfig(
                name="wiki_src",
                local_path=str(raw_jsonl),
                format="raw_text",
                category="multilingual",
                language="en",
                target_tokens=500,
            ),
        ],
    )

    tok = _WhitespaceTokenizer()
    summary = prepare_calibration_dataset(cfg, tokenizer=tok)
    assert summary["num_samples"] == 3
    assert out_parquet.exists()
    assert out_parquet.with_suffix(".summary.json").exists()
    assert out_parquet.with_suffix(".mask_preview.txt").exists()

    ds = CalibrationDataset(out_parquet)
    assert len(ds) == 3
    batches = list(ds.iter_batches(batch_size=2))
    assert len(batches) == 2
    assert sum(len(b.sample_indices) for b in batches) == 3

    strat = ds.sample_stratified_indices(max_tokens=15, seed=42)
    assert len(strat) >= 1


def test_harmony_control_tokens_and_drop_policy(tmp_path: Path) -> None:
    tok = _WhitespaceTokenizer()
    short_h = (
        "<|start|>user<|message|>hi<|end|>"
        "<|start|>assistant<|channel|>analysis<|message|>ok think<|end|>"
        "<|start|>assistant<|channel|>final<|message|>hello<|return|>"
    )
    long_h = (
        "<|start|>user<|message|>hi<|end|>"
        "<|start|>assistant<|channel|>analysis<|message|>"
        + " ".join(f"w{i}" for i in range(40))
        + "<|end|><|start|>assistant<|channel|>final<|message|>done<|return|>"
    )

    src = DataSourceConfig(name="h", local_path="dummy.jsonl", format="chat", target_tokens=100)
    rec = normalize_row({"text": short_h}, src)
    assert rec is not None
    ids_on, mask_on = render_record(tok, rec, max_seq_len=256, include_assistant_control_tokens=True)
    inc = [tok.decode([tid]) for tid, m in zip(ids_on, mask_on) if m == 1]
    assert any("<|return|>" in t for t in inc)
    assert any("<|end|>" in t for t in inc)

    jsonl_path = tmp_path / "drop_test.jsonl"
    jsonl_path.write_text(
        json.dumps({"text": short_h}) + "\n" + json.dumps({"text": long_h}) + "\n",
        encoding="utf-8",
    )
    out_pq = tmp_path / "drop.parquet"
    cfg = DataPrepConfig(
        model_id="dummy",
        output_path=str(out_pq),
        max_seq_len=20,
        min_seq_len=4,
        truncation_policy="drop",
        include_assistant_control_tokens=True,
        sources=[
            DataSourceConfig(
                name="drop_src",
                local_path=str(jsonl_path),
                format="chat",
                target_tokens=500,
            )
        ],
    )
    summary = prepare_calibration_dataset(cfg, tokenizer=tok)
    assert summary["num_samples"] == 1
    assert summary["sources"][0]["skipped_too_long"] == 1
