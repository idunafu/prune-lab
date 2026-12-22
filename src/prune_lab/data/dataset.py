"""Calibration Parquet builder, loader, length-bucketed batching, and stratified sampling."""

from __future__ import annotations

import json
import os
import random
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

from prune_lab.config.data_config import DataPrepConfig
from prune_lab.data.loaders import iter_source_records
from prune_lab.data.rendering import format_mask_preview, render_record


@dataclass
class CalibrationBatch:
    sample_indices: list[int]
    input_ids: torch.Tensor  # (B, S_max) long
    attention_mask: torch.Tensor  # (B, S_max) long (1 for valid token, 0 for pad)
    assistant_mask: torch.Tensor  # (B, S_max) bool (True where HOPE stats accumulate)
    seq_lengths: list[int]


def prepare_calibration_dataset(
    config: DataPrepConfig,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Stream sources, render with tokenizer, mask, and save fixed Parquet + preview."""
    if tokenizer is None:
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        tokenizer = AutoTokenizer.from_pretrained(
            config.model_id,
            trust_remote_code=config.trust_remote_code,
            token=token,
        )

    rows: list[dict[str, Any]] = []
    source_summaries: list[dict[str, Any]] = []
    preview_blocks: list[str] = []

    for src_i, src in enumerate(config.sources, start=1):
        print(
            f"[{src_i}/{len(config.sources)}] Streaming '{src.name}' "
            f"({src.repo_id or src.local_path}, subset={src.subset}, split={src.split}) "
            f"target={src.target_tokens:,} tok ...",
            flush=True,
        )
        collected_budget = 0
        collected_total = 0
        collected_masked = 0
        sample_count = 0
        skipped_errors = 0
        skipped_too_long = 0
        previews_done = 0
        render_cap = config.max_seq_len + 1 if config.truncation_policy == "drop" else config.max_seq_len

        for rec in iter_source_records(
            src,
            seed=config.seed,
            default_reasoning_effort=config.default_reasoning_effort,
        ):
            try:
                input_ids, assistant_mask = render_record(
                    tokenizer,
                    rec,
                    max_seq_len=render_cap,
                    include_assistant_control_tokens=config.include_assistant_control_tokens,
                )
            except Exception:  # noqa: BLE001
                skipped_errors += 1
                continue
            seq_len = len(input_ids)
            if config.truncation_policy == "drop" and seq_len > config.max_seq_len:
                skipped_too_long += 1
                continue
            if seq_len < config.min_seq_len:
                continue
            masked_len = int(sum(assistant_mask))
            if masked_len == 0:
                continue

            rows.append(
                {
                    "input_ids": input_ids,
                    "assistant_mask": assistant_mask,
                    "seq_len": seq_len,
                    "masked_len": masked_len,
                    "source_name": src.name,
                    "category": src.category,
                    "language": src.language,
                }
            )
            sample_count += 1
            collected_total += seq_len
            collected_masked += masked_len
            collected_budget += seq_len if config.count_basis == "total_tokens" else masked_len

            if previews_done < config.preview_samples_per_source:
                preview_text = format_mask_preview(tokenizer, input_ids, assistant_mask)
                preview_blocks.append(
                    f"=== source={src.name} category={src.category} lang={src.language} "
                    f"seq_len={seq_len} masked={masked_len} ({masked_len / seq_len:.1%}) ===\n"
                    f"{preview_text}\n"
                )
                previews_done += 1

            if collected_budget >= src.target_tokens:
                break

        print(
            f"  -> done '{src.name}': samples={sample_count:,}, total={collected_total:,}, "
            f"masked={collected_masked:,} ({(collected_masked / max(collected_total, 1)) * 100:.1f}%), "
            f"skipped_too_long={skipped_too_long:,}, skipped_errors={skipped_errors}",
            flush=True,
        )
        source_summaries.append(
            {
                "name": src.name,
                "category": src.category,
                "language": src.language,
                "samples": sample_count,
                "skipped_too_long": skipped_too_long,
                "skipped_errors": skipped_errors,
                "total_tokens": collected_total,
                "masked_tokens": collected_masked,
                "mask_ratio": round(collected_masked / collected_total, 4) if collected_total else 0.0,
                "target_tokens": src.target_tokens,
            }
        )

    out_path = Path(config.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    schema = pa.schema(
        [
            ("input_ids", pa.list_(pa.int32())),
            ("assistant_mask", pa.list_(pa.int8())),
            ("seq_len", pa.int32()),
            ("masked_len", pa.int32()),
            ("source_name", pa.string()),
            ("category", pa.string()),
            ("language", pa.string()),
        ]
    )
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, out_path)

    total_tokens = sum(r["seq_len"] for r in rows)
    total_masked = sum(r["masked_len"] for r in rows)
    summary = {
        "model_id": config.model_id,
        "output_path": str(out_path),
        "num_samples": len(rows),
        "total_tokens": total_tokens,
        "masked_tokens": total_masked,
        "mask_ratio": round(total_masked / total_tokens, 4) if total_tokens else 0.0,
        "sources": source_summaries,
    }

    summary_path = out_path.with_suffix(".summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    preview_path = out_path.with_suffix(".mask_preview.txt")
    with open(preview_path, "w", encoding="utf-8") as f:
        f.write("Legend: [0:excluded]  «included in HOPE F stats»\n\n")
        f.write("\n".join(preview_blocks))

    return summary


class CalibrationDataset:
    """Loaded fixed Parquet calibration dataset with length-bucketed batching and flat offsets."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        table = pq.read_table(self.path)
        self.input_ids: list[list[int]] = table["input_ids"].to_pylist()
        self.assistant_mask: list[list[int]] = table["assistant_mask"].to_pylist()
        self.seq_lengths: list[int] = [len(ids) for ids in self.input_ids]
        self.categories: list[str] = (
            table["category"].to_pylist() if "category" in table.column_names else ["default"] * len(self.input_ids)
        )
        self.languages: list[str] = (
            table["language"].to_pylist() if "language" in table.column_names else ["unknown"] * len(self.input_ids)
        )
        self.source_names: list[str] = (
            table["source_name"].to_pylist()
            if "source_name" in table.column_names
            else ["unknown"] * len(self.input_ids)
        )

        # Flat token offset map for zero-padding ActivationStore indexing
        offsets = np.zeros(len(self.seq_lengths) + 1, dtype=np.int64)
        if self.seq_lengths:
            np.cumsum(self.seq_lengths, out=offsets[1:])
        self.sample_offsets = offsets
        self.total_tokens = int(offsets[-1])

    def __len__(self) -> int:
        return len(self.input_ids)

    def iter_batches(
        self,
        batch_size: int,
        sample_indices: list[int] | None = None,
        pad_token_id: int = 0,
    ) -> Iterator[CalibrationBatch]:
        """Yield length-bucketed batches (sorted by seq_len to minimize padding waste)."""
        indices = list(range(len(self))) if sample_indices is None else list(sample_indices)
        indices.sort(key=lambda idx: (self.seq_lengths[idx], idx))

        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            lengths = [self.seq_lengths[i] for i in batch_idx]
            max_len = max(lengths)
            bsz = len(batch_idx)

            ids_t = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
            attn_t = torch.zeros((bsz, max_len), dtype=torch.long)
            asst_t = torch.zeros((bsz, max_len), dtype=torch.bool)

            for row_i, s_idx in enumerate(batch_idx):
                l = lengths[row_i]
                ids_t[row_i, :l] = torch.tensor(self.input_ids[s_idx], dtype=torch.long)
                attn_t[row_i, :l] = 1
                asst_t[row_i, :l] = torch.tensor(self.assistant_mask[s_idx], dtype=torch.bool)

            yield CalibrationBatch(
                sample_indices=batch_idx,
                input_ids=ids_t,
                attention_mask=attn_t,
                assistant_mask=asst_t,
                seq_lengths=lengths,
            )

    def sample_stratified_indices(self, max_tokens: int, seed: int = 42) -> list[int]:
        """Select a stratified subset of sample indices across categories up to max_tokens."""
        if max_tokens >= self.total_tokens:
            return list(range(len(self)))

        rng = random.Random(seed)
        by_cat: dict[str, list[int]] = defaultdict(list)
        for i, cat in enumerate(self.categories):
            by_cat[cat].append(i)
        for indices in by_cat.values():
            rng.shuffle(indices)

        cats = sorted(by_cat.keys())
        cursors = {c: 0 for c in cats}
        selected: list[int] = []
        tokens = 0

        while tokens < max_tokens:
            progressed = False
            for c in cats:
                pos = cursors[c]
                if pos < len(by_cat[c]):
                    idx = by_cat[c][pos]
                    cursors[c] = pos + 1
                    selected.append(idx)
                    tokens += self.seq_lengths[idx]
                    progressed = True
                    if tokens >= max_tokens:
                        break
            if not progressed:
                break
        return selected
