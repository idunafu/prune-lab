"""Calibration data preparation configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class DataSourceConfig(BaseModel):
    """Single dataset source specification for calibration blending."""

    name: str
    repo_id: str | None = None
    local_path: str | None = None
    subset: str | None = None
    split: str = "train"
    streaming: bool = True
    format: Literal["chat", "raw_text"] = "chat"
    category: str = "general"
    language: str = "ja"
    target_tokens: int = Field(gt=0)
    shuffle_buffer_size: int = 1000

    # Optional field mapping overrides for heterogeneous HF schemas
    text_field: str | None = None
    messages_field: str | None = None
    prompt_field: str | None = None
    response_field: str | None = None
    thinking_field: str | None = None
    tools_field: str | None = None
    chosen_field: str | None = None

    # Optional lightweight row filtering (e.g., subset column or language tag)
    filter_field: str | None = None
    filter_values: list[str] | None = None
    reasoning_effort: str | None = None

    @model_validator(mode="after")
    def _validate_origin(self) -> DataSourceConfig:
        if not self.repo_id and not self.local_path:
            raise ValueError(f"Source '{self.name}' must specify either 'repo_id' or 'local_path'")
        return self


class DataPrepConfig(BaseModel):
    """Top-level configuration for `prune-lab prepare-data`."""

    model_id: str
    output_path: str = "data/calibration.parquet"
    seed: int = 42
    max_seq_len: int = Field(default=4096, gt=0)
    min_seq_len: int = Field(default=16, ge=1)
    truncation_policy: Literal["truncate", "drop"] = "truncate"
    include_assistant_control_tokens: bool = False
    count_basis: Literal["total_tokens", "masked_tokens"] = "total_tokens"
    default_reasoning_effort: str | None = "medium"
    preview_samples_per_source: int = Field(default=2, ge=0)
    trust_remote_code: bool = False
    sources: list[DataSourceConfig] = Field(min_length=1)

    @classmethod
    def from_yaml(cls, path: str | Path) -> DataPrepConfig:
        with open(path, encoding="utf-8") as f:
            raw: dict[str, Any] = yaml.safe_load(f) or {}
        return cls.model_validate(raw)

    def to_yaml(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            yaml.safe_dump(
                self.model_dump(mode="json"),
                f,
                allow_unicode=True,
                sort_keys=False,
            )
