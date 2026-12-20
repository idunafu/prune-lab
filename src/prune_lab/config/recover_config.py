"""Configuration models for Stage 1 Router KD recovery training."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class TeacherCacheConfig(BaseModel):
    """Config for building an offline memmap Top-K teacher logit cache."""

    orig_model_id: str
    data_path: str
    cache_dir: str
    mode: Literal["streaming", "direct"] = "streaming"
    top_k: int = Field(default=64, ge=1)
    temperature: float = Field(default=1.0, gt=0.0)
    batch_size: int = Field(default=4, ge=1)
    max_seq_len: int | None = Field(default=2048, ge=16)
    lm_head_chunk_tokens: int = Field(default=512, ge=32)
    activation_backend: Literal["ram", "memmap"] = "ram"
    device: str = "cuda"
    dtype: Literal["bfloat16", "float16"] = "bfloat16"

    @classmethod
    def from_yaml(cls, path: str | Path) -> TeacherCacheConfig:
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls.model_validate(raw)


class RouterKDConfig(BaseModel):
    """Config for Stage 1 Router Knowledge Distillation (arXiv:2603.02217v1)."""

    student_model_dir: str
    data_path: str
    teacher_cache_dir: str
    output_dir: str = "runs/router_kd"
    student_mode: Literal["bf16", "fp8_b64"] = "fp8_b64"
    epochs: int = Field(default=1, ge=1)
    batch_size: int = Field(default=2, ge=1)
    grad_accum_steps: int = Field(default=4, ge=1)
    learning_rate: float = Field(default=5e-5, gt=0.0)
    weight_decay: float = Field(default=0.0, ge=0.0)
    warmup_ratio: float = Field(default=0.05, ge=0.0, le=0.5)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    temperature: float = Field(default=1.0, gt=0.0)
    ce_alpha: float = Field(default=0.0, ge=0.0, le=1.0)
    loss_mask: Literal["all", "assistant_only"] = "all"
    max_seq_len: int | None = Field(default=2048, ge=16)
    max_samples: int | None = Field(default=None, ge=1)
    lm_head_chunk_tokens: int = Field(default=512, ge=32)
    gradient_checkpointing: bool = True
    seed: int = 42
    log_every: int = Field(default=10, ge=1)
    device: str = "cuda"
    dtype: Literal["bfloat16", "float16"] = "bfloat16"

    @classmethod
    def from_yaml(cls, path: str | Path) -> RouterKDConfig:
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls.model_validate(raw)
