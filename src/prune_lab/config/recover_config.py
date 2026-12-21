"""Configuration models for Stage 1 Router KD and Stage 2 LoRA KD+CE recovery training."""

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


class LoRAKDConfig(BaseModel):
    """Config for Stage 2 Attention + Remaining Experts LoRA Recovery (KL + CE)."""

    student_model_dir: str
    data_path: str
    teacher_cache_dir: str
    output_dir: str = "runs/lora_kd"
    student_mode: Literal["bf16", "fp8_b64"] = "bf16"
    # Optional on-the-fly pruning slice (for Colab: load original 128-expert HF model + plan.json)
    plan_path: str | None = None
    # Optional Stage 1 calibrated routers.safetensors to initialize mlp.gate.weight
    init_routers_path: str | None = None

    # Asymmetric LoRA architecture for MoE
    attn_lora_r: int = Field(default=16, ge=0)
    attn_lora_alpha: float = Field(default=32.0, gt=0.0)
    expert_lora_r: int = Field(default=8, ge=0)
    expert_lora_alpha: float = Field(default=16.0, gt=0.0)
    lora_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    train_router: bool = True

    # Optimization
    epochs: int = Field(default=1, ge=1)
    batch_size: int = Field(default=2, ge=1)
    grad_accum_steps: int = Field(default=8, ge=1)
    lr_lora: float = Field(default=1.0e-4, gt=0.0)
    lr_router: float = Field(default=1.0e-5, gt=0.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    lr_schedule: Literal["cosine", "wsd"] = "cosine"
    warmup_ratio: float = Field(default=0.05, ge=0.0, le=0.5)
    wsd_decay_ratio: float = Field(default=0.20, ge=0.0, le=0.5)
    save_pre_decay_checkpoint: bool = True
    save_every_steps: int = Field(default=0, ge=0)
    max_grad_norm: float = Field(default=1.0, gt=0.0)

    # Loss (Top-K + Tail KL + CE)
    temperature: float = Field(default=1.0, gt=0.0)
    ce_alpha: float = Field(default=0.25, ge=0.0, le=1.0)
    loss_mask: Literal["all", "assistant_only"] = "assistant_only"
    max_seq_len: int | None = Field(default=4096, ge=16)
    max_samples: int | None = Field(default=None, ge=1)
    lm_head_chunk_tokens: int = Field(default=512, ge=32)
    gradient_checkpointing: bool = True
    seed: int = 42
    log_every: int = Field(default=10, ge=1)
    device: str = "cuda"
    dtype: Literal["bfloat16", "float16"] = "bfloat16"

    @classmethod
    def from_yaml(cls, path: str | Path) -> LoRAKDConfig:
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls.model_validate(raw)
