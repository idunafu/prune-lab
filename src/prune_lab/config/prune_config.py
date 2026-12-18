"""Pruning pipeline configuration (explicitly lock-free)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class ExecutionConfig(BaseModel):
    mode: Literal["sequential", "cached"] = "sequential"
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    device: str = "cuda"
    batch_size: int = Field(default=4, gt=0)
    activation_store: Literal["auto", "ram", "memmap"] = "auto"
    memmap_dir: str | None = None
    expert_chunk_size: int | None = Field(default=None, gt=0)
    resume: bool = False
    keep_layer_cache: bool = False
    seed: int = 42


class PruningConfig(BaseModel):
    method: Literal["hope"] = "hope"
    target_prune_ratio: float = Field(default=0.25, ge=0.0, lt=1.0)
    schedule: Literal["uniform", "trapezoid", "custom"] = "uniform"
    custom_layer_ratios: dict[int, float] = Field(default_factory=dict)
    trapezoid_edge_fraction: float = Field(default=0.15, ge=0.0, lt=0.5)
    trapezoid_edge_scale: float = Field(default=0.5, ge=0.0, le=1.0)
    replacement_mode: Literal["physical_slice", "keep_scale", "tilted_novice"] = "physical_slice"
    qp_solver: Literal["pgd", "scipy", "osqp"] = "pgd"
    local_search_1swap: bool = True
    psd_projection: Literal["shift", "clip", "none"] = "shift"


class SuperExpertsConfig(BaseModel):
    enabled: bool = True
    percentile: float = Field(default=99.5, ge=0.0, le=100.0)
    max_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    preprofile_tokens: int = Field(default=32768, gt=0)
    max_per_layer: int | None = Field(default=4, gt=0)
    manual_protect: dict[int, list[int]] = Field(default_factory=dict)


class ExportConfig(BaseModel):
    shard_size_gb: float = Field(default=4.5, gt=0.0)
    copy_tokenizer: bool = True
    write_manifest: bool = True
    save_stats: bool = True


class PruneRunConfig(BaseModel):
    """Top-level configuration for `calibrate` and `run`."""

    model_id: str
    calibration_data: str
    output_dir: str = "runs/default"
    stats_dir: str | None = None
    plan_path: str | None = None
    trust_remote_code: bool = False

    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    pruning: PruningConfig = Field(default_factory=PruningConfig)
    super_experts: SuperExpertsConfig = Field(default_factory=SuperExpertsConfig)
    export: ExportConfig = Field(default_factory=ExportConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> PruneRunConfig:
        with open(path, encoding="utf-8") as f:
            raw: dict[str, Any] = yaml.safe_load(f) or {}
        return cls.model_validate(raw)

    def to_yaml(self, path: str | Path) -> None:
        """Write an informational snapshot (never used as a lock)."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            yaml.safe_dump(
                self.model_dump(mode="json"),
                f,
                allow_unicode=True,
                sort_keys=False,
            )
