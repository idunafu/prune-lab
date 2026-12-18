"""Evaluation configuration models for `prune-lab eval` (lock-free YAML)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class EvalTaskConfig(BaseModel):
    name: Literal[
        "jcommonsenseqa",
        "mmmlu_ja",
        "mgsm_ja",
        "humaneval",
        "tool_call_light",
        "creative_multilingual_light",
    ]
    enabled: bool = True
    limit: int = Field(default=30, gt=0)
    seed: int = 42
    max_tokens: int = Field(default=1024, gt=0)


class ApiEvalConfig(BaseModel):
    api_base: str = "http://localhost:8080/v1"
    model: str = "default"
    api_key: str | None = None
    concurrency: int = Field(default=4, gt=0)
    timeout_seconds: float = Field(default=180.0, gt=0.0)
    temperature: float = Field(default=0.0, ge=0.0)
    reasoning_effort: str | None = None
    skip_special_tokens: bool | None = None
    code_exec_timeout: float = Field(default=3.0, gt=0.0)
    output_dir: str = "runs/eval_api"
    tasks: list[EvalTaskConfig] = Field(
        default_factory=lambda: [
            EvalTaskConfig(name="jcommonsenseqa", limit=30, max_tokens=512),
            EvalTaskConfig(name="mmmlu_ja", limit=40, max_tokens=512),
            EvalTaskConfig(name="mgsm_ja", limit=30, max_tokens=1024),
            EvalTaskConfig(name="humaneval", limit=30, max_tokens=1024),
            EvalTaskConfig(name="tool_call_light", limit=16, max_tokens=768),
            EvalTaskConfig(name="creative_multilingual_light", limit=12, max_tokens=768),
        ]
    )

    @classmethod
    def from_yaml(cls, path: str | Path) -> ApiEvalConfig:
        with open(path, encoding="utf-8") as f:
            raw: dict[str, Any] = yaml.safe_load(f) or {}
        return cls.model_validate(raw)

    def to_yaml(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.model_dump(mode="json"), f, allow_unicode=True, sort_keys=False)
