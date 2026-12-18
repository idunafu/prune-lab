"""ModelAdapter registry for automatic architecture dispatch."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from prune_lab.adapters.base import ModelAdapter
from prune_lab.adapters.qwen3_moe import Qwen3MoeAdapter

_REGISTRY: dict[str, type[ModelAdapter]] = {
    "qwen3_moe": Qwen3MoeAdapter,
}


def register_adapter(model_type: str, adapter_cls: type[ModelAdapter]) -> None:
    _REGISTRY[model_type] = adapter_cls


def load_raw_config(model_dir: str | Path) -> dict[str, Any]:
    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"config.json not found in {model_dir}")
    with open(cfg_path, encoding="utf-8") as f:
        return json.load(f)


def create_adapter(model_dir: str | Path) -> ModelAdapter:
    mdir = Path(model_dir)
    raw_config = load_raw_config(mdir)
    model_type = str(raw_config.get("model_type", ""))
    adapter_cls = _REGISTRY.get(model_type)
    if adapter_cls is None:
        supported = ", ".join(sorted(_REGISTRY.keys()))
        raise NotImplementedError(
            f"Unsupported model_type='{model_type}'. Currently registered adapters: [{supported}]"
        )
    return adapter_cls(raw_config=raw_config, model_dir=mdir)
