"""Model adapters for multi-architecture MoE support."""

from prune_lab.adapters.base import (
    LayerForwardOutput,
    LayerPruneSpec,
    ModelAdapter,
    PruningPlan,
)
from prune_lab.adapters.qwen3_moe import Qwen3MoeAdapter
from prune_lab.adapters.registry import create_adapter, register_adapter

__all__ = [
    "LayerForwardOutput",
    "LayerPruneSpec",
    "ModelAdapter",
    "PruningPlan",
    "Qwen3MoeAdapter",
    "create_adapter",
    "register_adapter",
]
