"""Base ModelAdapter interface and serializable PruningPlan data structures."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import torch
from torch import nn

if TYPE_CHECKING:
    from prune_lab.engine.safetensors_io import SafetensorsReader


@dataclass
class LayerForwardOutput:
    hidden_states: torch.Tensor  # (B, S, hidden_size)
    topk_indices: torch.Tensor | None = None  # (M, k) long on masked valid tokens
    topk_weights: torch.Tensor | None = None  # (M, k) float on masked valid tokens
    expert_output_norms: torch.Tensor | None = None  # (M, k) float on masked valid tokens
    expert_max_abs: torch.Tensor | None = None  # (E,) float max |down_proj(x)| on all valid tokens


@dataclass
class LayerPruneSpec:
    layer_idx: int
    is_moe: bool
    orig_num_experts: int
    keep_indices: list[int]
    prune_indices: list[int]
    protected_indices: list[int] = field(default_factory=list)
    dead_pruned_indices: list[int] = field(default_factory=list)
    objective_value: float = 0.0
    swaps_performed: int = 0

    @property
    def kept_num_experts(self) -> int:
        return len(self.keep_indices)


@dataclass
class PruningPlan:
    model_type: str
    model_id: str
    method: str
    schedule: str
    replacement_mode: str
    target_prune_ratio: float
    layers: dict[int, LayerPruneSpec]

    @property
    def is_uniform(self) -> bool:
        moe_kept = {spec.kept_num_experts for spec in self.layers.values() if spec.is_moe}
        return len(moe_kept) <= 1

    def to_json(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_type": self.model_type,
            "model_id": self.model_id,
            "method": self.method,
            "schedule": self.schedule,
            "replacement_mode": self.replacement_mode,
            "target_prune_ratio": self.target_prune_ratio,
            "is_uniform": self.is_uniform,
            "layers": {str(k): asdict(v) for k, v in sorted(self.layers.items())},
        }
        tmp = out.with_suffix(".tmp.json")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        tmp.replace(out)

    @classmethod
    def from_json(cls, path: str | Path) -> PruningPlan:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        layers = {
            int(k): LayerPruneSpec(**v) for k, v in data["layers"].items()
        }
        return cls(
            model_type=str(data["model_type"]),
            model_id=str(data["model_id"]),
            method=str(data["method"]),
            schedule=str(data["schedule"]),
            replacement_mode=str(data["replacement_mode"]),
            target_prune_ratio=float(data["target_prune_ratio"]),
            layers=layers,
        )


class ModelAdapter(ABC):
    """Abstract base class encapsulating architecture-specific MoE details."""

    model_type: str

    def __init__(self, raw_config: dict[str, Any], model_dir: Path) -> None:
        self.raw_config = raw_config
        self.model_dir = model_dir

    @abstractmethod
    def detect_storage_layout(self, reader: SafetensorsReader) -> str: ...

    @abstractmethod
    def get_num_layers(self) -> int: ...

    @abstractmethod
    def get_hidden_size(self) -> int: ...

    @abstractmethod
    def is_moe_layer(self, layer_idx: int) -> bool: ...

    @abstractmethod
    def get_num_routed_experts(self, layer_idx: int) -> int: ...

    @abstractmethod
    def get_num_experts_per_tok(self, layer_idx: int) -> int: ...

    @abstractmethod
    def get_routing_policy(self) -> Literal["renormalize", "keep_scale"]: ...

    @abstractmethod
    def load_embeddings(
        self, reader: SafetensorsReader, device: torch.device, dtype: torch.dtype
    ) -> nn.Module: ...

    @abstractmethod
    def build_rotary_emb(self, device: torch.device) -> nn.Module: ...

    @abstractmethod
    def create_causal_mask(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor,
    ) -> torch.Tensor | None: ...

    @abstractmethod
    def load_layer(
        self,
        layer_idx: int,
        reader: SafetensorsReader,
        device: torch.device,
        dtype: torch.dtype,
    ) -> nn.Module: ...

    @abstractmethod
    def load_final_norm_and_lm_head(
        self,
        reader: SafetensorsReader,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[nn.Module, nn.Module]: ...

    @abstractmethod
    def get_non_layer_weight_keys(self, reader: SafetensorsReader) -> list[str]: ...

    @abstractmethod
    def forward_layer(
        self,
        layer: nn.Module,
        layer_idx: int,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        position_ids: torch.Tensor,
        causal_mask: torch.Tensor | None,
        valid_mask: torch.Tensor,
        collect_stats: bool = False,
        token_mask: torch.Tensor | None = None,
        expert_chunk_size: int | None = None,
    ) -> LayerForwardOutput: ...

    @abstractmethod
    def extract_layer_state_dict(
        self,
        layer: nn.Module,
        layer_idx: int,
    ) -> dict[str, torch.Tensor]: ...

    @abstractmethod
    def prune_layer(
        self,
        layer: nn.Module,
        layer_idx: int,
        keep_indices: list[int],
        replacement_mode: Literal["physical_slice", "keep_scale", "tilted_novice"] = "physical_slice",
    ) -> tuple[nn.Module, dict[str, torch.Tensor]]: ...

    @abstractmethod
    def update_config(self, orig_config: dict[str, Any], plan: PruningPlan) -> dict[str, Any]: ...
