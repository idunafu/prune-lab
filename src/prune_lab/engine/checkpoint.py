"""Lock-free layer-level checkpoint state for resuming long pruning runs."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from prune_lab.adapters.base import LayerPruneSpec


@dataclass
class CheckpointState:
    """Tracks completed layers for --resume without locking or rejecting config edits."""

    embed_initialized: bool = False
    last_completed_layer: int = -1
    active_slot: int = 0
    layer_specs: dict[int, dict[str, Any]] = field(default_factory=dict)

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "embed_initialized": self.embed_initialized,
            "last_completed_layer": self.last_completed_layer,
            "active_slot": self.active_slot,
            "layer_specs": {str(k): v for k, v in sorted(self.layer_specs.items())},
        }
        tmp = out.with_suffix(".tmp.json")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        tmp.replace(out)

    @classmethod
    def load(cls, path: str | Path) -> CheckpointState:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls(
            embed_initialized=bool(data.get("embed_initialized", False)),
            last_completed_layer=int(data.get("last_completed_layer", -1)),
            active_slot=int(data.get("active_slot", 0)),
            layer_specs={int(k): v for k, v in data.get("layer_specs", {}).items()},
        )

    def record_layer(self, spec: LayerPruneSpec, active_slot: int) -> None:
        self.layer_specs[spec.layer_idx] = asdict(spec)
        self.last_completed_layer = spec.layer_idx
        self.active_slot = active_slot

    def to_layer_specs(self) -> dict[int, LayerPruneSpec]:
        return {k: LayerPruneSpec(**v) for k, v in sorted(self.layer_specs.items())}
