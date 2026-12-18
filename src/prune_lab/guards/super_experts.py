"""Super Experts detection and protection (Su et al., ICLR 2026)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from prune_lab.config.prune_config import SuperExpertsConfig


@dataclass
class SuperExpertRecord:
    layer_idx: int
    expert_idx: int
    max_abs: float
    reason: str  # "auto_su2026" | "manual"


@dataclass
class SuperExpertsResult:
    enabled: bool
    percentile: float
    max_ratio: float
    percentile_threshold: float
    ratio_threshold: float
    global_max: float
    by_layer: dict[int, list[int]]
    records: list[SuperExpertRecord]

    def to_json(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "enabled": self.enabled,
            "percentile": self.percentile,
            "max_ratio": self.max_ratio,
            "percentile_threshold": self.percentile_threshold,
            "ratio_threshold": self.ratio_threshold,
            "global_max": self.global_max,
            "by_layer": {str(k): v for k, v in sorted(self.by_layer.items())},
            "records": [asdict(r) for r in self.records],
        }
        tmp = out.with_suffix(".tmp.json")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        tmp.replace(out)

    @classmethod
    def from_json(cls, path: str | Path) -> SuperExpertsResult:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls(
            enabled=bool(data["enabled"]),
            percentile=float(data["percentile"]),
            max_ratio=float(data["max_ratio"]),
            percentile_threshold=float(data["percentile_threshold"]),
            ratio_threshold=float(data["ratio_threshold"]),
            global_max=float(data["global_max"]),
            by_layer={int(k): [int(x) for x in v] for k, v in data["by_layer"].items()},
            records=[SuperExpertRecord(**r) for r in data["records"]],
        )


def detect_super_experts(
    max_abs_by_layer: dict[int, np.ndarray],
    config: SuperExpertsConfig,
) -> SuperExpertsResult:
    """Detect Super Experts via Su et al. (ICLR 2026): a_{l,e} > P_p(A) and a_{l,e} > r * a_max."""
    by_layer: dict[int, set[int]] = {l: set() for l in max_abs_by_layer}
    records: list[SuperExpertRecord] = []

    all_values = (
        np.concatenate([arr.astype(np.float64).ravel() for arr in max_abs_by_layer.values()])
        if max_abs_by_layer
        else np.array([], dtype=np.float64)
    )
    global_max = float(all_values.max()) if all_values.size > 0 else 0.0
    p_thresh = float(np.percentile(all_values, config.percentile)) if all_values.size > 0 else 0.0
    r_thresh = float(config.max_ratio * global_max)

    if config.enabled and global_max > 0.0:
        for layer_idx in sorted(max_abs_by_layer.keys()):
            arr = max_abs_by_layer[layer_idx].astype(np.float64)
            candidates = [
                (int(e), float(val))
                for e, val in enumerate(arr)
                if val > p_thresh and val > r_thresh
            ]
            # Sort by magnitude descending and apply optional per-layer safety cap
            candidates.sort(key=lambda item: (-item[1], item[0]))
            if config.max_per_layer is not None:
                candidates = candidates[: config.max_per_layer]

            for e, val in candidates:
                by_layer[layer_idx].add(e)
                records.append(
                    SuperExpertRecord(
                        layer_idx=layer_idx,
                        expert_idx=e,
                        max_abs=val,
                        reason="auto_su2026",
                    )
                )

    # Always honor explicit manual protections regardless of enabled/max_per_layer
    for layer_idx, expert_list in config.manual_protect.items():
        if layer_idx not in by_layer:
            by_layer[layer_idx] = set()
        arr = max_abs_by_layer.get(layer_idx)
        for e in expert_list:
            e_int = int(e)
            if e_int not in by_layer[layer_idx]:
                by_layer[layer_idx].add(e_int)
                val = float(arr[e_int]) if arr is not None and 0 <= e_int < arr.shape[0] else 0.0
                records.append(
                    SuperExpertRecord(
                        layer_idx=layer_idx,
                        expert_idx=e_int,
                        max_abs=val,
                        reason="manual",
                    )
                )

    records.sort(key=lambda r: (r.layer_idx, r.expert_idx))
    return SuperExpertsResult(
        enabled=config.enabled,
        percentile=config.percentile,
        max_ratio=config.max_ratio,
        percentile_threshold=p_thresh,
        ratio_threshold=r_thresh,
        global_max=global_max,
        by_layer={l: sorted(s) for l, s in sorted(by_layer.items())},
        records=records,
    )
