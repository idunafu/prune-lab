"""Per-layer expert pruning budget schedules (uniform default + trapezoid/custom extensions)."""

from __future__ import annotations

import math
from typing import Literal


def compute_layer_prune_counts(
    layer_expert_counts: dict[int, int],
    target_prune_ratio: float,
    schedule: Literal["uniform", "trapezoid", "custom"] = "uniform",
    custom_layer_ratios: dict[int, float] | None = None,
    trapezoid_edge_fraction: float = 0.15,
    trapezoid_edge_scale: float = 0.5,
) -> dict[int, int]:
    """Compute how many experts to prune in each MoE layer."""
    if not layer_expert_counts:
        return {}
    if not (0.0 <= target_prune_ratio < 1.0):
        raise ValueError(f"target_prune_ratio must be in [0, 1), got {target_prune_ratio}")

    sorted_layers = sorted(layer_expert_counts.keys())
    num_moe_layers = len(sorted_layers)

    if target_prune_ratio == 0.0 and schedule != "custom":
        return {l: 0 for l in sorted_layers}

    if schedule == "uniform":
        result: dict[int, int] = {}
        for l in sorted_layers:
            e = layer_expert_counts[l]
            result[l] = min(e - 1, max(0, round(e * target_prune_ratio)))
        return result

    if schedule == "custom":
        overrides = custom_layer_ratios or {}
        result = {}
        for l in sorted_layers:
            ratio = overrides.get(l, target_prune_ratio)
            if not (0.0 <= ratio < 1.0):
                raise ValueError(f"Layer {l} custom prune ratio must be in [0, 1), got {ratio}")
            e = layer_expert_counts[l]
            result[l] = min(e - 1, max(0, round(e * ratio)))
        return result

    if schedule == "trapezoid":
        edge_count = max(1, math.floor(num_moe_layers * trapezoid_edge_fraction))
        if 2 * edge_count >= num_moe_layers:
            edge_count = max(0, (num_moe_layers - 1) // 2)

        raw_weights: dict[int, float] = {}
        for pos, l in enumerate(sorted_layers):
            is_edge = pos < edge_count or pos >= num_moe_layers - edge_count
            raw_weights[l] = trapezoid_edge_scale if is_edge else 1.0

        total_experts = sum(layer_expert_counts.values())
        target_total_prune = round(total_experts * target_prune_ratio)
        weighted_capacity = sum(layer_expert_counts[l] * raw_weights[l] for l in sorted_layers)
        if weighted_capacity <= 0:
            return {l: 0 for l in sorted_layers}

        scale = target_total_prune / weighted_capacity
        float_counts = {
            l: min(float(layer_expert_counts[l] - 1), layer_expert_counts[l] * raw_weights[l] * scale)
            for l in sorted_layers
        }
        int_counts = {l: math.floor(v) for l, v in float_counts.items()}
        remainder = target_total_prune - sum(int_counts.values())

        # Distribute residual budget by largest fractional part while respecting layer cap
        if remainder > 0:
            order = sorted(
                sorted_layers,
                key=lambda l: (-(float_counts[l] - int_counts[l]), l),
            )
            for l in order:
                if remainder <= 0:
                    break
                if int_counts[l] < layer_expert_counts[l] - 1:
                    int_counts[l] += 1
                    remainder -= 1
        return int_counts

    raise ValueError(f"Unknown schedule: {schedule}")
