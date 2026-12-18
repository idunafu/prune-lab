"""Human-readable Markdown & structured inspection reports for pruning runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from prune_lab.adapters.base import PruningPlan
from prune_lab.guards.super_experts import SuperExpertsResult


def build_report_markdown(
    plan: PruningPlan,
    super_experts: SuperExpertsResult | None = None,
    export_info: dict[str, Any] | None = None,
) -> str:
    moe_specs = [s for s in plan.layers.values() if s.is_moe]
    total_orig = sum(s.orig_num_experts for s in moe_specs)
    total_kept = sum(s.kept_num_experts for s in moe_specs)
    total_pruned = total_orig - total_kept
    actual_ratio = (total_pruned / total_orig) if total_orig else 0.0
    total_dead = sum(len(s.dead_pruned_indices) for s in moe_specs)
    total_protected = sum(len(s.protected_indices) for s in moe_specs)
    total_swaps = sum(s.swaps_performed for s in moe_specs)

    compat_str = (
        "Yes (Standard HF / vLLM / llama.cpp)"
        if (plan.is_uniform and plan.replacement_mode == "physical_slice")
        else "No (Requires custom runtime / engine patch)"
    )

    lines = [
        f"# prune-lab Report: `{plan.model_id}`",
        "",
        "## Summary",
        f"- **Architecture**: `{plan.model_type}`",
        f"- **Method**: `{plan.method}` | **Schedule**: `{plan.schedule}` | **Replacement**: `{plan.replacement_mode}`",
        f"- **Standard Runtime Compatibility**: {compat_str}",
        f"- **MoE Layers**: {len(moe_specs)} / {len(plan.layers)} total layers",
        f"- **Experts**: {total_orig} -> {total_kept} (pruned {total_pruned}, actual ratio **{actual_ratio:.2%}**, target {plan.target_prune_ratio:.2%})",
        f"- **Protected Experts (Super + Manual)**: {total_protected}",
        f"- **Dead Experts Pruned First**: {total_dead}",
        f"- **1-Swap Local Search Refinements**: {total_swaps}",
    ]

    if export_info:
        gb = export_info.get("total_weight_bytes", 0) / (1024**3)
        lines.append(
            f"- **Exported Weight Size**: {gb:.2f} GiB across {export_info.get('num_shards', 0)} shard(s)"
        )

    if super_experts is not None:
        lines.extend(
            [
                "",
                "## Super Experts Guard (Su et al., ICLR 2026)",
                f"- **Enabled**: `{super_experts.enabled}` (percentile={super_experts.percentile}, max_ratio={super_experts.max_ratio})",
                f"- **Global Max |down_proj|**: `{super_experts.global_max:.4f}`",
                f"- **Thresholds**: P{super_experts.percentile}=`{super_experts.percentile_threshold:.4f}`, ratio=`{super_experts.ratio_threshold:.4f}`",
                f"- **Protected Count**: {len(super_experts.records)}",
            ]
        )
        if super_experts.records:
            lines.append("")
            lines.append("| Layer | Expert | Max Abs | Reason |")
            lines.append("| ---: | ---: | ---: | :--- |")
            for rec in super_experts.records:
                lines.append(f"| {rec.layer_idx} | {rec.expert_idx} | {rec.max_abs:.4f} | {rec.reason} |")

    lines.extend(
        [
            "",
            "## Per-Layer Pruning Breakdown",
            "| Layer | Type | Orig E | Kept E | Pruned | Protected | Dead | QP Obj | Swaps |",
            "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for layer_idx in sorted(plan.layers.keys()):
        s = plan.layers[layer_idx]
        if not s.is_moe:
            lines.append(f"| {layer_idx} | Dense | - | - | - | - | - | - | - |")
        else:
            lines.append(
                f"| {layer_idx} | MoE | {s.orig_num_experts} | {s.kept_num_experts} | "
                f"{len(s.prune_indices)} | {len(s.protected_indices)} | {len(s.dead_pruned_indices)} | "
                f"{s.objective_value:.4e} | {s.swaps_performed} |"
            )

    lines.append("")
    return "\n".join(lines)


def summarize_run_dir(run_dir: str | Path) -> dict[str, Any]:
    """Load plan and super_experts artifacts from a run directory for `inspect`."""
    rdir = Path(run_dir)
    plan_path = rdir / "plan.json"
    if not plan_path.exists():
        raise FileNotFoundError(f"plan.json not found in {rdir}")
    plan = PruningPlan.from_json(plan_path)

    se_path = rdir / "super_experts.json"
    super_experts = SuperExpertsResult.from_json(se_path) if se_path.exists() else None

    manifest_path = rdir / "model" / "pruning_manifest.json"
    manifest = None
    if manifest_path.exists():
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)

    return {
        "run_dir": str(rdir),
        "plan": plan,
        "super_experts": super_experts,
        "manifest": manifest,
    }
