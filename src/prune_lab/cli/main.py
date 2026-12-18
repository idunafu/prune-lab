"""Typer CLI for prune-lab (prepare-data, calibrate, solve, run, inspect, verify)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import typer
from rich.console import Console
from rich.table import Table

from prune_lab.config.data_config import DataPrepConfig
from prune_lab.config.prune_config import PruneRunConfig, PruningConfig, SuperExpertsConfig
from prune_lab.data.dataset import CalibrationDataset, prepare_calibration_dataset
from prune_lab.engine.runner import run_calibrate, run_pruning, run_solve
from prune_lab.export.report import build_report_markdown, summarize_run_dir
from prune_lab.verify.smoke_eval import run_smoke_eval
from prune_lab.verify.zero_prune import verify_zero_prune_equivalence

app = typer.Typer(
    name="prune-lab",
    help="Single-GPU MoE expert pruning pipeline with HOPE (Higher-Order Pruning of Experts).",
    no_args_is_help=True,
)
console = Console()


@app.command("prepare-data")
def prepare_data_cmd(
    config: Path = typer.Option(..., "--config", "-c", help="Path to calibration data YAML."),
    output: Path | None = typer.Option(None, "--output", "-o", help="Override output Parquet path."),
    model_id: str | None = typer.Option(None, "--model-id", help="Override tokenizer model ID/path."),
    max_seq_len: int | None = typer.Option(None, "--max-seq-len", help="Override max sequence length."),
) -> None:
    """Stream datasets, apply chat template & assistant_mask, and write fixed calibration Parquet."""
    cfg = DataPrepConfig.from_yaml(config)
    if output is not None:
        cfg.output_path = str(output)
    if model_id is not None:
        cfg.model_id = model_id
    if max_seq_len is not None:
        cfg.max_seq_len = max_seq_len

    summary = prepare_calibration_dataset(cfg)
    table = Table(title=f"Calibration Data Prepared ({summary['total_tokens']:,} tokens)")
    table.add_column("Source")
    table.add_column("Category")
    table.add_column("Lang")
    table.add_column("Samples", justify="right")
    table.add_column("Total Tok", justify="right")
    table.add_column("Masked Tok", justify="right")
    table.add_column("Mask %", justify="right")

    for s in summary["sources"]:
        table.add_row(
            s["name"],
            s["category"],
            s["language"],
            f"{s['samples']:,}",
            f"{s['total_tokens']:,}",
            f"{s['masked_tokens']:,}",
            f"{s['mask_ratio'] * 100:.1f}%",
        )
    console.print(table)
    out_p = Path(summary["output_path"])
    console.print(f"[green]Saved[/green] Parquet: {out_p}")
    console.print(f"[green]Saved[/green] Preview: {out_p.with_suffix('.mask_preview.txt')}")


@app.command("calibrate")
def calibrate_cmd(
    config: Path = typer.Option(..., "--config", "-c", help="Path to pruning YAML."),
    stats_dir: Path | None = typer.Option(None, "--stats-dir", help="Override output stats directory."),
    output_dir: Path | None = typer.Option(None, "--output-dir", help="Override run directory."),
    batch_size: int | None = typer.Option(None, "--batch-size", help="Override batch size."),
    device: str | None = typer.Option(None, "--device", help="Override device (cuda/cpu)."),
) -> None:
    """Run single-pass statistics collection across all layers and save HOPE matrices to stats/."""
    cfg = PruneRunConfig.from_yaml(config)
    if output_dir is not None:
        cfg.output_dir = str(output_dir)
    if stats_dir is not None:
        cfg.stats_dir = str(stats_dir)
    if batch_size is not None:
        cfg.execution.batch_size = batch_size
    if device is not None:
        cfg.execution.device = device

    res = run_calibrate(cfg)
    console.print(
        f"[green]Calibration complete[/green]: {res['num_moe_layers']} MoE layers -> {res['stats_dir']} "
        f"(Super Experts detected: {res['super_experts_count']})"
    )


@app.command("solve")
def solve_cmd(
    stats_dir: Path = typer.Option(..., "--stats-dir", help="Directory containing layer_*.npz stats."),
    prune_ratio: float = typer.Option(0.25, "--prune-ratio", "-r", help="Target average prune ratio [0, 1)."),
    output: Path = typer.Option(Path("plan.json"), "--output", "-o", help="Output plan JSON path."),
    schedule: Literal["uniform", "trapezoid", "custom"] = typer.Option("uniform", "--schedule"),
    solver: Literal["pgd", "scipy", "osqp"] = typer.Option("pgd", "--solver"),
    no_1swap: bool = typer.Option(False, "--no-1swap", help="Disable 1-swap discrete refinement."),
    no_super_experts: bool = typer.Option(False, "--no-super-experts", help="Disable Super Experts guard."),
    super_experts_out: Path | None = typer.Option(None, "--super-experts-out", help="Optional super_experts.json path."),
) -> None:
    """Solve HOPE QPs offline from cached stats and write a pruning plan JSON."""
    p_cfg = PruningConfig(
        target_prune_ratio=prune_ratio,
        schedule=schedule,
        qp_solver=solver,
        local_search_1swap=not no_1swap,
    )
    se_cfg = SuperExpertsConfig(enabled=not no_super_experts)

    plan, se = run_solve(
        stats_dir=stats_dir,
        pruning_config=p_cfg,
        super_experts_config=se_cfg,
        output_plan_path=output,
        super_experts_output_path=super_experts_out,
    )
    moe_specs = [s for s in plan.layers.values() if s.is_moe]
    orig_e = sum(s.orig_num_experts for s in moe_specs)
    kept_e = sum(s.kept_num_experts for s in moe_specs)
    console.print(
        f"[green]Solved HOPE plan[/green]: {orig_e} -> {kept_e} experts "
        f"(uniform={plan.is_uniform}, super_experts={len(se.records)}) -> {output}"
    )


@app.command("run")
def run_cmd(
    config: Path = typer.Option(..., "--config", "-c", help="Path to pruning YAML."),
    mode: Literal["sequential", "cached"] | None = typer.Option(None, "--mode", help="Override execution mode."),
    prune_ratio: float | None = typer.Option(None, "--prune-ratio", "-r", help="Override target prune ratio."),
    schedule: Literal["uniform", "trapezoid", "custom"] | None = typer.Option(None, "--schedule"),
    plan: Path | None = typer.Option(None, "--plan", help="Precomputed plan.json (for cached mode)."),
    stats_dir: Path | None = typer.Option(None, "--stats-dir", help="Cached stats directory."),
    output_dir: Path | None = typer.Option(None, "--output-dir", "-o", help="Override output directory."),
    batch_size: int | None = typer.Option(None, "--batch-size", help="Override batch size."),
    device: str | None = typer.Option(None, "--device", help="Override device (cuda/cpu)."),
    resume: bool | None = typer.Option(None, "--resume/--no-resume", help="Resume from cached completed layers."),
) -> None:
    """Run MoE pruning (sequential 2-pass or cached plan) and export standard HF safetensors."""
    cfg = PruneRunConfig.from_yaml(config)
    if mode is not None:
        cfg.execution.mode = mode
    if prune_ratio is not None:
        cfg.pruning.target_prune_ratio = prune_ratio
    if schedule is not None:
        cfg.pruning.schedule = schedule
    if plan is not None:
        cfg.plan_path = str(plan)
    if stats_dir is not None:
        cfg.stats_dir = str(stats_dir)
    if output_dir is not None:
        cfg.output_dir = str(output_dir)
    if batch_size is not None:
        cfg.execution.batch_size = batch_size
    if device is not None:
        cfg.execution.device = device
    if resume is not None:
        cfg.execution.resume = resume

    res = run_pruning(cfg)
    console.print(f"[green]Pruning finished ({res['mode']})[/green]")
    console.print(f"  Model : {res['model_dir']}")
    console.print(f"  Plan  : {res['plan_path']}")
    console.print(f"  Report: {res['report_path']}")


@app.command("inspect")
def inspect_cmd(
    run_dir: Path = typer.Argument(..., help="Pruning run directory containing plan.json."),
    fmt: Literal["table", "markdown", "json"] = typer.Option("table", "--format", "-f"),
) -> None:
    """Inspect pruned experts, Super Experts protection, and layer breakdown of a run."""
    data = summarize_run_dir(run_dir)
    plan = data["plan"]
    se = data["super_experts"]

    if fmt == "markdown":
        console.print(build_report_markdown(plan, super_experts=se, export_info=data.get("manifest")))
        return
    if fmt == "json":
        payload = {
            "model_id": plan.model_id,
            "model_type": plan.model_type,
            "is_uniform": plan.is_uniform,
            "super_experts": len(se.records) if se else 0,
            "layers": {
                str(l): {
                    "is_moe": s.is_moe,
                    "orig": s.orig_num_experts,
                    "kept": s.kept_num_experts,
                    "pruned": len(s.prune_indices),
                    "protected": s.protected_indices,
                    "dead": s.dead_pruned_indices,
                    "objective": s.objective_value,
                }
                for l, s in sorted(plan.layers.items())
            },
        }
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    table = Table(title=f"prune-lab inspect: {plan.model_id} ({plan.schedule}, uniform={plan.is_uniform})")
    table.add_column("Layer", justify="right")
    table.add_column("Type")
    table.add_column("Orig E", justify="right")
    table.add_column("Kept E", justify="right")
    table.add_column("Pruned", justify="right")
    table.add_column("Protected", justify="right")
    table.add_column("Dead", justify="right")
    table.add_column("QP Obj", justify="right")

    for l in sorted(plan.layers.keys()):
        s = plan.layers[l]
        if not s.is_moe:
            table.add_row(str(l), "Dense", "-", "-", "-", "-", "-", "-")
        else:
            table.add_row(
                str(l),
                "MoE",
                str(s.orig_num_experts),
                str(s.kept_num_experts),
                str(len(s.prune_indices)),
                str(len(s.protected_indices)),
                str(len(s.dead_pruned_indices)),
                f"{s.objective_value:.3e}",
            )
    console.print(table)
    if se and se.records:
        console.print(f"Super Experts protected: {len(se.records)} (global_max={se.global_max:.3f})")


@app.command("verify")
def verify_cmd(
    orig: str | None = typer.Option(None, "--orig", help="Original model path/ID (for zero-prune check)."),
    pruned: str = typer.Option(..., "--pruned", help="Pruned model path or served model name."),
    zero_prune_check: bool = typer.Option(False, "--zero-prune-check", help="Run layer-by-layer logit equivalence check."),
    calibration_data: Path | None = typer.Option(None, "--calibration-data", help="Calibration Parquet for probe inputs."),
    num_samples: int = typer.Option(4, "--num-samples", help="Number of probe sequences for logit check."),
    atol: float = typer.Option(1e-4, "--atol", help="Max absolute logit tolerance."),
    smoke: bool = typer.Option(False, "--smoke", help="Run multifaceted smoke generation prompts."),
    api_base: str | None = typer.Option(None, "--api-base", help="OpenAI-compatible API base URL (vLLM / llama.cpp)."),
    prompts: Path | None = typer.Option(None, "--prompts", help="Optional custom smoke prompts YAML."),
    device: str = typer.Option("cuda", "--device"),
    dtype: str = typer.Option("bfloat16", "--dtype"),
) -> None:
    """Verify pruned model via low-VRAM zero-prune logit check and/or multifaceted smoke prompts."""
    if not zero_prune_check and not smoke:
        raise typer.BadParameter("Specify at least one of --zero-prune-check or --smoke")

    if zero_prune_check:
        if not orig:
            raise typer.BadParameter("--orig is required with --zero-prune-check")
        if calibration_data:
            ds = CalibrationDataset(calibration_data)
            probes = [ds.input_ids[i][:256] for i in range(min(num_samples, len(ds)))]
        else:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(pruned)
            sample_texts = [
                "Mixture-of-Experts models activate a sparse subset of experts per token.",
                "def fibonacci(n: int) -> int:\n    return n if n <= 1 else fibonacci(n-1) + fibonacci(n-2)",
                "静かな冬の夜に、遠方の駅のホームで最終列車を待っていた。",
            ][:num_samples]
            probes = [tok.encode(t, add_special_tokens=True) for t in sample_texts]

        res = verify_zero_prune_equivalence(
            orig_model_id=orig,
            pruned_model_id=pruned,
            input_ids_list=probes,
            device_str=device,
            dtype_str=dtype,
            atol=atol,
        )
        status = "[green]PASS[/green]" if res["passed"] else "[red]FAIL[/red]"
        console.print(
            f"Zero-prune check: {status} | max_abs_diff={res['max_abs_diff']:.3e} "
            f"(atol={atol:.1e}), mean_abs_diff={res['mean_abs_diff']:.3e}, "
            f"argmax_match={res['argmax_match_rate'] * 100:.2f}%"
        )
        if not res["passed"]:
            raise typer.Exit(code=1)

    if smoke:
        outputs = run_smoke_eval(
            pruned,
            prompts_path=prompts,
            api_base=api_base,
            device=device,
            dtype=dtype,
        )
        for item in outputs:
            warn = " [red](UTF-8 replacement char detected!)[/red]" if item["has_replacement_char"] else ""
            console.rule(f"{item['id']} ({item['category']}){warn}")
            console.print(item["output"])
