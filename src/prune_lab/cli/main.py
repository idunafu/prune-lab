"""Typer CLI for prune-lab (prepare-data, calibrate, solve, run, inspect, verify)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import typer
from rich.console import Console
from rich.table import Table

from prune_lab.config.data_config import DataPrepConfig
from prune_lab.config.eval_config import ApiEvalConfig
from prune_lab.config.prune_config import PruneRunConfig, PruningConfig, SuperExpertsConfig
from prune_lab.config.recover_config import LoRAKDConfig, RouterKDConfig, TeacherCacheConfig
from prune_lab.data.dataset import CalibrationDataset, prepare_calibration_dataset
from prune_lab.engine.runner import run_calibrate, run_pruning, run_solve
from prune_lab.eval.api_runner import run_api_eval
from prune_lab.eval.ppl_kl import build_teacher_cache, evaluate_ppl_kl
from prune_lab.eval.report import build_comparison_markdown, build_ppl_kl_markdown
from prune_lab.export.report import build_report_markdown, summarize_run_dir
from prune_lab.recover.lora_kd import merge_lora_to_checkpoint, run_lora_kd
from prune_lab.recover.router_kd import apply_routers_to_checkpoint, run_router_kd
from prune_lab.recover.teacher_cache import build_offline_teacher_cache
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


@app.command("eval")
def eval_cmd(
    mode: Literal["ppl", "teacher-cache", "api", "compare"] = typer.Option(
        "ppl",
        "--mode",
        "-m",
        help="Evaluation mode: ppl (Tier 1 streaming), teacher-cache, api (Tier 2 server), or compare.",
    ),
    config: Path | None = typer.Option(None, "--config", "-c", help="YAML config for API eval mode."),
    orig: str | None = typer.Option(None, "--orig", help="Original model path/ID (for ppl / teacher-cache)."),
    pruned: str | None = typer.Option(None, "--pruned", help="Pruned model path/ID (for ppl mode)."),
    eval_data: Path | None = typer.Option(None, "--eval-data", help="Held-out Parquet dataset for Tier 1 PPL/KL."),
    teacher_cache: Path | None = typer.Option(None, "--teacher-cache", help="Reusable teacher Top-K .npz cache."),
    top_k: int = typer.Option(64, "--top-k", help="Top-K logprobs cached for KL approximation."),
    masked_only: bool = typer.Option(False, "--masked-only", help="Compute PPL/KL only on assistant_mask==1 tokens."),
    batch_size: int = typer.Option(8, "--batch-size", help="Batch size for Tier 1 streaming eval."),
    device: str = typer.Option("cuda", "--device"),
    dtype: str = typer.Option("bfloat16", "--dtype"),
    api_base: str | None = typer.Option(None, "--api-base", help="OpenAI-compatible API URL (llama-server / vLLM)."),
    model: str | None = typer.Option(None, "--model", help="Served model name for API eval."),
    concurrency: int | None = typer.Option(None, "--concurrency", help="Concurrent requests for API eval."),
    output_dir: Path | None = typer.Option(None, "--output-dir", "-o", help="Output directory for eval results."),
    base_json: Path | None = typer.Option(None, "--base", help="Baseline eval_results.json (for compare mode)."),
    candidate_json: Path | None = typer.Option(None, "--candidate", help="Candidate eval_results.json (for compare mode)."),
) -> None:
    """Run lightweight Tier 1 (PPL/KL) or Tier 2 (API) benchmarks, or compare two eval runs."""
    if mode == "compare":
        if not base_json or not candidate_json:
            raise typer.BadParameter("--base and --candidate are required for --mode compare")
        md = build_comparison_markdown(base_json, candidate_json)
        console.print(md)
        return

    if mode == "teacher-cache":
        if not orig or not eval_data or not teacher_cache:
            raise typer.BadParameter("--orig, --eval-data, and --teacher-cache are required for --mode teacher-cache")
        out = build_teacher_cache(
            orig_model_id=orig,
            eval_data_path=eval_data,
            cache_path=teacher_cache,
            top_k=top_k,
            batch_size=batch_size,
            device_str=device,
            dtype_str=dtype,
        )
        console.print(f"[green]Teacher cache saved[/green]: {out}")
        return

    if mode == "ppl":
        if not pruned or not eval_data:
            raise typer.BadParameter("--pruned and --eval-data are required for --mode ppl")
        out_dir = output_dir or Path("runs/eval_ppl")
        out_dir.mkdir(parents=True, exist_ok=True)
        res = evaluate_ppl_kl(
            pruned_model_id=pruned,
            eval_data_path=eval_data,
            orig_model_id=orig,
            teacher_cache_path=teacher_cache,
            output_json_path=out_dir / "eval_results.json",
            top_k=top_k,
            batch_size=batch_size,
            device_str=device,
            dtype_str=dtype,
            masked_only=masked_only,
        )
        md = build_ppl_kl_markdown(res)
        (out_dir / "eval_report.md").write_text(md, encoding="utf-8")
        console.print(md)
        console.print(f"[green]Saved[/green] {out_dir / 'eval_results.json'} & eval_report.md")
        return

    if mode == "api":
        cfg = ApiEvalConfig.from_yaml(config) if config else ApiEvalConfig()
        if api_base is not None:
            cfg.api_base = api_base
        if model is not None:
            cfg.model = model
        if concurrency is not None:
            cfg.concurrency = concurrency
        if output_dir is not None:
            cfg.output_dir = str(output_dir)

        res = run_api_eval(cfg)
        table = Table(title=f"Tier 2 API Eval: {res['model']} (Macro Avg: {res['macro_average'] * 100:.2f}%)")
        table.add_column("Task")
        table.add_column("Count", justify="right")
        table.add_column("Score", justify="right")
        table.add_column("Empty Final", justify="right")
        table.add_column("Mean Latency", justify="right")
        for tname, stats in res["tasks"].items():
            table.add_row(
                tname,
                str(stats["count"]),
                f"{stats['score'] * 100:.2f}%",
                f"{stats['empty_final_rate'] * 100:.1f}%",
                f"{stats['mean_latency_s']:.2f}s",
            )
        console.print(table)
        console.print(f"[green]Saved[/green] {Path(cfg.output_dir) / 'eval_report.md'}")
        return


@app.command("recover-cache")
def recover_cache_cmd(
    orig: str = typer.Option(..., "--orig", help="Original unpruned teacher model path/ID."),
    data: Path = typer.Option(..., "--data", "-d", help="Recovery dataset Parquet path."),
    cache_dir: Path = typer.Option(..., "--cache-dir", "-o", help="Output memmap teacher cache directory."),
    mode: Literal["streaming", "direct"] = typer.Option(
        "streaming", "--mode", "-m", help="Teacher forward mode: streaming (32GB GPU) or direct (80-96GB GPU)."
    ),
    top_k: int = typer.Option(64, "--top-k", help="Top-K logprobs to store per target token."),
    temperature: float = typer.Option(1.0, "--temperature", help="Distillation softmax temperature."),
    batch_size: int = typer.Option(4, "--batch-size", help="Batch size for teacher forward."),
    max_seq_len: int | None = typer.Option(2048, "--max-seq-len", help="Max sequence length per sample."),
    activation_backend: Literal["ram", "memmap"] = typer.Option("ram", "--activation-backend"),
    device: str = typer.Option("cuda", "--device"),
    dtype: Literal["bfloat16", "float16"] = typer.Option("bfloat16", "--dtype"),
) -> None:
    """Build scalable memmap Top-K teacher logit cache for Stage 1 Router KD / Stage 2 LoRA KD."""
    cfg = TeacherCacheConfig(
        orig_model_id=orig,
        data_path=str(data),
        cache_dir=str(cache_dir),
        mode=mode,
        top_k=top_k,
        temperature=temperature,
        batch_size=batch_size,
        max_seq_len=max_seq_len,
        activation_backend=activation_backend,
        device=device,
        dtype=dtype,
    )
    out = build_offline_teacher_cache(cfg)
    console.print(f"[green]Offline teacher cache built[/green]: {out}")


@app.command("recover-router")
def recover_router_cmd(
    config: Path | None = typer.Option(None, "--config", "-c", help="Optional Router KD YAML config."),
    student: str | None = typer.Option(None, "--student", help="Pruned student model dir (BF16 or FP8 [64,64])."),
    data: Path | None = typer.Option(None, "--data", "-d", help="Recovery dataset Parquet path."),
    teacher_cache: Path | None = typer.Option(None, "--teacher-cache", help="Offline teacher cache directory."),
    output_dir: Path | None = typer.Option(None, "--output-dir", "-o", help="Output directory for routers & logs."),
    student_mode: Literal["bf16", "fp8_b64"] | None = typer.Option(None, "--student-mode"),
    epochs: int | None = typer.Option(None, "--epochs"),
    batch_size: int | None = typer.Option(None, "--batch-size"),
    grad_accum: int | None = typer.Option(None, "--grad-accum"),
    lr: float | None = typer.Option(None, "--lr"),
    max_seq_len: int | None = typer.Option(None, "--max-seq-len"),
    loss_mask: Literal["all", "assistant_only"] | None = typer.Option(None, "--loss-mask"),
    ce_alpha: float | None = typer.Option(None, "--ce-alpha"),
    device: str | None = typer.Option(None, "--device"),
) -> None:
    """Run Stage 1 Router Knowledge Distillation (updates only `mlp.gate.weight`)."""
    if config is not None:
        cfg = RouterKDConfig.from_yaml(config)
    else:
        if not student or not data or not teacher_cache:
            raise typer.BadParameter("Provide --config or all of --student, --data, --teacher-cache")
        cfg = RouterKDConfig(
            student_model_dir=student,
            data_path=str(data),
            teacher_cache_dir=str(teacher_cache),
        )
    if student is not None:
        cfg.student_model_dir = student
    if data is not None:
        cfg.data_path = str(data)
    if teacher_cache is not None:
        cfg.teacher_cache_dir = str(teacher_cache)
    if output_dir is not None:
        cfg.output_dir = str(output_dir)
    if student_mode is not None:
        cfg.student_mode = student_mode
    if epochs is not None:
        cfg.epochs = epochs
    if batch_size is not None:
        cfg.batch_size = batch_size
    if grad_accum is not None:
        cfg.grad_accum_steps = grad_accum
    if lr is not None:
        cfg.learning_rate = lr
    if max_seq_len is not None:
        cfg.max_seq_len = max_seq_len
    if loss_mask is not None:
        cfg.loss_mask = loss_mask
    if ce_alpha is not None:
        cfg.ce_alpha = ce_alpha
    if device is not None:
        cfg.device = device

    summary = run_router_kd(cfg)
    console.print(
        f"[green]Router KD complete[/green] in {summary['elapsed_seconds']:.1f}s | "
        f"KL: {summary['initial_kl']} -> {summary['final_kl']} | "
        f"mean_drift={summary['mean_router_rel_drift']:.4f} | "
        f"routers={summary['routers_path']}"
    )


@app.command("apply-routers")
def apply_routers_cmd(
    src: Path = typer.Option(..., "--src", help="Source pruned HF checkpoint directory (BF16 or FP8)."),
    routers: Path = typer.Option(..., "--routers", help="Calibrated routers.safetensors from recover-router."),
    dst: Path = typer.Option(..., "--dst", "-o", help="Destination HF checkpoint directory."),
) -> None:
    """Apply calibrated `routers.safetensors` into a BF16 or FP8 checkpoint (rewriting only gate weights)."""
    out = apply_routers_to_checkpoint(src_model_dir=src, routers_path=routers, dst_model_dir=dst)
    console.print(f"[green]Applied calibrated routers[/green] -> {out}")


@app.command("recover-lora")
def recover_lora_cmd(
    config: Path | None = typer.Option(None, "--config", "-c", help="Optional Stage 2 LoRA KD YAML config."),
    student: str | None = typer.Option(None, "--student", help="Student model path/ID (pruned or unpruned+--plan)."),
    plan: Path | None = typer.Option(None, "--plan", help="Optional HOPE plan.json for on-the-fly CPU slicing."),
    init_routers: Path | None = typer.Option(None, "--init-routers", help="Optional Stage 1 routers.safetensors."),
    data: Path | None = typer.Option(None, "--data", "-d", help="Recovery dataset Parquet path."),
    teacher_cache: Path | None = typer.Option(None, "--teacher-cache", help="Offline teacher cache directory."),
    output_dir: Path | None = typer.Option(None, "--output-dir", "-o", help="Output directory for LoRA adapter & logs."),
    student_mode: Literal["bf16", "fp8_b64"] | None = typer.Option(None, "--student-mode"),
    lr_schedule: Literal["cosine", "wsd"] | None = typer.Option(None, "--lr-schedule"),
    epochs: int | None = typer.Option(None, "--epochs"),
    batch_size: int | None = typer.Option(None, "--batch-size"),
    grad_accum: int | None = typer.Option(None, "--grad-accum"),
    lr_lora: float | None = typer.Option(None, "--lr-lora"),
    lr_router: float | None = typer.Option(None, "--lr-router"),
    max_seq_len: int | None = typer.Option(None, "--max-seq-len"),
    ce_alpha: float | None = typer.Option(None, "--ce-alpha"),
    loss_mask: Literal["all", "assistant_only"] | None = typer.Option(None, "--loss-mask"),
    device: str | None = typer.Option(None, "--device"),
) -> None:
    """Run Stage 2 Attention + Remaining Experts LoRA KD+CE recovery training."""
    if config is not None:
        cfg = LoRAKDConfig.from_yaml(config)
    else:
        if not student or not data or not teacher_cache:
            raise typer.BadParameter("Provide --config or all of --student, --data, --teacher-cache")
        cfg = LoRAKDConfig(
            student_model_dir=student,
            data_path=str(data),
            teacher_cache_dir=str(teacher_cache),
        )
    if student is not None:
        cfg.student_model_dir = student
    if plan is not None:
        cfg.plan_path = str(plan)
    if init_routers is not None:
        cfg.init_routers_path = str(init_routers)
    if data is not None:
        cfg.data_path = str(data)
    if teacher_cache is not None:
        cfg.teacher_cache_dir = str(teacher_cache)
    if output_dir is not None:
        cfg.output_dir = str(output_dir)
    if student_mode is not None:
        cfg.student_mode = student_mode
    if lr_schedule is not None:
        cfg.lr_schedule = lr_schedule
    if epochs is not None:
        cfg.epochs = epochs
    if batch_size is not None:
        cfg.batch_size = batch_size
    if grad_accum is not None:
        cfg.grad_accum_steps = grad_accum
    if lr_lora is not None:
        cfg.lr_lora = lr_lora
    if lr_router is not None:
        cfg.lr_router = lr_router
    if max_seq_len is not None:
        cfg.max_seq_len = max_seq_len
    if ce_alpha is not None:
        cfg.ce_alpha = ce_alpha
    if loss_mask is not None:
        cfg.loss_mask = loss_mask
    if device is not None:
        cfg.device = device

    summary = run_lora_kd(cfg)
    console.print(
        f"[green]Stage 2 LoRA KD complete[/green] in {summary['elapsed_seconds']:.1f}s | "
        f"loss: {summary['initial_loss']} -> {summary['final_loss']} "
        f"(KL {summary['initial_kl']} -> {summary['final_kl']}, CE {summary['initial_ce']} -> {summary['final_ce']}) | "
        f"adapter={summary['adapter_path']}"
    )


@app.command("merge-lora")
def merge_lora_cmd(
    src: Path = typer.Option(..., "--src", help="Source BF16 pruned HF checkpoint directory."),
    adapter: Path = typer.Option(..., "--adapter", help="Stage 2 adapter directory containing lora_adapter.safetensors."),
    dst: Path = typer.Option(..., "--dst", "-o", help="Destination merged BF16 HF checkpoint directory."),
) -> None:
    """Merge Stage 2 LoRA adapter (+ updated routers) into a BF16 pruned HF checkpoint."""
    out = merge_lora_to_checkpoint(src_model_dir=src, adapter_dir=adapter, dst_model_dir=dst)
    console.print(f"[green]Merged Stage 2 LoRA into BF16 checkpoint[/green] -> {out}")


if __name__ == "__main__":
    app()
