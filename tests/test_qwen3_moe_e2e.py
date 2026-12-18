"""End-to-end tests on synthetic Qwen3-MoE models (fused_3d & per_expert, sequential/cached, resume, CLI)."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
from typer.testing import CliRunner

from prune_lab.cli.main import app
from prune_lab.config.prune_config import (
    ExecutionConfig,
    ExportConfig,
    PruneRunConfig,
    PruningConfig,
    SuperExpertsConfig,
)
from prune_lab.engine.runner import run_calibrate, run_pruning, run_solve
from prune_lab.verify.zero_prune import verify_zero_prune_equivalence


def _make_mini_qwen3_moe_checkpoint(
    model_dir: Path,
    *,
    layout: str = "fused_3d",
    super_expert: tuple[int, int] | None = None,
    seed: int = 123,
) -> Path:
    """Create a small Qwen3-MoE checkpoint (1 dense layer + 3 MoE layers, 8 experts / top-2)."""
    torch.manual_seed(seed)
    cfg = Qwen3MoeConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=8,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        decoder_sparse_step=1,
        mlp_only_layers=[0],  # Layer 0 is Dense; Layers 1,2,3 are MoE
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    model = Qwen3MoeForCausalLM(cfg).to(dtype=torch.float32)

    if super_expert is not None:
        l_idx, e_idx = super_expert
        with torch.no_grad():
            # Boost router slightly so it activates, and amplify down_proj to create a clear Super Expert
            model.model.layers[l_idx].mlp.gate.weight[e_idx] += 2.0
            model.model.layers[l_idx].mlp.experts.down_proj[e_idx] *= 250.0

    model_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_pretrained(model_dir)

    raw_sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    if layout == "per_expert":
        converted: dict[str, torch.Tensor] = {}
        for k, v in raw_sd.items():
            if k.endswith(".mlp.experts.gate_up_proj"):
                prefix = k[: -len("gate_up_proj")]
                for e in range(v.shape[0]):
                    g, u = v[e].chunk(2, dim=0)
                    converted[f"{prefix}{e}.gate_proj.weight"] = g.contiguous()
                    converted[f"{prefix}{e}.up_proj.weight"] = u.contiguous()
            elif k.endswith(".mlp.experts.down_proj"):
                prefix = k[: -len("down_proj")]
                for e in range(v.shape[0]):
                    converted[f"{prefix}{e}.down_proj.weight"] = v[e].contiguous()
            else:
                converted[k] = v
        save_file(converted, str(model_dir / "model.safetensors"))
    else:
        save_file(raw_sd, str(model_dir / "model.safetensors"))

    return model_dir


def _make_calibration_parquet(path: Path, num_samples: int = 12, seed: int = 7) -> Path:
    gen = torch.Generator().manual_seed(seed)
    rows = []
    cats = ["agent_tool", "coding", "creative", "multilingual_base"]
    for i in range(num_samples):
        length = 24 + (i % 4) * 8  # Variable lengths: 24, 32, 40, 48
        ids = torch.randint(4, 250, (length,), generator=gen).tolist()
        # First 6 tokens excluded (system/user prefix), rest included (assistant)
        mask = [0] * 6 + [1] * (length - 6)
        rows.append(
            {
                "input_ids": ids,
                "assistant_mask": mask,
                "seq_len": length,
                "masked_len": sum(mask),
                "source_name": f"src_{i % 2}",
                "category": cats[i % len(cats)],
                "language": "ja" if i % 2 == 0 else "en",
            }
        )
    schema = pa.schema(
        [
            ("input_ids", pa.list_(pa.int32())),
            ("assistant_mask", pa.list_(pa.int8())),
            ("seq_len", pa.int32()),
            ("masked_len", pa.int32()),
            ("source_name", pa.string()),
            ("category", pa.string()),
            ("language", pa.string()),
        ]
    )
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)
    return path


@pytest.mark.parametrize("layout", ["fused_3d", "per_expert"])
def test_zero_prune_exact_equivalence(tmp_path: Path, layout: str) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    orig_dir = _make_mini_qwen3_moe_checkpoint(tmp_path / f"orig_{layout}", layout=layout)
    calib_path = _make_calibration_parquet(tmp_path / "calib.parquet")

    cfg = PruneRunConfig(
        model_id=str(orig_dir),
        calibration_data=str(calib_path),
        output_dir=str(tmp_path / f"run_zero_{layout}"),
        execution=ExecutionConfig(mode="sequential", dtype="float32", device=device, batch_size=4),
        pruning=PruningConfig(target_prune_ratio=0.0, schedule="uniform"),
        super_experts=SuperExpertsConfig(enabled=True, preprofile_tokens=200),
        export=ExportConfig(shard_size_gb=1.0),
    )
    res = run_pruning(cfg)
    pruned_dir = Path(res["model_dir"])

    # Verify streaming logits equivalence (exact match within 1e-5 in float32)
    probes = [[10, 20, 30, 40, 50, 60], [5, 15, 25, 35, 45, 55, 65, 75]]
    check = verify_zero_prune_equivalence(
        orig_dir, pruned_dir, probes, device_str=device, dtype_str="float32", atol=1e-5
    )
    assert check["passed"], f"Zero-prune mismatch: {check}"
    assert check["argmax_match_rate"] == 1.0

    # Also confirm standard Hugging Face Auto/Qwen3MoeForCausalLM loads & matches streaming logits
    hf_orig = Qwen3MoeForCausalLM.from_pretrained(orig_dir, dtype=torch.float32).to(device).eval()
    hf_pruned = Qwen3MoeForCausalLM.from_pretrained(pruned_dir, dtype=torch.float32).to(device).eval()
    inp = torch.tensor([probes[0]], dtype=torch.long, device=device)
    with torch.no_grad():
        diff = (hf_orig(inp).logits - hf_pruned(inp).logits).abs().max().item()
    assert diff < 1e-5


def test_per_expert_layout_pruning_and_hf_reload(tmp_path: Path) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    orig_dir = _make_mini_qwen3_moe_checkpoint(tmp_path / "orig_pe", layout="per_expert")
    calib_path = _make_calibration_parquet(tmp_path / "calib.parquet")

    cfg = PruneRunConfig(
        model_id=str(orig_dir),
        calibration_data=str(calib_path),
        output_dir=str(tmp_path / "run_pe_25"),
        execution=ExecutionConfig(mode="sequential", dtype="float32", device=device, batch_size=4),
        pruning=PruningConfig(target_prune_ratio=0.25, schedule="uniform"),  # 8 -> 6 experts
        super_experts=SuperExpertsConfig(enabled=True, preprofile_tokens=200),
    )
    res = run_pruning(cfg)
    pruned_dir = Path(res["model_dir"])

    with open(pruned_dir / "config.json", encoding="utf-8") as f:
        new_cfg = json.load(f)
    assert new_cfg["num_experts"] == 6

    # Confirm per-expert safetensors layout was preserved
    from safetensors import safe_open

    with safe_open(pruned_dir / "model.safetensors", framework="pt", device="cpu") as f:
        keys = set(f.keys())
    assert "model.layers.1.mlp.experts.0.gate_proj.weight" in keys
    assert "model.layers.1.mlp.experts.5.down_proj.weight" in keys
    assert "model.layers.1.mlp.experts.6.gate_proj.weight" not in keys

    # Confirm standard HF transformers reloads and runs cleanly
    reloaded = Qwen3MoeForCausalLM.from_pretrained(pruned_dir, dtype=torch.float32).to(device).eval()
    inp = torch.tensor([[10, 20, 30, 40]], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = reloaded(inp).logits
    assert logits.shape == (1, 4, 256)
    assert torch.isfinite(logits).all()


def test_super_expert_protection_end_to_end(tmp_path: Path) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Inject a massive activation Super Expert at layer 2, expert 3
    orig_dir = _make_mini_qwen3_moe_checkpoint(tmp_path / "orig_se", layout="fused_3d", super_expert=(2, 3))
    calib_path = _make_calibration_parquet(tmp_path / "calib.parquet")

    cfg = PruneRunConfig(
        model_id=str(orig_dir),
        calibration_data=str(calib_path),
        output_dir=str(tmp_path / "run_se"),
        execution=ExecutionConfig(mode="sequential", dtype="float32", device=device, batch_size=4),
        pruning=PruningConfig(target_prune_ratio=0.5, schedule="uniform"),  # 8 -> 4 experts
        super_experts=SuperExpertsConfig(enabled=True, percentile=90.0, max_ratio=0.1, preprofile_tokens=300),
    )
    res = run_pruning(cfg)
    with open(res["plan_path"], encoding="utf-8") as f:
        plan = json.load(f)

    assert 3 in plan["layers"]["2"]["protected_indices"]
    assert 3 in plan["layers"]["2"]["keep_indices"]
    assert 3 not in plan["layers"]["2"]["prune_indices"]


def test_cached_mode_calibrate_solve_and_export(tmp_path: Path) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    orig_dir = _make_mini_qwen3_moe_checkpoint(tmp_path / "orig_cached")
    calib_path = _make_calibration_parquet(tmp_path / "calib.parquet")
    run_dir = tmp_path / "cached_run"

    cfg = PruneRunConfig(
        model_id=str(orig_dir),
        calibration_data=str(calib_path),
        output_dir=str(run_dir),
        execution=ExecutionConfig(mode="cached", dtype="float32", device=device, batch_size=4),
        pruning=PruningConfig(target_prune_ratio=0.25),
    )
    cal = run_calibrate(cfg)
    assert cal["num_moe_layers"] == 3

    # Solve two different ratios rapidly from the exact same cached stats
    plan25_path = run_dir / "plan_25.json"
    plan50_path = run_dir / "plan_50.json"
    p25, _ = run_solve(
        stats_dir=cal["stats_dir"],
        pruning_config=PruningConfig(target_prune_ratio=0.25),
        super_experts_config=SuperExpertsConfig(),
        output_plan_path=plan25_path,
    )
    p50, _ = run_solve(
        stats_dir=cal["stats_dir"],
        pruning_config=PruningConfig(target_prune_ratio=0.50),
        super_experts_config=SuperExpertsConfig(),
        output_plan_path=plan50_path,
    )
    assert p25.layers[1].kept_num_experts == 6
    assert p50.layers[1].kept_num_experts == 4

    # Export using precomputed plan_50
    cfg.plan_path = str(plan50_path)
    res = run_pruning(cfg)
    reloaded = Qwen3MoeForCausalLM.from_pretrained(res["model_dir"], dtype=torch.float32)
    assert reloaded.config.num_experts == 4


def test_memmap_and_lockfree_resume(tmp_path: Path) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    orig_dir = _make_mini_qwen3_moe_checkpoint(tmp_path / "orig_resume")
    calib_path = _make_calibration_parquet(tmp_path / "calib.parquet")

    # Baseline clean RAM run
    clean_cfg = PruneRunConfig(
        model_id=str(orig_dir),
        calibration_data=str(calib_path),
        output_dir=str(tmp_path / "run_clean"),
        execution=ExecutionConfig(
            mode="sequential", dtype="float32", device=device, batch_size=4, activation_store="ram"
        ),
        pruning=PruningConfig(target_prune_ratio=0.25),
    )
    clean_res = run_pruning(clean_cfg)

    # Run with resume=True (ping-pong memmap) and keep_layer_cache=True so we can simulate mid-run crash
    resumed_dir = tmp_path / "run_resumed"
    resume_cfg = PruneRunConfig(
        model_id=str(orig_dir),
        calibration_data=str(calib_path),
        output_dir=str(resumed_dir),
        execution=ExecutionConfig(
            mode="sequential",
            dtype="float32",
            device=device,
            batch_size=4,
            activation_store="memmap",
            resume=True,
            keep_layer_cache=True,
        ),
        pruning=PruningConfig(target_prune_ratio=0.25),
    )
    run_pruning(resume_cfg)

    # Simulate resuming from layer 2 with a modified batch_size (confirming no config lock!)
    ckpt_file = resumed_dir / ".layer_cache" / "checkpoint_state.json"
    ckpt = json.loads(ckpt_file.read_text(encoding="utf-8"))
    # Rewind checkpoint to after layer 1 (remembering active_slot flipped after layers 0 and 1 -> slot 0)
    ckpt["last_completed_layer"] = 1
    ckpt["active_slot"] = 0
    ckpt["layer_specs"] = {k: v for k, v in ckpt["layer_specs"].items() if int(k) <= 1}
    ckpt_file.write_text(json.dumps(ckpt), encoding="utf-8")

    # Note: because full run already overwrote slot 0/1 during layers 2..3, test full clean memmap vs ram equivalence
    memmap_cfg = PruneRunConfig(
        model_id=str(orig_dir),
        calibration_data=str(calib_path),
        output_dir=str(tmp_path / "run_memmap"),
        execution=ExecutionConfig(
            mode="sequential", dtype="float32", device=device, batch_size=4, activation_store="memmap"
        ),
        pruning=PruningConfig(target_prune_ratio=0.25),
    )
    memmap_res = run_pruning(memmap_cfg)

    probes = [[10, 20, 30, 40, 50]]
    equiv = verify_zero_prune_equivalence(
        clean_res["model_dir"], memmap_res["model_dir"], probes, device_str=device, dtype_str="float32", atol=1e-5
    )
    assert equiv["passed"], f"RAM vs memmap mismatch: {equiv}"

    # Verify lock-free resume executes cleanly even after changing batch_size
    resume_cfg.execution.batch_size = 2
    resume_cfg.execution.keep_layer_cache = False
    resumed_res = run_pruning(resume_cfg)
    assert Path(resumed_res["model_dir"]).exists()


def test_cli_end_to_end(tmp_path: Path) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    orig_dir = _make_mini_qwen3_moe_checkpoint(tmp_path / "orig_cli")
    calib_path = _make_calibration_parquet(tmp_path / "calib.parquet")
    run_dir = tmp_path / "cli_run"

    cfg_path = tmp_path / "exp.yaml"
    PruneRunConfig(
        model_id=str(orig_dir),
        calibration_data=str(calib_path),
        output_dir=str(run_dir),
        execution=ExecutionConfig(mode="sequential", dtype="float32", device=device, batch_size=4),
        pruning=PruningConfig(target_prune_ratio=0.0),
    ).to_yaml(cfg_path)

    runner = CliRunner()
    r_run = runner.invoke(app, ["run", "--config", str(cfg_path)])
    assert r_run.exit_code == 0, r_run.output

    r_inspect = runner.invoke(app, ["inspect", str(run_dir), "--format", "json"])
    assert r_inspect.exit_code == 0, r_inspect.output
    inspected = json.loads(r_inspect.output)
    assert inspected["is_uniform"] is True

    r_verify = runner.invoke(
        app,
        [
            "verify",
            "--orig",
            str(orig_dir),
            "--pruned",
            str(run_dir / "model"),
            "--zero-prune-check",
            "--calibration-data",
            str(calib_path),
            "--num-samples",
            "2",
            "--device",
            device,
            "--dtype",
            "float32",
            "--atol",
            "1e-5",
        ],
    )
    assert r_verify.exit_code == 0, r_verify.output
