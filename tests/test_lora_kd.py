"""Unit tests for Stage 2 Attention + 96-Experts LoRA KD+CE, on-the-fly slicing, and exact merge."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file, save_file
from transformers.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM

from prune_lab.config.recover_config import LoRAKDConfig, TeacherCacheConfig
from prune_lab.recover.lora_kd import compute_lr_multiplier, merge_lora_to_checkpoint, run_lora_kd
from prune_lab.recover.lora_student import load_student_for_lora_kd
from prune_lab.recover.teacher_cache import build_offline_teacher_cache


def _build_tiny_qwen3_moe_pair(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """Create tiny 8-expert teacher, 6-expert per-expert-safetensors pruned model, plan.json, and dataset."""
    torch.manual_seed(7)
    orig_dir = tmp_path / "orig_model"
    pruned_dir = tmp_path / "pruned_model"
    orig_dir.mkdir()
    pruned_dir.mkdir()

    cfg = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=8,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        decoder_sparse_step=1,
        mlp_only_layers=[],
        tie_word_embeddings=False,
    )
    teacher = Qwen3MoeForCausalLM(cfg)
    teacher.eval()
    teacher.save_pretrained(orig_dir, safe_serialization=True)

    # Build uniform 8 -> 6 pruning plan
    keep_by_layer = {0: [0, 1, 2, 4, 5, 7], 1: [0, 2, 3, 4, 6, 7]}
    plan = {
        "model_type": "qwen3_moe",
        "method": "hope",
        "schedule": "uniform",
        "replacement_mode": "physical_slice",
        "target_prune_ratio": 0.25,
        "is_uniform": True,
        "layers": {
            str(l): {
                "layer_idx": l,
                "is_moe": True,
                "orig_num_experts": 8,
                "keep_indices": keep_by_layer[l],
            }
            for l in range(2)
        },
    }
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")

    # Export pruned checkpoint using per-expert safetensors keys (exact format of prune-lab exporter!)
    sd = teacher.state_dict()
    pruned_sd: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if ".mlp.gate.weight" in k:
            l_idx = int(k.split(".")[2])
            keep_t = torch.tensor(keep_by_layer[l_idx], dtype=torch.long)
            pruned_sd[k] = v.index_select(0, keep_t).contiguous()
        elif ".mlp.experts.gate_up_proj" in k:
            l_idx = int(k.split(".")[2])
            for new_e, old_e in enumerate(keep_by_layer[l_idx]):
                gu = v[old_e]  # (2*I, H)
                pruned_sd[f"model.layers.{l_idx}.mlp.experts.{new_e}.gate_proj.weight"] = gu[:64].contiguous()
                pruned_sd[f"model.layers.{l_idx}.mlp.experts.{new_e}.up_proj.weight"] = gu[64:].contiguous()
        elif ".mlp.experts.down_proj" in k:
            l_idx = int(k.split(".")[2])
            for new_e, old_e in enumerate(keep_by_layer[l_idx]):
                pruned_sd[f"model.layers.{l_idx}.mlp.experts.{new_e}.down_proj.weight"] = v[old_e].contiguous()
        else:
            pruned_sd[k] = v.contiguous()

    save_file(pruned_sd, str(pruned_dir / "model.safetensors"), metadata={"format": "pt"})
    pruned_cfg = json.loads((orig_dir / "config.json").read_text(encoding="utf-8"))
    pruned_cfg["num_experts"] = 6
    pruned_cfg["num_local_experts"] = 6
    (pruned_dir / "config.json").write_text(json.dumps(pruned_cfg, indent=2), encoding="utf-8")

    # Build small synthetic dataset with assistant_mask
    rows = []
    for i in range(12):
        seq_len = 24 + (i % 3) * 4
        ids = torch.randint(1, 127, (seq_len,)).tolist()
        mask = [0] * 6 + [1] * (seq_len - 6)
        rows.append(
            {
                "sample_id": f"s_{i}",
                "source": "test",
                "category": "science",
                "language": "ja",
                "input_ids": ids,
                "assistant_mask": mask,
                "seq_len": seq_len,
            }
        )
    data_path = tmp_path / "recovery.parquet"
    pq.write_table(pa.Table.from_pylist(rows), data_path)

    return orig_dir, pruned_dir, plan_path, data_path


def test_lr_schedules_cosine_and_wsd() -> None:
    # Cosine: warmup then smooth decay to 0
    assert compute_lr_multiplier(0, 100, schedule="cosine", warmup_ratio=0.1) == 0.1
    assert abs(compute_lr_multiplier(9, 100, schedule="cosine", warmup_ratio=0.1) - 1.0) < 1e-6
    assert abs(compute_lr_multiplier(10, 100, schedule="cosine", warmup_ratio=0.1) - 1.0) < 1e-6
    assert compute_lr_multiplier(55, 100, schedule="cosine", warmup_ratio=0.1) < 0.6
    assert compute_lr_multiplier(100, 100, schedule="cosine", warmup_ratio=0.1) == 0.0

    # WSD: warmup -> flat 1.0 stable -> cosine decay in last 20%
    assert abs(compute_lr_multiplier(10, 100, schedule="wsd", warmup_ratio=0.1, wsd_decay_ratio=0.2) - 1.0) < 1e-6
    assert abs(compute_lr_multiplier(79, 100, schedule="wsd", warmup_ratio=0.1, wsd_decay_ratio=0.2) - 1.0) < 1e-6
    assert compute_lr_multiplier(90, 100, schedule="wsd", warmup_ratio=0.1, wsd_decay_ratio=0.2) < 0.6
    assert compute_lr_multiplier(100, 100, schedule="wsd", warmup_ratio=0.1, wsd_decay_ratio=0.2) == 0.0


def test_stage2_lora_kd_slice_train_and_exact_merge(tmp_path: Path) -> None:
    orig_dir, pruned_dir, plan_path, data_path = _build_tiny_qwen3_moe_pair(tmp_path)

    # Create a slightly perturbed Stage 1 routers.safetensors to verify init_routers loading
    pruned_sd = load_file(str(pruned_dir / "model.safetensors"))
    init_routers = {
        k: (v.float() + 0.01).to(dtype=v.dtype).contiguous()
        for k, v in pruned_sd.items()
        if k.endswith(".mlp.gate.weight")
    }
    init_routers_path = tmp_path / "stage1_routers.safetensors"
    save_file(init_routers, str(init_routers_path), metadata={"format": "pt"})

    # 1. Build offline teacher cache in direct mode
    cache_dir = tmp_path / "teacher_cache"
    build_offline_teacher_cache(
        TeacherCacheConfig(
            orig_model_id=str(orig_dir),
            data_path=str(data_path),
            cache_dir=str(cache_dir),
            mode="direct",
            top_k=16,
            temperature=1.0,
            batch_size=4,
            max_seq_len=64,
            device="cpu",
            dtype="bfloat16",
        )
    )

    # 2. Verify zero-init LoRA wrapper matches pruned model + init_routers identically
    base_pruned = Qwen3MoeForCausalLM.from_pretrained(str(pruned_dir), dtype=torch.float32)
    for l_idx in range(2):
        key = f"model.layers.{l_idx}.mlp.gate.weight"
        base_pruned.model.layers[l_idx].mlp.gate.weight.data.copy_(init_routers[key].float())
    base_pruned.eval()

    lora_model, lora_params, router_params = load_student_for_lora_kd(
        orig_dir,
        student_mode="bf16",
        plan_path=plan_path,
        init_routers_path=init_routers_path,
        attn_lora_r=4,
        attn_lora_alpha=8.0,
        expert_lora_r=4,
        expert_lora_alpha=8.0,
        train_router=True,
        device=torch.device("cpu"),
        compute_dtype=torch.float32,
        gradient_checkpointing=False,
    )
    lora_model.eval()
    assert len(lora_params) > 0 and len(router_params) == 2

    test_ids = torch.randint(1, 127, (2, 16))
    with torch.no_grad():
        ref_logits = base_pruned(input_ids=test_ids).logits
        wrap_logits = lora_model(input_ids=test_ids).logits
    assert (ref_logits - wrap_logits).abs().max().item() < 1e-4

    # 3. Run Stage 2 LoRA KD+CE (Colab path: orig_dir + plan_path + init_routers_path) with WSD to also verify pre_decay
    out_dir = tmp_path / "stage2_out"
    summary = run_lora_kd(
        LoRAKDConfig(
            student_model_dir=str(orig_dir),
            plan_path=str(plan_path),
            init_routers_path=str(init_routers_path),
            data_path=str(data_path),
            teacher_cache_dir=str(cache_dir),
            output_dir=str(out_dir),
            student_mode="bf16",
            attn_lora_r=4,
            attn_lora_alpha=8.0,
            expert_lora_r=4,
            expert_lora_alpha=8.0,
            train_router=True,
            epochs=4,
            batch_size=4,
            grad_accum_steps=1,
            lr_lora=5e-3,
            lr_router=1e-3,
            lr_schedule="wsd",
            warmup_ratio=0.1,
            wsd_decay_ratio=0.25,
            save_pre_decay_checkpoint=True,
            ce_alpha=0.25,
            loss_mask="assistant_only",
            max_seq_len=64,
            lm_head_chunk_tokens=32,
            gradient_checkpointing=True,
            log_every=1,
            device="cpu",
            dtype="bfloat16",
        )
    )
    assert summary["final_loss"] < summary["initial_loss"]
    assert summary["final_ce"] < summary["initial_ce"]
    assert (out_dir / "lora_adapter.safetensors").exists()
    assert (out_dir / "routers.safetensors").exists()
    assert (out_dir / "pre_decay" / "lora_adapter.safetensors").exists()

    # 4. Merge LoRA + routers into pruned_dir (per-expert safetensors!) and verify exact forward equivalence
    merged_dir = tmp_path / "merged_model"
    merge_lora_to_checkpoint(src_model_dir=pruned_dir, adapter_dir=out_dir, dst_model_dir=merged_dir)

    # Load merged model in FP32 and compare against LoRA-wrapped model with the saved adapter weights
    merged_model = Qwen3MoeForCausalLM.from_pretrained(str(merged_dir), dtype=torch.float32)
    merged_model.eval()

    # Reload LoRA-wrapped model in FP32 and inject saved adapter + router tensors
    verify_wrap, v_lora, _v_router = load_student_for_lora_kd(
        pruned_dir,
        student_mode="bf16",
        init_routers_path=out_dir / "routers.safetensors",
        attn_lora_r=4,
        attn_lora_alpha=8.0,
        expert_lora_r=4,
        expert_lora_alpha=8.0,
        train_router=True,
        device=torch.device("cpu"),
        compute_dtype=torch.float32,
        gradient_checkpointing=False,
    )
    saved_lora = load_file(str(out_dir / "lora_adapter.safetensors"))
    for name, param in v_lora:
        param.data.copy_(saved_lora[name].float())
    verify_wrap.eval()

    with torch.no_grad():
        merged_logits = merged_model(input_ids=test_ids).logits
        unmerged_logits = verify_wrap(input_ids=test_ids).logits
    max_diff = (merged_logits - unmerged_logits).abs().max().item()
    assert max_diff < 2e-2, f"Merged vs unmerged LoRA logits diverged: max_diff={max_diff}"
