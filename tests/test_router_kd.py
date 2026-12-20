"""Tests for Stage 1 Offline Top-K Teacher Cache, FP8 Frozen Student, and Router KD."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from prune_lab.config.recover_config import RouterKDConfig, TeacherCacheConfig
from prune_lab.recover.fp8_student import (
    FrozenBlockFP8Linear,
    dequant_block_fp8,
)
from prune_lab.recover.router_kd import apply_routers_to_checkpoint, run_router_kd
from prune_lab.recover.teacher_cache import OfflineTeacherCache, build_offline_teacher_cache


def _make_block64_qwen3_moe_checkpoint(
    model_dir: Path,
    *,
    num_experts: int = 8,
    seed: int = 7,
    perturb_router: float = 0.0,
) -> Path:
    """Create a mini Qwen3Moe per-expert BF16 checkpoint where all linear dims divide by 64."""
    torch.manual_seed(seed)
    cfg = Qwen3MoeConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_experts=num_experts,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        decoder_sparse_step=1,
        mlp_only_layers=[],
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    model = Qwen3MoeForCausalLM(cfg).to(dtype=torch.bfloat16)
    if perturb_router > 0.0:
        with torch.no_grad():
            for layer in model.model.layers:
                layer.mlp.gate.weight.add_(torch.randn_like(layer.mlp.gate.weight) * perturb_router)

    model_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_pretrained(model_dir)

    # Save in per_expert layout matching llm-jp-4.1-32b-a3b-thinking
    sd = model.state_dict()
    out_sd: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.endswith(".mlp.experts.gate_up_proj"):
            prefix = k[: -len("gate_up_proj")]
            inter = cfg.moe_intermediate_size
            for e in range(num_experts):
                out_sd[f"{prefix}{e}.gate_proj.weight"] = v[e, :inter].contiguous()
                out_sd[f"{prefix}{e}.up_proj.weight"] = v[e, inter:].contiguous()
        elif k.endswith(".mlp.experts.down_proj"):
            prefix = k[: -len("down_proj")]
            for e in range(num_experts):
                out_sd[f"{prefix}{e}.down_proj.weight"] = v[e].contiguous()
        else:
            out_sd[k] = v.contiguous()

    save_file(out_sd, str(model_dir / "model.safetensors"), metadata={"format": "pt"})
    return model_dir


def _quantize_mini_to_fp8_b64(src_dir: Path, dst_dir: Path, block_size: int = 64) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_dir / "config.json", dst_dir / "config.json")
    sd = load_file(str(src_dir / "model.safetensors"))
    out_sd: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if (
            v.ndim == 2
            and k.endswith(".weight")
            and k not in ("lm_head.weight", "model.embed_tokens.weight")
            and not k.endswith(".mlp.gate.weight")
        ):
            n, m = v.shape
            w = v.float().view(n // block_size, block_size, m // block_size, block_size)
            s = w.abs().amax(dim=(1, 3)).clamp(min=1e-12) / 448.0
            wq = (w / s[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(n, m)
            out_sd[k] = wq.contiguous()
            out_sd[k[: -len(".weight")] + ".weight_scale_inv"] = s.float().contiguous()
        else:
            out_sd[k] = v.contiguous()
    save_file(out_sd, str(dst_dir / "model.safetensors"), metadata={"format": "pt"})
    with open(dst_dir / "config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["quantization_config"] = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "weight_block_size": [block_size, block_size],
    }
    with open(dst_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    return dst_dir


def _make_mini_parquet(path: Path, num_samples: int = 8, seq_len: int = 24) -> Path:
    rng = np.random.default_rng(42)
    rows = {
        "sample_id": [f"s{i}" for i in range(num_samples)],
        "source": ["synth"] * num_samples,
        "category": ["math"] * num_samples,
        "language": ["ja"] * num_samples,
        "input_ids": [rng.integers(1, 250, size=seq_len).tolist() for _ in range(num_samples)],
        "assistant_mask": [[0] * 6 + [1] * (seq_len - 6) for _ in range(num_samples)],
        "seq_len": [seq_len] * num_samples,
    }
    pq.write_table(pa.table(rows), path)
    return path


def test_block_fp8_matmul_backward_matches_dequant() -> None:
    torch.manual_seed(0)
    w = torch.randn(128, 64, dtype=torch.float32)
    wb = w.view(2, 64, 1, 64)
    scale = wb.abs().amax(dim=(1, 3)).clamp(min=1e-12) / 448.0
    w_fp8 = (wb / scale[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(128, 64)

    lin_fp8 = FrozenBlockFP8Linear(w_fp8, scale, block_size=64)
    w_ref = dequant_block_fp8(w_fp8, scale, 64, torch.float32)

    x1 = torch.randn(4, 10, 64, dtype=torch.float32, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    y1 = lin_fp8(x1)
    y2 = torch.nn.functional.linear(x2, w_ref)
    assert torch.allclose(y1, y2, atol=1e-5)

    grad_out = torch.randn_like(y1)
    y1.backward(grad_out)
    y2.backward(grad_out)
    assert x1.grad is not None and x2.grad is not None
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5)


def test_offline_teacher_cache_streaming_matches_direct(tmp_path: Path) -> None:
    teacher_dir = _make_block64_qwen3_moe_checkpoint(tmp_path / "teacher", num_experts=8, seed=11)
    data_path = _make_mini_parquet(tmp_path / "data.parquet", num_samples=4, seq_len=16)

    c_stream = build_offline_teacher_cache(
        TeacherCacheConfig(
            orig_model_id=str(teacher_dir),
            data_path=str(data_path),
            cache_dir=str(tmp_path / "cache_stream"),
            mode="streaming",
            top_k=16,
            batch_size=2,
            device="cpu",
            dtype="bfloat16",
        )
    )
    c_direct = build_offline_teacher_cache(
        TeacherCacheConfig(
            orig_model_id=str(teacher_dir),
            data_path=str(data_path),
            cache_dir=str(tmp_path / "cache_direct"),
            mode="direct",
            top_k=16,
            batch_size=2,
            device="cpu",
            dtype="bfloat16",
        )
    )

    r_s = OfflineTeacherCache(c_stream)
    r_d = OfflineTeacherCache(c_direct)
    assert r_s.total_targets == r_d.total_targets == 4 * 15
    for i in range(4):
        ids_s, lp_s, tail_s = r_s.get_sample(i)
        ids_d, lp_d, tail_d = r_d.get_sample(i)
        # Top-1 token should match identically; logprobs within bf16 rounding tolerance
        assert np.array_equal(ids_s[:, 0], ids_d[:, 0])
        assert np.allclose(lp_s.astype(np.float32), lp_d.astype(np.float32), atol=3e-2)
        assert np.allclose(tail_s.astype(np.float32), tail_d.astype(np.float32), atol=3e-2)


def test_router_kd_bf16_and_fp8_reduce_kl_and_apply_cleanly(tmp_path: Path) -> None:
    teacher_dir = _make_block64_qwen3_moe_checkpoint(tmp_path / "teacher", num_experts=8, seed=21)
    student_bf16 = _make_block64_qwen3_moe_checkpoint(
        tmp_path / "student_bf16", num_experts=8, seed=21, perturb_router=1.5
    )
    student_fp8 = _quantize_mini_to_fp8_b64(student_bf16, tmp_path / "student_fp8", block_size=64)
    data_path = _make_mini_parquet(tmp_path / "data.parquet", num_samples=8, seq_len=16)

    cache_dir = build_offline_teacher_cache(
        TeacherCacheConfig(
            orig_model_id=str(teacher_dir),
            data_path=str(data_path),
            cache_dir=str(tmp_path / "cache"),
            mode="direct",
            top_k=32,
            batch_size=4,
            device="cpu",
            dtype="bfloat16",
        )
    )

    # 1. BF16 Router KD reduces KL
    res_bf16 = run_router_kd(
        RouterKDConfig(
            student_model_dir=str(student_bf16),
            data_path=str(data_path),
            teacher_cache_dir=str(cache_dir),
            output_dir=str(tmp_path / "rkd_bf16"),
            student_mode="bf16",
            epochs=4,
            batch_size=4,
            grad_accum_steps=1,
            learning_rate=5e-2,
            warmup_ratio=0.0,
            gradient_checkpointing=True,
            log_every=1,
            device="cpu",
            dtype="bfloat16",
        )
    )
    assert res_bf16["trainable_router_tensors"] == 2
    assert res_bf16["final_kl"] < res_bf16["initial_kl"]

    # 2. FP8 [64, 64] frozen student Router KD also reduces KL
    res_fp8 = run_router_kd(
        RouterKDConfig(
            student_model_dir=str(student_fp8),
            data_path=str(data_path),
            teacher_cache_dir=str(cache_dir),
            output_dir=str(tmp_path / "rkd_fp8"),
            student_mode="fp8_b64",
            epochs=4,
            batch_size=4,
            grad_accum_steps=1,
            learning_rate=5e-2,
            warmup_ratio=0.0,
            gradient_checkpointing=True,
            log_every=1,
            device="cpu",
            dtype="bfloat16",
        )
    )
    assert res_fp8["trainable_router_tensors"] == 2
    assert res_fp8["final_kl"] < res_fp8["initial_kl"]

    # 3. apply_routers_to_checkpoint updates ONLY mlp.gate.weight and preserves everything else
    patched_dir = apply_routers_to_checkpoint(
        src_model_dir=student_bf16,
        routers_path=res_fp8["routers_path"],
        dst_model_dir=tmp_path / "patched_bf16",
    )
    orig_sd = load_file(str(student_bf16 / "model.safetensors"))
    new_sd = load_file(str(patched_dir / "model.safetensors"))
    saved_routers = load_file(res_fp8["routers_path"])
    assert set(orig_sd.keys()) == set(new_sd.keys())
    for k in orig_sd:
        if k.endswith(".mlp.gate.weight"):
            assert torch.equal(new_sd[k], saved_routers[k].to(orig_sd[k].dtype))
            assert not torch.equal(new_sd[k], orig_sd[k])
        else:
            assert torch.equal(new_sd[k], orig_sd[k])
