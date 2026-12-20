"""Frozen Block-wise FP8 [64, 64] & BF16 student loaders for Stage 1 Router KD.

In `fp8_b64` mode, all frozen Attention and MoE Expert projections remain stored in
`float8_e4m3fn` + `float32` block scales (~23.9 GiB for 25%-pruned 32B-A3B), while a
custom autograd matmul dequantizes one matrix at a time on the fly without retaining
BF16 weight copies for backward. Only the 32 `mlp.gate.weight` routers (7.86M params,
~31 MB in FP32 master weights) require gradients.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from transformers.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import (
    Qwen3MoeForCausalLM,
    Qwen3MoeRotaryEmbedding,
)

from prune_lab.engine.safetensors_io import SafetensorsReader, resolve_model_dir


def dequant_block_fp8(
    weight_fp8: torch.Tensor,
    scale_inv: torch.Tensor,
    block_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize a 2D block-wise FP8 matrix [N, K] using scale_inv [N//B, K//B]."""
    n, k = weight_fp8.shape
    bn = n // block_size
    bk = k // block_size
    w = weight_fp8.to(dtype).view(bn, block_size, bk, block_size)
    s = scale_inv.to(dtype)[:, None, :, None]
    return (w * s).reshape(n, k)


class _BlockFP8MatmulFn(torch.autograd.Function):
    """Differentiable w.r.t. input `x` only; frozen FP8 weight is dequantized on the fly."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight_fp8: torch.Tensor,
        scale_inv: torch.Tensor,
        block_size: int,
    ) -> torch.Tensor:
        ctx.block_size = block_size
        ctx.save_for_backward(weight_fp8, scale_inv)
        w = dequant_block_fp8(weight_fp8, scale_inv, block_size, x.dtype)
        return F.linear(x, w)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        weight_fp8, scale_inv = ctx.saved_tensors
        w = dequant_block_fp8(weight_fp8, scale_inv, ctx.block_size, grad_out.dtype)
        grad_x = torch.matmul(grad_out, w)
        return grad_x, None, None, None


class FrozenBlockFP8Linear(nn.Module):
    """Drop-in frozen linear layer backed by block-wise float8_e4m3fn + weight_scale_inv."""

    def __init__(
        self,
        weight_fp8: torch.Tensor,
        scale_inv: torch.Tensor,
        block_size: int = 64,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.block_size = int(block_size)
        self.register_buffer("weight", weight_fp8, persistent=True)
        self.register_buffer("weight_scale_inv", scale_inv, persistent=True)
        if bias is not None:
            self.register_buffer("bias", bias, persistent=True)
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = _BlockFP8MatmulFn.apply(x, self.weight, self.weight_scale_inv, self.block_size)
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
        return out


class FrozenBlockFP8Qwen3MoeExperts(nn.Module):
    """Frozen Qwen3MoeExperts backed by 3D block-wise FP8 weights + scales."""

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        hidden_act: str,
        gate_up_fp8: torch.Tensor,
        gate_up_scale: torch.Tensor,
        down_fp8: torch.Tensor,
        down_scale: torch.Tensor,
        block_size: int = 64,
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_dim)
        self.intermediate_dim = int(intermediate_dim)
        self.block_size = int(block_size)
        self.act_fn = ACT2FN[hidden_act]
        self.register_buffer("gate_up_proj", gate_up_fp8, persistent=True)
        self.register_buffer("gate_up_scale_inv", gate_up_scale, persistent=True)
        self.register_buffer("down_proj", down_fp8, persistent=True)
        self.register_buffer("down_scale_inv", down_scale, persistent=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        # Sort token-expert assignments once on GPU -> 1 host sync per layer (vs 2*E syncs)
        _, top_k = top_k_index.shape
        with torch.no_grad():
            flat_experts = top_k_index.reshape(-1)
            order = torch.argsort(flat_experts, stable=False)
            sorted_token_idx = order // top_k
            sorted_topk_pos = order % top_k
            counts = torch.bincount(flat_experts, minlength=self.num_experts).tolist()

        sorted_x = hidden_states.index_select(0, sorted_token_idx)
        sorted_w = top_k_weights[sorted_token_idx, sorted_topk_pos].unsqueeze(-1)

        out_chunks: list[torch.Tensor] = []
        offset = 0
        for e, cnt in enumerate(counts):
            if cnt == 0:
                continue
            end = offset + cnt
            gu = _BlockFP8MatmulFn.apply(
                sorted_x[offset:end],
                self.gate_up_proj[e],
                self.gate_up_scale_inv[e],
                self.block_size,
            )
            gate, up = gu.chunk(2, dim=-1)
            act = self.act_fn(gate) * up
            down = _BlockFP8MatmulFn.apply(
                act,
                self.down_proj[e],
                self.down_scale_inv[e],
                self.block_size,
            )
            out_chunks.append(down)
            offset = end

        if not out_chunks:
            return torch.zeros_like(hidden_states)

        sorted_out = torch.cat(out_chunks, dim=0)
        weighted = (sorted_out * sorted_w.to(sorted_out.dtype)).to(hidden_states.dtype)
        final_hidden_states = torch.zeros_like(hidden_states)
        final_hidden_states.index_add_(0, sorted_token_idx, weighted)
        return final_hidden_states


def _load_fp8_qwen3_moe_student(
    model_dir: Path,
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
) -> Qwen3MoeForCausalLM:
    with open(model_dir / "config.json", encoding="utf-8") as f:
        raw_cfg = json.load(f)

    qcfg = raw_cfg.get("quantization_config") or {}
    if qcfg.get("quant_method") != "fp8" or not qcfg.get("weight_block_size"):
        raise ValueError(
            f"Expected block-wise FP8 checkpoint with quantization_config.weight_block_size in {model_dir}"
        )
    block_n, block_k = int(qcfg["weight_block_size"][0]), int(qcfg["weight_block_size"][1])
    if block_n != block_k:
        raise ValueError(f"Only square weight_block_size is supported, got {[block_n, block_k]}")
    block_size = block_n

    # Build Qwen3MoeConfig without HF quantization_config so meta init creates standard modules
    clean_cfg = {k: v for k, v in raw_cfg.items() if k != "quantization_config"}
    hf_cfg = Qwen3MoeConfig.from_dict(clean_cfg)
    hf_cfg._attn_implementation = "sdpa"
    hf_cfg.use_cache = False

    with torch.device("meta"):
        model = Qwen3MoeForCausalLM(hf_cfg)

    num_layers = int(hf_cfg.num_hidden_layers)
    num_experts = int(hf_cfg.num_experts)
    hidden_size = int(hf_cfg.hidden_size)
    moe_inter = int(hf_cfg.moe_intermediate_size)

    with SafetensorsReader(model_dir) as reader:
        # Embeddings, final norm, lm_head (BF16)
        emb_w = reader.get_tensor("model.embed_tokens.weight", device=device, dtype=compute_dtype)
        model.model.embed_tokens.load_state_dict({"weight": emb_w}, strict=True, assign=True)

        norm_w = reader.get_tensor("model.norm.weight", device=device, dtype=compute_dtype)
        model.model.norm.load_state_dict({"weight": norm_w}, strict=True, assign=True)

        lm_w = reader.get_tensor("lm_head.weight", device=device, dtype=compute_dtype)
        model.lm_head.load_state_dict({"weight": lm_w}, strict=True, assign=True)

        # Re-materialize rotary_emb directly on device
        model.model.rotary_emb = Qwen3MoeRotaryEmbedding(config=hf_cfg).to(device=device)

        for l in range(num_layers):
            layer = model.model.layers[l]
            prefix = f"model.layers.{l}"

            # LayerNorms & QK-Norms (BF16)
            for attr, key in (
                ("input_layernorm", f"{prefix}.input_layernorm.weight"),
                ("post_attention_layernorm", f"{prefix}.post_attention_layernorm.weight"),
            ):
                w = reader.get_tensor(key, device=device, dtype=compute_dtype)
                getattr(layer, attr).load_state_dict({"weight": w}, strict=True, assign=True)

            for attr, key in (
                ("q_norm", f"{prefix}.self_attn.q_norm.weight"),
                ("k_norm", f"{prefix}.self_attn.k_norm.weight"),
            ):
                if hasattr(layer.self_attn, attr) and reader.has_key(key):
                    w = reader.get_tensor(key, device=device, dtype=compute_dtype)
                    getattr(layer.self_attn, attr).load_state_dict({"weight": w}, strict=True, assign=True)

            # Attention projections (block-wise FP8)
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                w_key = f"{prefix}.self_attn.{proj}.weight"
                s_key = f"{prefix}.self_attn.{proj}.weight_scale_inv"
                b_key = f"{prefix}.self_attn.{proj}.bias"
                if reader.has_key(s_key):
                    w_fp8 = reader.get_tensor(w_key, device=device)
                    s_inv = reader.get_tensor(s_key, device=device, dtype=torch.float32)
                    bias = (
                        reader.get_tensor(b_key, device=device, dtype=compute_dtype)
                        if reader.has_key(b_key)
                        else None
                    )
                    setattr(
                        layer.self_attn,
                        proj,
                        FrozenBlockFP8Linear(w_fp8, s_inv, block_size=block_size, bias=bias),
                    )
                else:
                    w = reader.get_tensor(w_key, device=device, dtype=compute_dtype)
                    sd = {"weight": w}
                    if reader.has_key(b_key):
                        sd["bias"] = reader.get_tensor(b_key, device=device, dtype=compute_dtype)
                    getattr(layer.self_attn, proj).load_state_dict(sd, strict=True, assign=True)

            # MoE Router (trainable FP32 master weight!)
            gate_w = reader.get_tensor(f"{prefix}.mlp.gate.weight", device=device, dtype=torch.float32)
            layer.mlp.gate.load_state_dict({"weight": gate_w}, strict=True, assign=True)

            # MoE Experts (block-wise FP8 stacked into 3D tensors)
            gu_fp8 = torch.empty((num_experts, 2 * moe_inter, hidden_size), dtype=torch.float8_e4m3fn, device=device)
            gu_scale = torch.empty(
                (num_experts, (2 * moe_inter) // block_size, hidden_size // block_size),
                dtype=torch.float32,
                device=device,
            )
            dn_fp8 = torch.empty((num_experts, hidden_size, moe_inter), dtype=torch.float8_e4m3fn, device=device)
            dn_scale = torch.empty(
                (num_experts, hidden_size // block_size, moe_inter // block_size),
                dtype=torch.float32,
                device=device,
            )
            for e in range(num_experts):
                g_key = f"{prefix}.mlp.experts.{e}.gate_proj"
                u_key = f"{prefix}.mlp.experts.{e}.up_proj"
                d_key = f"{prefix}.mlp.experts.{e}.down_proj"
                gu_fp8[e, :moe_inter] = reader.get_tensor(f"{g_key}.weight", device=device)
                gu_fp8[e, moe_inter:] = reader.get_tensor(f"{u_key}.weight", device=device)
                gu_scale[e, : moe_inter // block_size] = reader.get_tensor(
                    f"{g_key}.weight_scale_inv", device=device, dtype=torch.float32
                )
                gu_scale[e, moe_inter // block_size :] = reader.get_tensor(
                    f"{u_key}.weight_scale_inv", device=device, dtype=torch.float32
                )
                dn_fp8[e] = reader.get_tensor(f"{d_key}.weight", device=device)
                dn_scale[e] = reader.get_tensor(f"{d_key}.weight_scale_inv", device=device, dtype=torch.float32)

            layer.mlp.experts = FrozenBlockFP8Qwen3MoeExperts(
                num_experts=num_experts,
                hidden_dim=hidden_size,
                intermediate_dim=moe_inter,
                hidden_act=hf_cfg.hidden_act,
                gate_up_fp8=gu_fp8,
                gate_up_scale=gu_scale,
                down_fp8=dn_fp8,
                down_scale=dn_scale,
                block_size=block_size,
            )

    return model


def load_student_for_router_kd(
    student_model_dir: str | Path,
    *,
    student_mode: str = "fp8_b64",
    device: torch.device,
    compute_dtype: torch.dtype,
    gradient_checkpointing: bool = True,
) -> tuple[nn.Module, list[tuple[str, nn.Parameter]]]:
    """Load student model, freeze everything except `*.mlp.gate.weight` (FP32 master weights)."""
    model_dir = resolve_model_dir(str(student_model_dir))

    if student_mode == "fp8_b64":
        model = _load_fp8_qwen3_moe_student(model_dir, device=device, compute_dtype=compute_dtype)
    elif student_mode == "bf16":
        model = Qwen3MoeForCausalLM.from_pretrained(
            str(model_dir),
            dtype=compute_dtype,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
            trust_remote_code=False,
        ).to(device=device)
        model.config.use_cache = False
    else:
        raise ValueError(f"Unsupported student_mode: {student_mode}")

    # Freeze all parameters, then unfreeze and cast ONLY router weights (`*.mlp.gate.weight`) to FP32
    router_params: list[tuple[str, nn.Parameter]] = []
    for name, param in model.named_parameters():
        if name.endswith(".mlp.gate.weight"):
            param.data = param.data.to(dtype=torch.float32)
            param.requires_grad_(True)
            router_params.append((name, param))
        else:
            param.requires_grad_(False)

    if not router_params:
        raise RuntimeError(f"No `*.mlp.gate.weight` parameters found in {model_dir}")

    # Run router projection in FP32 to match FP32 master weights on both CPU and CUDA
    def _cast_router_input(module: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
        x = args[0]
        if isinstance(x, torch.Tensor) and x.dtype != module.weight.dtype:
            return (x.to(dtype=module.weight.dtype), *args[1:])
        return args

    for layer in model.model.layers:
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "gate"):
            layer.mlp.gate.register_forward_pre_hook(_cast_router_input)

    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        # Ensure input embeddings require grad=False does not break checkpointing on frozen embeddings:
        # hook embed_tokens output to require grad so checkpointed decoder layers propagate gradients
        # into intermediate routers even though embed_tokens itself is frozen.
        def _enable_grad_hook(_module: nn.Module, _inputs: Any, output: torch.Tensor) -> torch.Tensor:
            if not output.requires_grad:
                output = output.detach().requires_grad_(True)
            return output

        model.model.embed_tokens.register_forward_hook(_enable_grad_hook)

    model.train()
    return model, router_params
