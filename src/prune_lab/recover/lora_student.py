"""Stage 2 LoRA student wrappers for Qwen3_MoE (Attention + 3D Fused Experts + Router).

Supports both:
  - Full BF16 base (recommended on Colab G4 96 GB / A100 80 GB / H100 80 GB)
  - Frozen Block-wise FP8 [64, 64] base (fallback for 32 GB local RTX 5090)
  - Optional on-the-fly CPU pruning slice via `plan.json` + Stage 1 `routers.safetensors`,
    so Colab can load the unpruned HF Hub model directly without uploading a 45 GB checkpoint.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM

from prune_lab.engine.safetensors_io import resolve_model_dir
from prune_lab.recover.fp8_student import (
    FrozenBlockFP8Linear,
    FrozenBlockFP8Qwen3MoeExperts,
    _BlockFP8MatmulFn,
    _load_fp8_qwen3_moe_student,
)


class LoRALinear(nn.Module):
    """LoRA wrapper around a frozen BF16 `nn.Linear` or `FrozenBlockFP8Linear`."""

    def __init__(
        self,
        base: nn.Module,
        *,
        in_features: int,
        out_features: int,
        r: int,
        alpha: float,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.base = base
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(r)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        # Keep LoRA weights as FP32 master weights on the same device as base
        ref_t = base.weight
        device = ref_t.device
        self.lora_A = nn.Parameter(torch.empty((self.r, self.in_features), dtype=torch.float32, device=device))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.r), dtype=torch.float32, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        x_d = self.dropout(x)
        w_a = self.lora_A.to(dtype=x_d.dtype)
        w_b = self.lora_B.to(dtype=x_d.dtype)
        delta = F.linear(F.linear(x_d, w_a), w_b) * self.scaling
        return base_out + delta.to(dtype=base_out.dtype)


class LoRAQwen3MoeExperts(nn.Module):
    """Per-expert 3D LoRA wrapper for `Qwen3MoeExperts` (BF16) or `FrozenBlockFP8Qwen3MoeExperts`.

    Uses single-sync `argsort + bincount` dispatch so GPU utilization stays saturated across all
    remaining experts. At init (`lora_B == 0`), output is bit-for-bit identical to the base module.
    """

    def __init__(
        self,
        base: nn.Module,
        *,
        r: int,
        alpha: float,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.base = base
        self.is_fp8 = isinstance(base, FrozenBlockFP8Qwen3MoeExperts)
        self.num_experts = int(base.num_experts)
        self.hidden_dim = int(base.hidden_dim)
        self.intermediate_dim = int(base.intermediate_dim)
        self.act_fn = base.act_fn
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(r) if r > 0 else 0.0
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        device = base.gate_up_proj.device
        if self.r > 0:
            self.gate_up_lora_A = nn.Parameter(
                torch.empty((self.num_experts, self.r, self.hidden_dim), dtype=torch.float32, device=device)
            )
            self.gate_up_lora_B = nn.Parameter(
                torch.zeros((self.num_experts, 2 * self.intermediate_dim, self.r), dtype=torch.float32, device=device)
            )
            self.down_lora_A = nn.Parameter(
                torch.empty((self.num_experts, self.r, self.intermediate_dim), dtype=torch.float32, device=device)
            )
            self.down_lora_B = nn.Parameter(
                torch.zeros((self.num_experts, self.hidden_dim, self.r), dtype=torch.float32, device=device)
            )
            for e in range(self.num_experts):
                nn.init.kaiming_uniform_(self.gate_up_lora_A.data[e], a=math.sqrt(5))
                nn.init.kaiming_uniform_(self.down_lora_A.data[e], a=math.sqrt(5))
        else:
            self.register_parameter("gate_up_lora_A", None)
            self.register_parameter("gate_up_lora_B", None)
            self.register_parameter("down_lora_A", None)
            self.register_parameter("down_lora_B", None)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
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
        has_lora = self.r > 0
        for e, cnt in enumerate(counts):
            if cnt == 0:
                continue
            end = offset + cnt
            x_e = sorted_x[offset:end]

            if self.is_fp8:
                gu = _BlockFP8MatmulFn.apply(
                    x_e,
                    self.base.gate_up_proj[e],
                    self.base.gate_up_scale_inv[e],
                    self.base.block_size,
                )
            else:
                gu = F.linear(x_e, self.base.gate_up_proj[e])

            if has_lora:
                xd = self.dropout(x_e)
                gu_delta = (
                    F.linear(
                        F.linear(xd, self.gate_up_lora_A[e].to(dtype=xd.dtype)),
                        self.gate_up_lora_B[e].to(dtype=xd.dtype),
                    )
                    * self.scaling
                )
                gu = gu + gu_delta.to(dtype=gu.dtype)

            gate, up = gu.chunk(2, dim=-1)
            act = self.act_fn(gate) * up

            if self.is_fp8:
                down = _BlockFP8MatmulFn.apply(
                    act,
                    self.base.down_proj[e],
                    self.base.down_scale_inv[e],
                    self.base.block_size,
                )
            else:
                down = F.linear(act, self.base.down_proj[e])

            if has_lora:
                ad = self.dropout(act)
                dn_delta = (
                    F.linear(
                        F.linear(ad, self.down_lora_A[e].to(dtype=ad.dtype)),
                        self.down_lora_B[e].to(dtype=ad.dtype),
                    )
                    * self.scaling
                )
                down = down + dn_delta.to(dtype=down.dtype)

            out_chunks.append(down)
            offset = end

        if not out_chunks:
            return torch.zeros_like(hidden_states)

        sorted_out = torch.cat(out_chunks, dim=0)
        weighted = (sorted_out * sorted_w.to(sorted_out.dtype)).to(hidden_states.dtype)
        final_hidden_states = torch.zeros_like(hidden_states)
        final_hidden_states.index_add_(0, sorted_token_idx, weighted)
        return final_hidden_states


def slice_bf16_qwen3_moe_in_memory(
    model: Qwen3MoeForCausalLM,
    plan_path: str | Path,
) -> Qwen3MoeForCausalLM:
    """Slice an unpruned Qwen3MoeForCausalLM in-memory according to a uniform HOPE `plan.json`.

    Intended to run on CPU right after `from_pretrained` so pruned experts are freed before `.to(device)`.
    """
    with open(plan_path, encoding="utf-8") as f:
        plan = json.load(f)

    layers_plan: dict[str, Any] = plan["layers"]
    new_num_experts: int | None = None

    for l_idx, layer in enumerate(model.model.layers):
        l_entry = layers_plan.get(str(l_idx))
        if not l_entry or not l_entry.get("is_moe", False):
            continue
        keep = [int(i) for i in l_entry["keep_indices"]]
        keep_t = torch.tensor(keep, dtype=torch.long, device=layer.mlp.gate.weight.device)
        k_cnt = len(keep)
        if new_num_experts is None:
            new_num_experts = k_cnt
        elif new_num_experts != k_cnt:
            raise ValueError(
                f"Non-uniform expert count ({new_num_experts} vs {k_cnt} at layer {l_idx}) "
                "is not supported for in-memory Stage 2 slicing."
            )

        # Slice router gate weight (E, H) -> (K, H)
        layer.mlp.gate.weight = nn.Parameter(
            layer.mlp.gate.weight.detach().index_select(0, keep_t).contiguous(),
            requires_grad=False,
        )
        if hasattr(layer.mlp.gate, "num_experts"):
            layer.mlp.gate.num_experts = k_cnt
        if hasattr(layer.mlp.gate, "out_features"):
            layer.mlp.gate.out_features = k_cnt

        # Slice 3D experts tensors
        experts = layer.mlp.experts
        experts.gate_up_proj = nn.Parameter(
            experts.gate_up_proj.detach().index_select(0, keep_t).contiguous(),
            requires_grad=False,
        )
        experts.down_proj = nn.Parameter(
            experts.down_proj.detach().index_select(0, keep_t).contiguous(),
            requires_grad=False,
        )
        experts.num_experts = k_cnt
        if hasattr(layer.mlp, "num_experts"):
            layer.mlp.num_experts = k_cnt

    if new_num_experts is not None:
        model.config.num_experts = new_num_experts
        if hasattr(model.config, "num_local_experts"):
            model.config.num_local_experts = new_num_experts

    return model


def _apply_init_routers_in_memory(model: Qwen3MoeForCausalLM, routers_path: str | Path) -> None:
    routers = load_file(str(routers_path), device="cpu")
    applied = 0
    for l_idx, layer in enumerate(model.model.layers):
        key = f"model.layers.{l_idx}.mlp.gate.weight"
        if key in routers:
            src = routers[key]
            dst = layer.mlp.gate.weight
            if tuple(src.shape) != tuple(dst.shape):
                raise ValueError(
                    f"Init router shape mismatch at {key}: model {tuple(dst.shape)} vs file {tuple(src.shape)}"
                )
            layer.mlp.gate.weight = nn.Parameter(
                src.to(device=dst.device, dtype=dst.dtype).contiguous(),
                requires_grad=False,
            )
            applied += 1
    if applied == 0:
        raise ValueError(f"No matching `model.layers.*.mlp.gate.weight` keys found in {routers_path}")


def load_student_for_lora_kd(
    student_model_dir: str | Path,
    *,
    student_mode: str = "bf16",
    plan_path: str | Path | None = None,
    init_routers_path: str | Path | None = None,
    attn_lora_r: int = 16,
    attn_lora_alpha: float = 32.0,
    expert_lora_r: int = 8,
    expert_lora_alpha: float = 16.0,
    lora_dropout: float = 0.0,
    train_router: bool = True,
    device: torch.device,
    compute_dtype: torch.dtype,
    gradient_checkpointing: bool = True,
) -> tuple[nn.Module, list[tuple[str, nn.Parameter]], list[tuple[str, nn.Parameter]]]:
    """Load student model, wrap Attention & Experts with LoRA, and return `(model, lora_params, router_params)`."""
    model_dir = resolve_model_dir(str(student_model_dir))

    if student_mode == "bf16":
        # Load on CPU first if slicing so we never allocate pruned experts on GPU
        model = Qwen3MoeForCausalLM.from_pretrained(
            str(model_dir),
            dtype=compute_dtype,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
            trust_remote_code=False,
        )
        model.config.use_cache = False
        if plan_path is not None:
            slice_bf16_qwen3_moe_in_memory(model, plan_path)
        if init_routers_path is not None:
            _apply_init_routers_in_memory(model, init_routers_path)
        model = model.to(device=device)
    elif student_mode == "fp8_b64":
        if plan_path is not None:
            raise ValueError("`plan_path` on-the-fly slicing is only supported with `student_mode='bf16'`.")
        model = _load_fp8_qwen3_moe_student(model_dir, device=device, compute_dtype=compute_dtype)
        if init_routers_path is not None:
            _apply_init_routers_in_memory(model, init_routers_path)
    else:
        raise ValueError(f"Unsupported student_mode: {student_mode}")

    # Freeze all base parameters first
    for param in model.parameters():
        param.requires_grad_(False)

    # Wrap Attention projections (q/k/v/o_proj) and MoE Experts
    for layer in model.model.layers:
        if attn_lora_r > 0:
            for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                base_mod = getattr(layer.self_attn, proj_name)
                if isinstance(base_mod, FrozenBlockFP8Linear):
                    out_f, in_f = int(base_mod.weight.shape[0]), int(base_mod.weight.shape[1])
                elif isinstance(base_mod, nn.Linear):
                    out_f, in_f = int(base_mod.out_features), int(base_mod.in_features)
                else:
                    raise TypeError(f"Unsupported attention projection module type: {type(base_mod)}")
                setattr(
                    layer.self_attn,
                    proj_name,
                    LoRALinear(
                        base_mod,
                        in_features=in_f,
                        out_features=out_f,
                        r=attn_lora_r,
                        alpha=attn_lora_alpha,
                        dropout=lora_dropout,
                    ),
                )

        if hasattr(layer, "mlp") and hasattr(layer.mlp, "experts"):
            layer.mlp.experts = LoRAQwen3MoeExperts(
                layer.mlp.experts,
                r=expert_lora_r,
                alpha=expert_lora_alpha,
                dropout=lora_dropout,
            )

    # Router setup: FP32 master weights if trainable (or BF16 frozen)
    router_params: list[tuple[str, nn.Parameter]] = []
    if train_router:
        for name, param in model.named_parameters():
            if name.endswith(".mlp.gate.weight"):
                param.data = param.data.to(dtype=torch.float32)
                param.requires_grad_(True)
                router_params.append((name, param))

        def _cast_router_input(module: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
            x = args[0]
            if isinstance(x, torch.Tensor) and x.dtype != module.weight.dtype:
                return (x.to(dtype=module.weight.dtype), *args[1:])
            return args

        for layer in model.model.layers:
            if hasattr(layer, "mlp") and hasattr(layer.mlp, "gate"):
                layer.mlp.gate.register_forward_pre_hook(_cast_router_input)

    # Collect LoRA trainable parameters
    lora_params: list[tuple[str, nn.Parameter]] = []
    for name, param in model.named_parameters():
        if param.requires_grad and not name.endswith(".mlp.gate.weight"):
            lora_params.append((name, param))

    if not lora_params and not router_params:
        raise RuntimeError("No trainable parameters found in Stage 2 LoRA student model.")

    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        def _enable_grad_hook(_module: nn.Module, _inputs: Any, output: torch.Tensor) -> torch.Tensor:
            if not output.requires_grad:
                output = output.detach().requires_grad_(True)
            return output

        model.model.embed_tokens.register_forward_hook(_enable_grad_hook)

    model.train()
    return model, lora_params, router_params


def extract_lora_and_router_tensors(
    lora_params: list[tuple[str, nn.Parameter]],
    router_params: list[tuple[str, nn.Parameter]],
    *,
    save_dtype: torch.dtype = torch.bfloat16,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Extract clean CPU contiguous safetensors dicts for LoRA adapters and routers."""
    lora_sd: dict[str, torch.Tensor] = {}
    for name, param in lora_params:
        lora_sd[name] = param.detach().float().to(dtype=save_dtype).cpu().contiguous()

    router_sd: dict[str, torch.Tensor] = {}
    for name, param in router_params:
        router_sd[name] = param.detach().float().to(dtype=save_dtype).cpu().contiguous()

    return lora_sd, router_sd
