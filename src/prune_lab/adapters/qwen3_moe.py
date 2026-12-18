"""Qwen3MoE ModelAdapter (supports llm-jp-4.1-32b-a3b-thinking and Qwen3-MoE checkpoints)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import torch
import torch.nn.functional as F
from torch import nn
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import (
    Qwen3MoeDecoderLayer,
    Qwen3MoeRMSNorm,
    Qwen3MoeRotaryEmbedding,
    Qwen3MoeSparseMoeBlock,
)

from prune_lab.adapters.base import LayerForwardOutput, ModelAdapter, PruningPlan

if TYPE_CHECKING:
    from prune_lab.engine.safetensors_io import SafetensorsReader


class Qwen3MoeAdapter(ModelAdapter):
    """Adapter for `qwen3_moe` checkpoints in both per-expert and fused-3D safetensors layouts."""

    model_type = "qwen3_moe"

    def __init__(self, raw_config: dict[str, Any], model_dir: Path) -> None:
        super().__init__(raw_config=raw_config, model_dir=model_dir)
        cfg_dict = copy.deepcopy(raw_config)
        # Ensure deterministic SDPA attention backend unless explicitly set
        self.hf_config = Qwen3MoeConfig.from_dict(cfg_dict)
        if getattr(self.hf_config, "_attn_implementation", None) is None:
            self.hf_config._attn_implementation = "sdpa"
        self.storage_layout: Literal["fused_3d", "per_expert"] | None = None

    def detect_storage_layout(self, reader: SafetensorsReader) -> str:
        for l in range(self.get_num_layers()):
            if not self.is_moe_layer(l):
                continue
            if reader.has_key(f"model.layers.{l}.mlp.experts.gate_up_proj"):
                self.storage_layout = "fused_3d"
                return self.storage_layout
            if reader.has_key(f"model.layers.{l}.mlp.experts.0.gate_proj.weight"):
                self.storage_layout = "per_expert"
                return self.storage_layout
        self.storage_layout = "fused_3d"
        return self.storage_layout

    def get_num_layers(self) -> int:
        return int(self.hf_config.num_hidden_layers)

    def get_hidden_size(self) -> int:
        return int(self.hf_config.hidden_size)

    def is_moe_layer(self, layer_idx: int) -> bool:
        mlp_only = set(getattr(self.hf_config, "mlp_only_layers", []) or [])
        step = int(getattr(self.hf_config, "decoder_sparse_step", 1))
        num_experts = int(getattr(self.hf_config, "num_experts", 0))
        return (layer_idx not in mlp_only) and (num_experts > 0) and ((layer_idx + 1) % step == 0)

    def get_num_routed_experts(self, layer_idx: int) -> int:
        return int(self.hf_config.num_experts) if self.is_moe_layer(layer_idx) else 0

    def get_num_experts_per_tok(self, layer_idx: int) -> int:
        return int(self.hf_config.num_experts_per_tok) if self.is_moe_layer(layer_idx) else 0

    def get_routing_policy(self) -> Literal["renormalize", "keep_scale"]:
        return "renormalize" if bool(getattr(self.hf_config, "norm_topk_prob", True)) else "keep_scale"

    def load_embeddings(
        self, reader: SafetensorsReader, device: torch.device, dtype: torch.dtype
    ) -> nn.Module:
        with torch.device("meta"):
            emb = nn.Embedding(
                self.hf_config.vocab_size,
                self.hf_config.hidden_size,
                padding_idx=self.hf_config.pad_token_id,
            )
        weight = reader.get_tensor("model.embed_tokens.weight", device=device, dtype=dtype)
        emb.load_state_dict({"weight": weight}, strict=True, assign=True)
        emb.eval()
        return emb

    def build_rotary_emb(self, device: torch.device) -> nn.Module:
        rotary = Qwen3MoeRotaryEmbedding(config=self.hf_config)
        rotary.to(device=device)
        rotary.eval()
        return rotary

    def create_causal_mask(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor,
    ) -> torch.Tensor | None:
        mask_fn = (
            create_causal_mask
            if getattr(self.hf_config, "sliding_window", None) is None
            else create_sliding_window_causal_mask
        )
        return mask_fn(
            config=self.hf_config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache=None,
            position_ids=position_ids,
        )

    def load_layer(
        self,
        layer_idx: int,
        reader: SafetensorsReader,
        device: torch.device,
        dtype: torch.dtype,
    ) -> nn.Module:
        if self.storage_layout is None:
            self.detect_storage_layout(reader)

        prefix = f"model.layers.{layer_idx}."
        with torch.device("meta"):
            layer = Qwen3MoeDecoderLayer(self.hf_config, layer_idx)

        expected_keys = set(layer.state_dict().keys())
        layer_state: dict[str, torch.Tensor] = {}

        if self.is_moe_layer(layer_idx) and self.storage_layout == "per_expert":
            num_experts = self.get_num_routed_experts(layer_idx)
            # Load non-expert tensors directly
            for rel_key in expected_keys:
                if rel_key in ("mlp.experts.gate_up_proj", "mlp.experts.down_proj"):
                    continue
                layer_state[rel_key] = reader.get_tensor(prefix + rel_key, device=device, dtype=dtype)

            # Fuse per-expert safetensors into Qwen3MoeExperts 3D parameters on target device
            gate_up_list: list[torch.Tensor] = []
            down_list: list[torch.Tensor] = []
            for e in range(num_experts):
                g = reader.get_tensor(f"{prefix}mlp.experts.{e}.gate_proj.weight", device=device, dtype=dtype)
                u = reader.get_tensor(f"{prefix}mlp.experts.{e}.up_proj.weight", device=device, dtype=dtype)
                d = reader.get_tensor(f"{prefix}mlp.experts.{e}.down_proj.weight", device=device, dtype=dtype)
                gate_up_list.append(torch.cat([g, u], dim=0))
                down_list.append(d)
            layer_state["mlp.experts.gate_up_proj"] = torch.stack(gate_up_list, dim=0)
            layer_state["mlp.experts.down_proj"] = torch.stack(down_list, dim=0)
        else:
            for rel_key in expected_keys:
                layer_state[rel_key] = reader.get_tensor(prefix + rel_key, device=device, dtype=dtype)

        layer.load_state_dict(layer_state, strict=True, assign=True)
        layer.eval()
        return layer

    def load_final_norm_and_lm_head(
        self,
        reader: SafetensorsReader,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[nn.Module, nn.Module]:
        with torch.device("meta"):
            norm = Qwen3MoeRMSNorm(self.hf_config.hidden_size, eps=self.hf_config.rms_norm_eps)
            lm_head = nn.Linear(self.hf_config.hidden_size, self.hf_config.vocab_size, bias=False)

        norm_w = reader.get_tensor("model.norm.weight", device=device, dtype=dtype)
        norm.load_state_dict({"weight": norm_w}, strict=True, assign=True)

        if reader.has_key("lm_head.weight"):
            lm_w = reader.get_tensor("lm_head.weight", device=device, dtype=dtype)
        else:
            # Tied word embeddings
            lm_w = reader.get_tensor("model.embed_tokens.weight", device=device, dtype=dtype)
        lm_head.load_state_dict({"weight": lm_w}, strict=True, assign=True)

        norm.eval()
        lm_head.eval()
        return norm, lm_head

    def get_non_layer_weight_keys(self, reader: SafetensorsReader) -> list[str]:
        return sorted(k for k in reader.keys() if not k.startswith("model.layers."))  # noqa: SIM118

    @torch.no_grad()
    def forward_layer(
        self,
        layer: nn.Module,
        layer_idx: int,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        position_ids: torch.Tensor,
        causal_mask: torch.Tensor | None,
        valid_mask: torch.Tensor,
        collect_stats: bool = False,
        token_mask: torch.Tensor | None = None,
        expert_chunk_size: int | None = None,
    ) -> LayerForwardOutput:
        if not collect_stats and expert_chunk_size is None:
            out = layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                cache=None,
                use_cache=False,
                position_embeddings=position_embeddings,
            )
            return LayerForwardOutput(hidden_states=out)

        if not isinstance(layer.mlp, Qwen3MoeSparseMoeBlock):
            out = layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                cache=None,
                use_cache=False,
                position_embeddings=position_embeddings,
            )
            return LayerForwardOutput(hidden_states=out)

        # Self-Attention block (exact match with Qwen3MoeDecoderLayer.forward)
        residual = hidden_states
        normed = layer.input_layernorm(hidden_states)
        attn_out, _ = layer.self_attn(
            hidden_states=normed,
            attention_mask=causal_mask,
            position_ids=position_ids,
            cache=None,
            use_cache=False,
            position_embeddings=position_embeddings,
        )
        hidden_states = residual + attn_out

        # MoE block with exact HOPE & Super-Expert instrumentation
        residual = hidden_states
        mlp_in = layer.post_attention_layernorm(hidden_states)

        bsz, seq_len, hidden_dim = mlp_in.shape
        flat_in = mlp_in.view(-1, hidden_dim)
        num_tokens = flat_in.shape[0]
        device = flat_in.device

        _, routing_weights, selected_experts = layer.mlp.gate(flat_in)
        experts = layer.mlp.experts
        num_experts = int(experts.num_experts)
        top_k = int(selected_experts.shape[1])

        valid_flat = valid_mask.reshape(-1).to(device=device, dtype=torch.bool)
        if token_mask is not None:
            masked_flat = valid_flat & token_mask.reshape(-1).to(device=device, dtype=torch.bool)
        else:
            masked_flat = valid_flat

        final_mlp = torch.zeros_like(flat_in)
        expert_max_abs = torch.zeros((num_experts,), dtype=torch.float32, device=device)
        norms_all = torch.zeros((num_tokens, top_k), dtype=torch.float32, device=device)

        expert_mask = F.one_hot(selected_experts, num_classes=num_experts + 1).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        # Process active experts (optionally chunked for ultra-large models)
        hit_ids = [int(x[0]) for x in expert_hit if int(x[0]) < num_experts]
        chunk = expert_chunk_size or max(len(hit_ids), 1)
        for c_start in range(0, len(hit_ids), chunk):
            for expert_idx in hit_ids[c_start : c_start + chunk]:
                top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
                current_state = flat_in[token_idx]
                gate, up = F.linear(current_state, experts.gate_up_proj[expert_idx]).chunk(2, dim=-1)
                act = experts.act_fn(gate) * up
                raw_out = F.linear(act, experts.down_proj[expert_idx])

                # Super-Expert peak activation on all valid (non-pad) tokens
                valid_sel = valid_flat[token_idx]
                if valid_sel.any():
                    peak = raw_out[valid_sel].abs().max().to(torch.float32)
                    expert_max_abs[expert_idx] = torch.maximum(expert_max_abs[expert_idx], peak)

                # HOPE L2 norm ||f_i(x)||_2 on masked tokens
                masked_sel = masked_flat[token_idx]
                if masked_sel.any():
                    sub_norms = raw_out[masked_sel].float().norm(dim=-1)
                    norms_all[token_idx[masked_sel], top_k_pos[masked_sel]] = sub_norms

                weighted = raw_out * routing_weights[token_idx, top_k_pos, None]
                final_mlp.index_add_(0, token_idx, weighted.to(final_mlp.dtype))

        out_hidden = residual + final_mlp.reshape(bsz, seq_len, hidden_dim)

        return LayerForwardOutput(
            hidden_states=out_hidden,
            topk_indices=selected_experts[masked_flat],
            topk_weights=routing_weights[masked_flat],
            expert_output_norms=norms_all[masked_flat],
            expert_max_abs=expert_max_abs,
        )

    def extract_layer_state_dict(
        self,
        layer: nn.Module,
        layer_idx: int,
    ) -> dict[str, torch.Tensor]:
        prefix = f"model.layers.{layer_idx}."
        sd = layer.state_dict()
        out: dict[str, torch.Tensor] = {}

        if self.is_moe_layer(layer_idx) and self.storage_layout == "per_expert":
            for rel_key, tensor in sd.items():
                if rel_key == "mlp.experts.gate_up_proj":
                    t_cpu = tensor.detach().cpu()
                    for e in range(t_cpu.shape[0]):
                        g, u = t_cpu[e].chunk(2, dim=0)
                        out[f"{prefix}mlp.experts.{e}.gate_proj.weight"] = g.contiguous()
                        out[f"{prefix}mlp.experts.{e}.up_proj.weight"] = u.contiguous()
                elif rel_key == "mlp.experts.down_proj":
                    t_cpu = tensor.detach().cpu()
                    for e in range(t_cpu.shape[0]):
                        out[f"{prefix}mlp.experts.{e}.down_proj.weight"] = t_cpu[e].contiguous()
                else:
                    out[prefix + rel_key] = tensor.detach().cpu().contiguous()
        else:
            for rel_key, tensor in sd.items():
                out[prefix + rel_key] = tensor.detach().cpu().contiguous()
        return out

    def prune_layer(
        self,
        layer: nn.Module,
        layer_idx: int,
        keep_indices: list[int],
        replacement_mode: Literal["physical_slice", "keep_scale", "tilted_novice"] = "physical_slice",
    ) -> tuple[nn.Module, dict[str, torch.Tensor]]:
        if not self.is_moe_layer(layer_idx) or not isinstance(layer.mlp, Qwen3MoeSparseMoeBlock):
            return layer, self.extract_layer_state_dict(layer, layer_idx)

        if replacement_mode != "physical_slice":
            raise NotImplementedError(
                f"replacement_mode='{replacement_mode}' is reserved for future custom-runtime extensions. "
                "Use 'physical_slice' for standard llama.cpp / vLLM compatibility."
            )

        keep_t = torch.tensor(keep_indices, dtype=torch.long, device=layer.mlp.gate.weight.device)
        new_num_experts = len(keep_indices)
        if new_num_experts < int(layer.mlp.gate.top_k):
            raise ValueError(
                f"Layer {layer_idx}: kept experts ({new_num_experts}) < top_k ({layer.mlp.gate.top_k})"
            )

        # Slice router weights
        layer.mlp.gate.weight = nn.Parameter(
            layer.mlp.gate.weight.data.index_select(0, keep_t).contiguous(),
            requires_grad=False,
        )
        layer.mlp.gate.num_experts = new_num_experts

        # Slice 3D expert weights
        layer.mlp.experts.gate_up_proj = nn.Parameter(
            layer.mlp.experts.gate_up_proj.data.index_select(0, keep_t).contiguous(),
            requires_grad=False,
        )
        layer.mlp.experts.down_proj = nn.Parameter(
            layer.mlp.experts.down_proj.data.index_select(0, keep_t).contiguous(),
            requires_grad=False,
        )
        layer.mlp.experts.num_experts = new_num_experts

        return layer, self.extract_layer_state_dict(layer, layer_idx)

    def update_config(self, orig_config: dict[str, Any], plan: PruningPlan) -> dict[str, Any]:
        new_cfg = copy.deepcopy(orig_config)
        moe_specs = [spec for spec in plan.layers.values() if spec.is_moe]
        if not moe_specs:
            return new_cfg

        kept_counts = sorted({spec.kept_num_experts for spec in moe_specs})
        if len(kept_counts) == 1:
            new_cfg["num_experts"] = kept_counts[0]
            if "num_local_experts" in new_cfg:
                new_cfg["num_local_experts"] = kept_counts[0]
        else:
            # Non-uniform schedule (for future custom engine builds)
            new_cfg["num_experts"] = max(kept_counts)
            if "num_local_experts" in new_cfg:
                new_cfg["num_local_experts"] = max(kept_counts)
            new_cfg["num_experts_per_layer"] = {
                str(spec.layer_idx): spec.kept_num_experts for spec in sorted(moe_specs, key=lambda s: s.layer_idx)
            }
        return new_cfg
