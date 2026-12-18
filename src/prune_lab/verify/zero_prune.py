"""Low-VRAM layer-by-layer logit equivalence verification (supports 32B+ models on 32GB VRAM)."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import torch

from prune_lab.adapters.registry import create_adapter
from prune_lab.engine.runner import resolve_device, resolve_dtype
from prune_lab.engine.safetensors_io import SafetensorsReader, resolve_model_dir


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def compute_streaming_logits(
    model_id_or_dir: str | Path,
    input_ids_list: list[list[int]],
    device_str: str = "cuda",
    dtype_str: str = "bfloat16",
) -> list[torch.Tensor]:
    """Compute final LM logits for a small probe set one layer at a time (never loads full model)."""
    model_dir = resolve_model_dir(str(model_id_or_dir))
    adapter = create_adapter(model_dir)
    device = resolve_device(device_str)
    dtype = resolve_dtype(dtype_str)

    max_len = max(len(x) for x in input_ids_list)
    bsz = len(input_ids_list)
    ids_t = torch.zeros((bsz, max_len), dtype=torch.long)
    attn_t = torch.zeros((bsz, max_len), dtype=torch.long)
    lengths: list[int] = []
    for i, seq in enumerate(input_ids_list):
        l = len(seq)
        lengths.append(l)
        ids_t[i, :l] = torch.tensor(seq, dtype=torch.long)
        attn_t[i, :l] = 1

    with SafetensorsReader(model_dir) as reader:
        adapter.detect_storage_layout(reader)
        embed = adapter.load_embeddings(reader, device=device, dtype=dtype)
        hidden = embed(ids_t.to(device=device))
        del embed
        _clear_cuda()

        rotary_emb = adapter.build_rotary_emb(device=device)
        pos_ids = torch.arange(max_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
        attn_dev = attn_t.to(device=device)
        causal_mask = adapter.create_causal_mask(
            inputs_embeds=hidden,
            attention_mask=attn_dev,
            position_ids=pos_ids,
        )
        pos_emb = rotary_emb(hidden, position_ids=pos_ids)
        valid_mask = attn_dev.bool()

        for layer_idx in range(adapter.get_num_layers()):
            layer = adapter.load_layer(layer_idx, reader, device=device, dtype=dtype)
            out = adapter.forward_layer(
                layer=layer,
                layer_idx=layer_idx,
                hidden_states=hidden,
                position_embeddings=pos_emb,
                position_ids=pos_ids,
                causal_mask=causal_mask,
                valid_mask=valid_mask,
                collect_stats=False,
            )
            hidden = out.hidden_states
            del layer
            _clear_cuda()

        del rotary_emb
        norm, lm_head = adapter.load_final_norm_and_lm_head(reader, device=device, dtype=dtype)
        logits = lm_head(norm(hidden)).float().cpu()
        del norm, lm_head, hidden
        _clear_cuda()

    return [logits[i, : lengths[i]].clone() for i in range(bsz)]


def verify_zero_prune_equivalence(
    orig_model_id: str | Path,
    pruned_model_id: str | Path,
    input_ids_list: list[list[int]],
    device_str: str = "cuda",
    dtype_str: str = "bfloat16",
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Compare original vs pruned model logits sequentially (safe for 32B+ models on single GPU)."""
    orig_logits = compute_streaming_logits(
        orig_model_id, input_ids_list, device_str=device_str, dtype_str=dtype_str
    )
    pruned_logits = compute_streaming_logits(
        pruned_model_id, input_ids_list, device_str=device_str, dtype_str=dtype_str
    )

    max_abs = 0.0
    total_abs = 0.0
    total_elems = 0
    matched_argmax = 0
    total_tokens = 0

    for a, b in zip(orig_logits, pruned_logits):
        diff = (a - b).abs()
        max_abs = max(max_abs, float(diff.max().item()))
        total_abs += float(diff.sum().item())
        total_elems += diff.numel()
        matched_argmax += int((a.argmax(dim=-1) == b.argmax(dim=-1)).sum().item())
        total_tokens += int(a.shape[0])

    mean_abs = total_abs / max(total_elems, 1)
    argmax_rate = matched_argmax / max(total_tokens, 1)
    return {
        "num_samples": len(input_ids_list),
        "total_tokens": total_tokens,
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "argmax_match_rate": argmax_rate,
        "atol": atol,
        "passed": max_abs <= atol,
    }
