"""Standard Hugging Face safetensors exporter (compatible with vLLM & llama.cpp)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from prune_lab.adapters.base import ModelAdapter, PruningPlan
from prune_lab.engine.safetensors_io import SafetensorsReader
from prune_lab.guards.super_experts import SuperExpertsResult

_COPY_PATTERNS = (
    "tokenizer*",
    "special_tokens_map.json",
    "generation_config.json",
    "chat_template*",
    "vocab*",
    "merges*",
    "*.model",
    "*.tiktoken",
    "added_tokens.json",
    "*.py",
)


def _tensor_nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def _copy_auxiliary_files(src_dir: Path, dst_dir: Path) -> list[str]:
    copied: list[str] = []
    seen: set[str] = set()
    skip = {"config.json", "model.safetensors.index.json", "pruning_manifest.json"}
    for pattern in _COPY_PATTERNS:
        for path in sorted(src_dir.glob(pattern)):
            if not path.is_file() or path.name in skip or path.name in seen:
                continue
            shutil.copy2(path, dst_dir / path.name)
            seen.add(path.name)
            copied.append(path.name)
    return copied


def export_hf_model(
    *,
    adapter: ModelAdapter,
    reader: SafetensorsReader,
    layer_cache_dir: Path,
    output_model_dir: Path,
    plan: PruningPlan,
    super_experts: SuperExpertsResult | None,
    shard_size_gb: float = 4.5,
    copy_tokenizer: bool = True,
    write_manifest: bool = True,
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Assemble non-layer weights + cached pruned layers into standard HF safetensors shards."""
    output_model_dir.mkdir(parents=True, exist_ok=True)
    max_shard_bytes = int(shard_size_gb * (1024**3))

    temp_shards: list[tuple[Path, list[str]]] = []
    current_tensors: dict[str, torch.Tensor] = {}
    current_bytes = 0
    total_size = 0

    def flush_shard() -> None:
        nonlocal current_tensors, current_bytes
        if not current_tensors:
            return
        idx = len(temp_shards) + 1
        tmp_path = output_model_dir / f".shard_tmp_{idx:05d}.safetensors"
        save_file(current_tensors, str(tmp_path))
        temp_shards.append((tmp_path, list(current_tensors.keys())))
        current_tensors = {}
        current_bytes = 0

    def add_tensor(key: str, tensor: torch.Tensor) -> None:
        nonlocal current_bytes, total_size
        t_cpu = tensor.detach().to(device="cpu").contiguous()
        nbytes = _tensor_nbytes(t_cpu)
        if current_tensors and current_bytes + nbytes > max_shard_bytes:
            flush_shard()
        current_tensors[key] = t_cpu
        current_bytes += nbytes
        total_size += nbytes

    # 1. Non-layer weights (embed_tokens, model.norm, lm_head, etc.)
    for key in adapter.get_non_layer_weight_keys(reader):
        add_tensor(key, reader.get_tensor(key, device="cpu", dtype=dtype))

    # 2. Layer weights in layer order from atomic per-layer cache
    num_layers = adapter.get_num_layers()
    for layer_idx in range(num_layers):
        layer_file = layer_cache_dir / f"layer_{layer_idx:03d}.safetensors"
        if not layer_file.exists():
            raise FileNotFoundError(f"Missing cached layer weights: {layer_file}")
        with safe_open(layer_file, framework="pt", device="cpu") as f:
            for key in sorted(f.keys()):
                add_tensor(key, f.get_tensor(key))

    flush_shard()

    # Finalize shard filenames and optional index.json
    num_shards = len(temp_shards)
    weight_map: dict[str, str] = {}
    shard_files: list[str] = []

    if num_shards == 1:
        tmp_path, keys = temp_shards[0]
        final_name = "model.safetensors"
        tmp_path.replace(output_model_dir / final_name)
        shard_files.append(final_name)
        for k in keys:
            weight_map[k] = final_name
    else:
        for i, (tmp_path, keys) in enumerate(temp_shards, start=1):
            final_name = f"model-{i:05d}-of-{num_shards:05d}.safetensors"
            tmp_path.replace(output_model_dir / final_name)
            shard_files.append(final_name)
            for k in keys:
                weight_map[k] = final_name
        index_payload = {
            "metadata": {"total_size": total_size},
            "weight_map": weight_map,
        }
        with open(output_model_dir / "model.safetensors.index.json", "w", encoding="utf-8") as f:
            json.dump(index_payload, f, indent=2, sort_keys=True)

    # 3. Updated config.json
    new_config = adapter.update_config(adapter.raw_config, plan)
    with open(output_model_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(new_config, f, indent=2, ensure_ascii=False)

    # 4. Copy tokenizer & auxiliary files
    copied_files: list[str] = []
    if copy_tokenizer:
        copied_files = _copy_auxiliary_files(adapter.model_dir, output_model_dir)

    # 5. Pruning manifest for downstream inspection / custom engine support
    if write_manifest:
        manifest = {
            "format_version": "1.0",
            "model_type": adapter.model_type,
            "source_model_id": plan.model_id,
            "storage_layout": getattr(adapter, "storage_layout", "unknown"),
            "routing_policy": adapter.get_routing_policy(),
            "standard_hf_compatible": plan.is_uniform and plan.replacement_mode == "physical_slice",
            "method": plan.method,
            "schedule": plan.schedule,
            "replacement_mode": plan.replacement_mode,
            "target_prune_ratio": plan.target_prune_ratio,
            "total_weight_bytes": total_size,
            "num_shards": num_shards,
            "super_experts_count": len(super_experts.records) if super_experts else 0,
            "layers": {
                str(l): {
                    "is_moe": spec.is_moe,
                    "orig_num_experts": spec.orig_num_experts,
                    "kept_num_experts": spec.kept_num_experts,
                    "keep_indices": spec.keep_indices,
                    "prune_indices": spec.prune_indices,
                    "protected_indices": spec.protected_indices,
                    "dead_pruned_indices": spec.dead_pruned_indices,
                }
                for l, spec in sorted(plan.layers.items())
            },
        }
        with open(output_model_dir / "pruning_manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)

    return {
        "output_model_dir": str(output_model_dir),
        "num_shards": num_shards,
        "shard_files": shard_files,
        "total_weight_bytes": total_size,
        "copied_files": copied_files,
        "new_config": new_config,
    }
