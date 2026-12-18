"""Core layer-by-layer streaming engine for calibrate, solve, and sequential/cached pruning."""

from __future__ import annotations

import gc
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from prune_lab.adapters.base import LayerPruneSpec, ModelAdapter, PruningPlan
from prune_lab.adapters.registry import create_adapter
from prune_lab.config.prune_config import PruneRunConfig, PruningConfig, SuperExpertsConfig
from prune_lab.data.dataset import CalibrationBatch, CalibrationDataset
from prune_lab.engine.activation_store import ActivationStore
from prune_lab.engine.checkpoint import CheckpointState
from prune_lab.engine.safetensors_io import (
    SafetensorsReader,
    resolve_model_dir,
    save_safetensors_atomic,
)
from prune_lab.export.hf_exporter import export_hf_model
from prune_lab.export.report import build_report_markdown
from prune_lab.guards.super_experts import SuperExpertsResult, detect_super_experts
from prune_lab.hope.accumulator import HopeAccumulator, LayerHopeStats
from prune_lab.hope.qp_solver import solve_hope_qp
from prune_lab.hope.schedule import compute_layer_prune_counts


def resolve_dtype(name: str) -> torch.dtype:
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype: {name}")
    return mapping[name]


def resolve_device(device_str: str) -> torch.device:
    if device_str == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_str)


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _prepare_batch_inputs(
    adapter: ModelAdapter,
    rotary_emb: torch.nn.Module,
    batch: CalibrationBatch,
    hidden_states: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor | None, torch.Tensor, torch.Tensor]:
    bsz, seq_len, _ = hidden_states.shape
    position_ids = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
    attn_2d = batch.attention_mask.to(device=device)
    causal_mask = adapter.create_causal_mask(
        inputs_embeds=hidden_states,
        attention_mask=attn_2d,
        position_ids=position_ids,
    )
    position_embeddings = rotary_emb(hidden_states, position_ids=position_ids)
    valid_mask = attn_2d.bool()
    token_mask = batch.assistant_mask.to(device=device)
    return position_ids, position_embeddings, causal_mask, valid_mask, token_mask


@torch.no_grad()
def _embed_dataset_into_store(
    adapter: ModelAdapter,
    reader: SafetensorsReader,
    dataset: CalibrationDataset,
    store: ActivationStore,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    sample_indices: list[int] | None = None,
    *,
    to_read_slot: bool = True,
) -> None:
    embed = adapter.load_embeddings(reader, device=device, dtype=dtype)
    for batch in dataset.iter_batches(batch_size=batch_size, sample_indices=sample_indices):
        ids = batch.input_ids.to(device=device, non_blocking=True)
        h = embed(ids)
        store.write_batch(batch, h, to_read_slot=to_read_slot)
    store.flush()
    del embed
    _clear_cuda()


@torch.no_grad()
def run_preprofile_super_experts(
    adapter: ModelAdapter,
    reader: SafetensorsReader,
    dataset: CalibrationDataset,
    config: PruneRunConfig,
    device: torch.device,
    dtype: torch.dtype,
) -> SuperExpertsResult:
    """Lightweight stratified single-pass over all layers to detect global Super Experts."""
    num_layers = adapter.get_num_layers()
    moe_layers = [l for l in range(num_layers) if adapter.is_moe_layer(l)]
    if not config.super_experts.enabled:
        empty = {l: np.zeros((adapter.get_num_routed_experts(l),), dtype=np.float64) for l in moe_layers}
        return detect_super_experts(empty, config.super_experts)

    sub_indices = dataset.sample_stratified_indices(
        max_tokens=config.super_experts.preprofile_tokens,
        seed=config.execution.seed,
    )
    # Build a compact local subset offset map on RAM
    sub_lengths = [dataset.seq_lengths[i] for i in sub_indices]
    sub_offsets = np.zeros(len(dataset) + 1, dtype=np.int64)
    cursor = 0
    for idx, length in zip(sub_indices, sub_lengths):
        sub_offsets[idx] = cursor
        cursor += length
        sub_offsets[idx + 1] = cursor
    # Use direct index mapping via a mini store wrapper (subset-only compact RAM)
    compact_offsets = np.zeros(len(sub_indices) + 1, dtype=np.int64)
    np.cumsum(sub_lengths, out=compact_offsets[1:])
    idx_to_compact = {orig_i: pos for pos, orig_i in enumerate(sub_indices)}

    store = ActivationStore(
        total_tokens=int(compact_offsets[-1]),
        hidden_size=adapter.get_hidden_size(),
        sample_offsets=compact_offsets,
        dtype=dtype,
        backend="ram",
        ping_pong=False,
    )

    def remap_batch(b: CalibrationBatch) -> CalibrationBatch:
        return CalibrationBatch(
            sample_indices=[idx_to_compact[i] for i in b.sample_indices],
            input_ids=b.input_ids,
            attention_mask=b.attention_mask,
            assistant_mask=b.assistant_mask,
            seq_lengths=b.seq_lengths,
        )

    embed = adapter.load_embeddings(reader, device=device, dtype=dtype)
    for batch in dataset.iter_batches(batch_size=config.execution.batch_size, sample_indices=sub_indices):
        h = embed(batch.input_ids.to(device=device, non_blocking=True))
        store.write_batch(remap_batch(batch), h, to_read_slot=True)
    del embed
    _clear_cuda()

    rotary_emb = adapter.build_rotary_emb(device=device)
    max_abs_by_layer: dict[int, np.ndarray] = {}

    for layer_idx in tqdm(range(num_layers), desc="Pre-profiling Super Experts", unit="layer"):
        layer = adapter.load_layer(layer_idx, reader, device=device, dtype=dtype)
        is_moe = adapter.is_moe_layer(layer_idx)
        num_experts = adapter.get_num_routed_experts(layer_idx)
        peak = torch.zeros((num_experts,), dtype=torch.float64, device=device) if is_moe else None

        for batch in dataset.iter_batches(batch_size=config.execution.batch_size, sample_indices=sub_indices):
            cb = remap_batch(batch)
            h = store.read_batch(cb, device=device)
            pos_ids, pos_emb, causal_mask, valid_mask, token_mask = _prepare_batch_inputs(
                adapter, rotary_emb, batch, h, device
            )
            out = adapter.forward_layer(
                layer=layer,
                layer_idx=layer_idx,
                hidden_states=h,
                position_embeddings=pos_emb,
                position_ids=pos_ids,
                causal_mask=causal_mask,
                valid_mask=valid_mask,
                collect_stats=is_moe,
                token_mask=token_mask,
                expert_chunk_size=config.execution.expert_chunk_size,
            )
            if peak is not None and out.expert_max_abs is not None:
                peak = torch.maximum(peak, out.expert_max_abs.to(dtype=torch.float64))
            if layer_idx < num_layers - 1:
                store.write_batch(cb, out.hidden_states)

        if peak is not None:
            max_abs_by_layer[layer_idx] = peak.detach().cpu().numpy()
        del layer
        _clear_cuda()

    store.close()
    del rotary_emb
    return detect_super_experts(max_abs_by_layer, config.super_experts)


@torch.no_grad()
def run_calibrate(config: PruneRunConfig) -> dict[str, Any]:
    """Single-pass statistics collection across all layers (cached mode stage 1)."""
    out_dir = Path(config.output_dir)
    stats_dir = Path(config.stats_dir) if config.stats_dir else (out_dir / "stats")
    stats_dir.mkdir(parents=True, exist_ok=True)
    config.to_yaml(out_dir / "config.snapshot.yaml")

    model_dir = resolve_model_dir(config.model_id)
    adapter = create_adapter(model_dir)
    dataset = CalibrationDataset(config.calibration_data)
    device = resolve_device(config.execution.device)
    dtype = resolve_dtype(config.execution.dtype)

    memmap_dir = Path(config.execution.memmap_dir) if config.execution.memmap_dir else (out_dir / ".tmp_mmap")
    store = ActivationStore(
        total_tokens=dataset.total_tokens,
        hidden_size=adapter.get_hidden_size(),
        sample_offsets=dataset.sample_offsets,
        dtype=dtype,
        backend=config.execution.activation_store,
        memmap_dir=memmap_dir,
        ping_pong=False,
    )

    max_abs_by_layer: dict[int, np.ndarray] = {}
    num_layers = adapter.get_num_layers()
    moe_layer_experts: dict[int, int] = {}

    try:
        with SafetensorsReader(model_dir) as reader:
            adapter.detect_storage_layout(reader)
            _embed_dataset_into_store(
                adapter, reader, dataset, store, config.execution.batch_size, device, dtype, to_read_slot=True
            )
            rotary_emb = adapter.build_rotary_emb(device=device)

            for layer_idx in tqdm(range(num_layers), desc="Calibrating layers (1-pass)", unit="layer"):
                layer = adapter.load_layer(layer_idx, reader, device=device, dtype=dtype)
                is_moe = adapter.is_moe_layer(layer_idx)
                num_experts = adapter.get_num_routed_experts(layer_idx)
                acc = HopeAccumulator(layer_idx, num_experts, device=device) if is_moe else None
                if is_moe:
                    moe_layer_experts[layer_idx] = num_experts

                for batch in dataset.iter_batches(batch_size=config.execution.batch_size):
                    h = store.read_batch(batch, device=device)
                    pos_ids, pos_emb, causal_mask, valid_mask, token_mask = _prepare_batch_inputs(
                        adapter, rotary_emb, batch, h, device
                    )
                    out = adapter.forward_layer(
                        layer=layer,
                        layer_idx=layer_idx,
                        hidden_states=h,
                        position_embeddings=pos_emb,
                        position_ids=pos_ids,
                        causal_mask=causal_mask,
                        valid_mask=valid_mask,
                        collect_stats=is_moe,
                        token_mask=token_mask,
                        expert_chunk_size=config.execution.expert_chunk_size,
                    )
                    if acc is not None:
                        acc.update(
                            topk_indices=out.topk_indices,
                            topk_weights=out.topk_weights,
                            expert_output_norms=out.expert_output_norms,
                            expert_max_abs=out.expert_max_abs,
                            batch_total_tokens=int(valid_mask.sum().item()),
                        )
                    if layer_idx < num_layers - 1:
                        store.write_batch(batch, out.hidden_states)

                if acc is not None:
                    stats = acc.finalize()
                    stats.save_npz(stats_dir / f"layer_{layer_idx:03d}.npz")
                    max_abs_by_layer[layer_idx] = stats.max_abs

                del layer
                _clear_cuda()

            del rotary_emb
    finally:
        store.cleanup()

    super_experts = detect_super_experts(max_abs_by_layer, config.super_experts)
    super_experts.to_json(out_dir / "super_experts.json")

    meta = {
        "model_id": config.model_id,
        "model_type": adapter.model_type,
        "num_layers": num_layers,
        "moe_layer_experts": {str(k): v for k, v in sorted(moe_layer_experts.items())},
        "total_tokens": dataset.total_tokens,
    }
    with open(stats_dir / "stats_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    return {
        "stats_dir": str(stats_dir),
        "super_experts_path": str(out_dir / "super_experts.json"),
        "num_moe_layers": len(moe_layer_experts),
        "super_experts_count": len(super_experts.records),
    }


def run_solve(
    *,
    stats_dir: str | Path,
    pruning_config: PruningConfig,
    super_experts_config: SuperExpertsConfig,
    output_plan_path: str | Path,
    super_experts_output_path: str | Path | None = None,
) -> tuple[PruningPlan, SuperExpertsResult]:
    """Solve HOPE QPs offline from cached layer statistics (cached mode stage 2)."""
    sdir = Path(stats_dir)
    meta_path = sdir / "stats_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"stats_meta.json not found in {sdir}. Run `prune-lab calibrate` first.")
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    num_layers = int(meta["num_layers"])
    moe_layer_experts = {int(k): int(v) for k, v in meta["moe_layer_experts"].items()}

    stats_by_layer: dict[int, LayerHopeStats] = {}
    max_abs_by_layer: dict[int, np.ndarray] = {}
    for layer_idx in sorted(moe_layer_experts.keys()):
        npz_path = sdir / f"layer_{layer_idx:03d}.npz"
        st = LayerHopeStats.load_npz(npz_path)
        stats_by_layer[layer_idx] = st
        max_abs_by_layer[layer_idx] = st.max_abs

    super_experts = detect_super_experts(max_abs_by_layer, super_experts_config)
    if super_experts_output_path is not None:
        super_experts.to_json(super_experts_output_path)

    prune_counts = compute_layer_prune_counts(
        layer_expert_counts=moe_layer_experts,
        target_prune_ratio=pruning_config.target_prune_ratio,
        schedule=pruning_config.schedule,
        custom_layer_ratios=pruning_config.custom_layer_ratios,
        trapezoid_edge_fraction=pruning_config.trapezoid_edge_fraction,
        trapezoid_edge_scale=pruning_config.trapezoid_edge_scale,
    )

    layer_specs: dict[int, LayerPruneSpec] = {}
    for layer_idx in range(num_layers):
        if layer_idx not in stats_by_layer:
            layer_specs[layer_idx] = LayerPruneSpec(
                layer_idx=layer_idx,
                is_moe=False,
                orig_num_experts=0,
                keep_indices=[],
                prune_indices=[],
            )
            continue

        st = stats_by_layer[layer_idx]
        F = st.interaction_matrix()
        protected = super_experts.by_layer.get(layer_idx, [])
        res = solve_hope_qp(
            F=F,
            num_prune=prune_counts[layer_idx],
            protected_indices=protected,
            dead_indices=st.dead_experts(),
            solver=pruning_config.qp_solver,
            psd_projection=pruning_config.psd_projection,
            local_search_1swap=pruning_config.local_search_1swap,
        )
        layer_specs[layer_idx] = LayerPruneSpec(
            layer_idx=layer_idx,
            is_moe=True,
            orig_num_experts=st.num_experts,
            keep_indices=res.keep_indices,
            prune_indices=res.prune_indices,
            protected_indices=res.protected_indices,
            dead_pruned_indices=res.dead_pruned_indices,
            objective_value=res.objective_value,
            swaps_performed=res.swaps_performed,
        )

    plan = PruningPlan(
        model_type=str(meta["model_type"]),
        model_id=str(meta["model_id"]),
        method=pruning_config.method,
        schedule=pruning_config.schedule,
        replacement_mode=pruning_config.replacement_mode,
        target_prune_ratio=pruning_config.target_prune_ratio,
        layers=layer_specs,
    )
    plan.to_json(output_plan_path)
    return plan, super_experts


@torch.no_grad()
def _run_cached_export(
    config: PruneRunConfig,
    adapter: ModelAdapter,
    model_dir: Path,
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    plan_path = Path(config.plan_path) if config.plan_path else (out_dir / "plan.json")
    super_experts: SuperExpertsResult | None = None
    se_path = out_dir / "super_experts.json"

    if config.plan_path and plan_path.exists():
        plan = PruningPlan.from_json(plan_path)
        if se_path.exists():
            super_experts = SuperExpertsResult.from_json(se_path)
    else:
        stats_dir = Path(config.stats_dir) if config.stats_dir else (out_dir / "stats")
        if not (stats_dir / "stats_meta.json").exists():
            run_calibrate(config)
        plan, super_experts = run_solve(
            stats_dir=stats_dir,
            pruning_config=config.pruning,
            super_experts_config=config.super_experts,
            output_plan_path=out_dir / "plan.json",
            super_experts_output_path=se_path,
        )

    layer_cache_dir = out_dir / ".layer_cache"
    layer_cache_dir.mkdir(parents=True, exist_ok=True)
    num_layers = adapter.get_num_layers()

    with SafetensorsReader(model_dir) as reader:
        adapter.detect_storage_layout(reader)
        for layer_idx in tqdm(range(num_layers), desc="Slicing layers (cached plan)", unit="layer"):
            cache_file = layer_cache_dir / f"layer_{layer_idx:03d}.safetensors"
            if config.execution.resume and cache_file.exists():
                continue

            layer = adapter.load_layer(layer_idx, reader, device=device, dtype=dtype)
            spec = plan.layers[layer_idx]
            if spec.is_moe:
                _, sd = adapter.prune_layer(
                    layer,
                    layer_idx,
                    spec.keep_indices,
                    replacement_mode=config.pruning.replacement_mode,
                )
            else:
                sd = adapter.extract_layer_state_dict(layer, layer_idx)
            save_safetensors_atomic(sd, cache_file)
            del layer, sd
            _clear_cuda()

        export_info = export_hf_model(
            adapter=adapter,
            reader=reader,
            layer_cache_dir=layer_cache_dir,
            output_model_dir=out_dir / "model",
            plan=plan,
            super_experts=super_experts,
            shard_size_gb=config.export.shard_size_gb,
            copy_tokenizer=config.export.copy_tokenizer,
            write_manifest=config.export.write_manifest,
            dtype=dtype,
        )

    report_md = build_report_markdown(plan, super_experts=super_experts, export_info=export_info)
    (out_dir / "report.md").write_text(report_md, encoding="utf-8")

    if not config.execution.keep_layer_cache:
        shutil.rmtree(layer_cache_dir, ignore_errors=True)

    return {
        "mode": "cached",
        "output_dir": str(out_dir),
        "model_dir": str(out_dir / "model"),
        "plan_path": str(out_dir / "plan.json"),
        "report_path": str(out_dir / "report.md"),
        "export_info": export_info,
    }


@torch.no_grad()
def _run_sequential(
    config: PruneRunConfig,
    adapter: ModelAdapter,
    model_dir: Path,
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    dataset = CalibrationDataset(config.calibration_data)
    num_layers = adapter.get_num_layers()
    moe_layer_experts = {
        l: adapter.get_num_routed_experts(l) for l in range(num_layers) if adapter.is_moe_layer(l)
    }

    prune_counts = compute_layer_prune_counts(
        layer_expert_counts=moe_layer_experts,
        target_prune_ratio=config.pruning.target_prune_ratio,
        schedule=config.pruning.schedule,
        custom_layer_ratios=config.pruning.custom_layer_ratios,
        trapezoid_edge_fraction=config.pruning.trapezoid_edge_fraction,
        trapezoid_edge_scale=config.pruning.trapezoid_edge_scale,
    )

    layer_cache_dir = out_dir / ".layer_cache"
    layer_cache_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = layer_cache_dir / "checkpoint_state.json"
    stats_dir = Path(config.stats_dir) if config.stats_dir else (out_dir / "stats")
    if config.export.save_stats:
        stats_dir.mkdir(parents=True, exist_ok=True)

    # Lock-free resume: load checkpoint progress if requested and present
    if config.execution.resume and ckpt_path.exists():
        ckpt = CheckpointState.load(ckpt_path)
    else:
        ckpt = CheckpointState()

    se_path = out_dir / "super_experts.json"
    ping_pong = bool(config.execution.resume)
    memmap_dir = Path(config.execution.memmap_dir) if config.execution.memmap_dir else (layer_cache_dir / "mmap")

    store = ActivationStore(
        total_tokens=dataset.total_tokens,
        hidden_size=adapter.get_hidden_size(),
        sample_offsets=dataset.sample_offsets,
        dtype=dtype,
        backend="memmap" if ping_pong else config.execution.activation_store,
        memmap_dir=memmap_dir,
        ping_pong=ping_pong,
        initial_active_slot=ckpt.active_slot,
        load_existing=bool(config.execution.resume and ckpt.embed_initialized),
    )

    try:
        with SafetensorsReader(model_dir) as reader:
            adapter.detect_storage_layout(reader)

            # Step 1: Global Super Experts pre-profile (or reload on resume)
            if config.execution.resume and se_path.exists():
                super_experts = SuperExpertsResult.from_json(se_path)
            else:
                super_experts = run_preprofile_super_experts(
                    adapter=adapter,
                    reader=reader,
                    dataset=dataset,
                    config=config,
                    device=device,
                    dtype=dtype,
                )
                super_experts.to_json(se_path)

            # Step 2: Embed tokens if starting fresh
            if not ckpt.embed_initialized:
                _embed_dataset_into_store(
                    adapter,
                    reader,
                    dataset,
                    store,
                    config.execution.batch_size,
                    device,
                    dtype,
                    to_read_slot=True,
                )
                ckpt.embed_initialized = True
                ckpt.active_slot = store.active_slot
                ckpt.save(ckpt_path)

            rotary_emb = adapter.build_rotary_emb(device=device)
            start_layer = ckpt.last_completed_layer + 1

            for layer_idx in tqdm(
                range(start_layer, num_layers),
                initial=start_layer,
                total=num_layers,
                desc="Sequential 2-pass pruning",
                unit="layer",
            ):
                layer = adapter.load_layer(layer_idx, reader, device=device, dtype=dtype)
                is_moe = adapter.is_moe_layer(layer_idx)
                has_next = layer_idx < num_layers - 1

                if not is_moe:
                    if has_next:
                        for batch in dataset.iter_batches(batch_size=config.execution.batch_size):
                            h = store.read_batch(batch, device=device)
                            pos_ids, pos_emb, causal_mask, valid_mask, token_mask = _prepare_batch_inputs(
                                adapter, rotary_emb, batch, h, device
                            )
                            out = adapter.forward_layer(
                                layer=layer,
                                layer_idx=layer_idx,
                                hidden_states=h,
                                position_embeddings=pos_emb,
                                position_ids=pos_ids,
                                causal_mask=causal_mask,
                                valid_mask=valid_mask,
                                collect_stats=False,
                                token_mask=token_mask,
                            )
                            store.write_batch(batch, out.hidden_states)
                    sd = adapter.extract_layer_state_dict(layer, layer_idx)
                    save_safetensors_atomic(sd, layer_cache_dir / f"layer_{layer_idx:03d}.safetensors")
                    spec = LayerPruneSpec(
                        layer_idx=layer_idx,
                        is_moe=False,
                        orig_num_experts=0,
                        keep_indices=[],
                        prune_indices=[],
                    )
                else:
                    num_experts = adapter.get_num_routed_experts(layer_idx)
                    num_prune = prune_counts[layer_idx]
                    acc = HopeAccumulator(layer_idx, num_experts, device=device)

                    # Pass 1: collect HOPE stats (and directly advance H if num_prune == 0)
                    for batch in dataset.iter_batches(batch_size=config.execution.batch_size):
                        h = store.read_batch(batch, device=device)
                        pos_ids, pos_emb, causal_mask, valid_mask, token_mask = _prepare_batch_inputs(
                            adapter, rotary_emb, batch, h, device
                        )
                        out = adapter.forward_layer(
                            layer=layer,
                            layer_idx=layer_idx,
                            hidden_states=h,
                            position_embeddings=pos_emb,
                            position_ids=pos_ids,
                            causal_mask=causal_mask,
                            valid_mask=valid_mask,
                            collect_stats=True,
                            token_mask=token_mask,
                            expert_chunk_size=config.execution.expert_chunk_size,
                        )
                        acc.update(
                            topk_indices=out.topk_indices,
                            topk_weights=out.topk_weights,
                            expert_output_norms=out.expert_output_norms,
                            expert_max_abs=out.expert_max_abs,
                            batch_total_tokens=int(valid_mask.sum().item()),
                        )
                        if num_prune == 0 and has_next:
                            store.write_batch(batch, out.hidden_states)

                    stats = acc.finalize()
                    if config.export.save_stats:
                        stats.save_npz(stats_dir / f"layer_{layer_idx:03d}.npz")

                    protected = super_experts.by_layer.get(layer_idx, [])
                    solve_res = solve_hope_qp(
                        F=stats.interaction_matrix(),
                        num_prune=num_prune,
                        protected_indices=protected,
                        dead_indices=stats.dead_experts(),
                        solver=config.pruning.qp_solver,
                        psd_projection=config.pruning.psd_projection,
                        local_search_1swap=config.pruning.local_search_1swap,
                    )

                    layer, sd = adapter.prune_layer(
                        layer,
                        layer_idx,
                        solve_res.keep_indices,
                        replacement_mode=config.pruning.replacement_mode,
                    )
                    save_safetensors_atomic(sd, layer_cache_dir / f"layer_{layer_idx:03d}.safetensors")

                    # Pass 2: propagate pruned layer output into next layer's H
                    if num_prune > 0 and has_next:
                        for batch in dataset.iter_batches(batch_size=config.execution.batch_size):
                            h = store.read_batch(batch, device=device)
                            pos_ids, pos_emb, causal_mask, valid_mask, token_mask = _prepare_batch_inputs(
                                adapter, rotary_emb, batch, h, device
                            )
                            out = adapter.forward_layer(
                                layer=layer,
                                layer_idx=layer_idx,
                                hidden_states=h,
                                position_embeddings=pos_emb,
                                position_ids=pos_ids,
                                causal_mask=causal_mask,
                                valid_mask=valid_mask,
                                collect_stats=False,
                                token_mask=token_mask,
                                expert_chunk_size=config.execution.expert_chunk_size,
                            )
                            store.write_batch(batch, out.hidden_states)

                    spec = LayerPruneSpec(
                        layer_idx=layer_idx,
                        is_moe=True,
                        orig_num_experts=num_experts,
                        keep_indices=solve_res.keep_indices,
                        prune_indices=solve_res.prune_indices,
                        protected_indices=solve_res.protected_indices,
                        dead_pruned_indices=solve_res.dead_pruned_indices,
                        objective_value=solve_res.objective_value,
                        swaps_performed=solve_res.swaps_performed,
                    )

                new_slot = store.flip() if has_next else store.active_slot
                ckpt.record_layer(spec, active_slot=new_slot)
                ckpt.save(ckpt_path)

                del layer, sd
                _clear_cuda()

            del rotary_emb

            if config.export.save_stats:
                meta = {
                    "model_id": config.model_id,
                    "model_type": adapter.model_type,
                    "num_layers": num_layers,
                    "moe_layer_experts": {str(k): v for k, v in sorted(moe_layer_experts.items())},
                    "total_tokens": dataset.total_tokens,
                }
                with open(stats_dir / "stats_meta.json", "w", encoding="utf-8") as f:
                    json.dump(meta, f, indent=2, ensure_ascii=False)

            plan = PruningPlan(
                model_type=adapter.model_type,
                model_id=config.model_id,
                method=config.pruning.method,
                schedule=config.pruning.schedule,
                replacement_mode=config.pruning.replacement_mode,
                target_prune_ratio=config.pruning.target_prune_ratio,
                layers=ckpt.to_layer_specs(),
            )
            plan.to_json(out_dir / "plan.json")

            export_info = export_hf_model(
                adapter=adapter,
                reader=reader,
                layer_cache_dir=layer_cache_dir,
                output_model_dir=out_dir / "model",
                plan=plan,
                super_experts=super_experts,
                shard_size_gb=config.export.shard_size_gb,
                copy_tokenizer=config.export.copy_tokenizer,
                write_manifest=config.export.write_manifest,
                dtype=dtype,
            )
    finally:
        if not config.execution.keep_layer_cache:
            store.cleanup()
        else:
            store.close()

    report_md = build_report_markdown(plan, super_experts=super_experts, export_info=export_info)
    (out_dir / "report.md").write_text(report_md, encoding="utf-8")

    if not config.execution.keep_layer_cache:
        shutil.rmtree(layer_cache_dir, ignore_errors=True)

    return {
        "mode": "sequential",
        "output_dir": str(out_dir),
        "model_dir": str(out_dir / "model"),
        "plan_path": str(out_dir / "plan.json"),
        "report_path": str(out_dir / "report.md"),
        "export_info": export_info,
    }


def run_pruning(config: PruneRunConfig) -> dict[str, Any]:
    """Dispatch pruning run in either sequential (2-pass) or cached (1-pass plan) mode."""
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Informational snapshot only — never enforced as a lock
    config.to_yaml(out_dir / "config.snapshot.yaml")

    model_dir = resolve_model_dir(config.model_id)
    adapter = create_adapter(model_dir)
    device = resolve_device(config.execution.device)
    dtype = resolve_dtype(config.execution.dtype)

    if config.execution.mode == "cached":
        return _run_cached_export(config, adapter, model_dir, out_dir, device, dtype)
    if config.execution.mode == "sequential":
        return _run_sequential(config, adapter, model_dir, out_dir, device, dtype)
    raise ValueError(f"Unknown execution mode: {config.execution.mode}")
