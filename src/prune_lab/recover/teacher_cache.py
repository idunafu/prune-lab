"""Scalable memmap-backed offline Top-K (+ tail) teacher logit cache for distillation.

Supports two teacher forward backends:
  - "streaming": single-layer streaming engine (fits 60 GB teacher inside 32 GB RTX 5090).
  - "direct": loads full teacher onto GPU (fits 60 GB teacher on 80-96 GB Colab A100/H100/G4).
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM

from prune_lab.adapters.registry import create_adapter
from prune_lab.config.recover_config import TeacherCacheConfig
from prune_lab.data.dataset import CalibrationDataset
from prune_lab.engine.activation_store import ActivationStore
from prune_lab.engine.runner import (
    _embed_dataset_into_store,
    _prepare_batch_inputs,
    resolve_device,
    resolve_dtype,
)
from prune_lab.engine.safetensors_io import SafetensorsReader, resolve_model_dir


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _truncate_dataset_lengths(dataset: CalibrationDataset, max_seq_len: int | None) -> list[int]:
    if max_seq_len is None:
        return list(dataset.seq_lengths)
    return [min(l, max_seq_len) for l in dataset.seq_lengths]


def _compute_target_offsets(seq_lengths: list[int]) -> np.ndarray:
    t_lens = [max(0, l - 1) for l in seq_lengths]
    offsets = np.zeros(len(t_lens) + 1, dtype=np.int64)
    if t_lens:
        np.cumsum(t_lens, out=offsets[1:])
    return offsets


@torch.no_grad()
def _extract_topk_chunked(
    hidden_seq: torch.Tensor,
    norm: torch.nn.Module,
    lm_head: torch.nn.Module,
    *,
    top_k: int,
    temperature: float,
    chunk_tokens: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Top-K (ids, logprobs) and residual tail prob from hidden states (L-1, H) in chunks."""
    num_tokens = hidden_seq.shape[0]
    ids_out = np.empty((num_tokens, top_k), dtype=np.int32)
    lps_out = np.empty((num_tokens, top_k), dtype=np.float16)
    tail_out = np.empty((num_tokens,), dtype=np.float16)

    for start in range(0, num_tokens, chunk_tokens):
        end = min(start + chunk_tokens, num_tokens)
        h_chunk = hidden_seq[start:end]
        logits = lm_head(norm(h_chunk)).float()
        if temperature != 1.0:
            logits = logits / temperature
        log_probs = F.log_softmax(logits, dim=-1)
        k_eff = min(top_k, log_probs.shape[-1])
        tk_lps, tk_ids = torch.topk(log_probs, k=k_eff, dim=-1)
        tk_probs_sum = torch.exp(tk_lps).sum(dim=-1)
        tail_p = torch.clamp(1.0 - tk_probs_sum, min=0.0, max=1.0)

        ids_out[start:end, :k_eff] = tk_ids.cpu().numpy().astype(np.int32)
        lps_out[start:end, :k_eff] = tk_lps.cpu().numpy().astype(np.float16)
        if k_eff < top_k:
            ids_out[start:end, k_eff:] = 0
            lps_out[start:end, k_eff:] = np.float16(-1e4)
        tail_out[start:end] = tail_p.cpu().numpy().astype(np.float16)

    return ids_out, lps_out, tail_out


def _build_cache_streaming(
    cfg: TeacherCacheConfig,
    dataset: CalibrationDataset,
    seq_lengths: list[int],
    target_offsets: np.ndarray,
    topk_ids_mm: np.memmap,
    topk_lps_mm: np.memmap,
    tail_p_mm: np.memmap,
) -> Path:
    device = resolve_device(cfg.device)
    dtype = resolve_dtype(cfg.dtype)
    model_dir = resolve_model_dir(cfg.orig_model_id)
    adapter = create_adapter(model_dir)

    # Truncate dataset sequences in-memory if max_seq_len is set
    if cfg.max_seq_len is not None:
        dataset.input_ids = [arr[: cfg.max_seq_len] for arr in dataset.input_ids]
        dataset.assistant_mask = [arr[: cfg.max_seq_len] for arr in dataset.assistant_mask]
        dataset.seq_lengths = [len(arr) for arr in dataset.input_ids]
        offsets = np.zeros(len(dataset.seq_lengths) + 1, dtype=np.int64)
        if dataset.seq_lengths:
            np.cumsum(dataset.seq_lengths, out=offsets[1:])
        dataset.sample_offsets = offsets
        dataset.total_tokens = int(offsets[-1])

    cache_dir = Path(cfg.cache_dir)
    store = ActivationStore(
        total_tokens=dataset.total_tokens,
        hidden_size=adapter.get_hidden_size(),
        sample_offsets=dataset.sample_offsets,
        dtype=dtype,
        backend=cfg.activation_backend,
        memmap_dir=cache_dir / "_act_tmp" if cfg.activation_backend == "memmap" else None,
        ping_pong=False,
    )

    try:
        with SafetensorsReader(model_dir) as reader:
            adapter.detect_storage_layout(reader)
            _embed_dataset_into_store(
                adapter,
                reader,
                dataset,
                store,
                batch_size=cfg.batch_size,
                device=device,
                dtype=dtype,
                to_read_slot=True,
            )
            rotary_emb = adapter.build_rotary_emb(device=device)
            num_layers = adapter.get_num_layers()

            for layer_idx in tqdm(range(num_layers), desc="Teacher streaming", unit="layer"):
                layer = adapter.load_layer(layer_idx, reader, device=device, dtype=dtype)
                for batch in dataset.iter_batches(batch_size=cfg.batch_size):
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
                del layer
                _clear_cuda()
            del rotary_emb

            norm, lm_head = adapter.load_final_norm_and_lm_head(reader, device=device, dtype=dtype)
            for batch in tqdm(
                dataset.iter_batches(batch_size=cfg.batch_size),
                total=(len(dataset) + cfg.batch_size - 1) // cfg.batch_size,
                desc="Teacher Top-K logits",
                unit="batch",
            ):
                h = store.read_batch(batch, device=device)
                for row_i, s_idx in enumerate(batch.sample_indices):
                    seq_len = seq_lengths[s_idx]
                    if seq_len < 2:
                        continue
                    t_start = int(target_offsets[s_idx])
                    t_end = int(target_offsets[s_idx + 1])
                    ids_np, lps_np, tail_np = _extract_topk_chunked(
                        h[row_i, : seq_len - 1],
                        norm,
                        lm_head,
                        top_k=cfg.top_k,
                        temperature=cfg.temperature,
                        chunk_tokens=cfg.lm_head_chunk_tokens,
                    )
                    topk_ids_mm[t_start:t_end] = ids_np
                    topk_lps_mm[t_start:t_end] = lps_np
                    tail_p_mm[t_start:t_end] = tail_np
            del norm, lm_head
            _clear_cuda()
    finally:
        store.close()
        tmp_dir = cache_dir / "_act_tmp"
        if tmp_dir.exists():
            for f in tmp_dir.iterdir():
                f.unlink(missing_ok=True)
            tmp_dir.rmdir()

    return model_dir


@torch.no_grad()
def _build_cache_direct(
    cfg: TeacherCacheConfig,
    dataset: CalibrationDataset,
    seq_lengths: list[int],
    target_offsets: np.ndarray,
    topk_ids_mm: np.memmap,
    topk_lps_mm: np.memmap,
    tail_p_mm: np.memmap,
) -> Path:
    device = resolve_device(cfg.device)
    dtype = resolve_dtype(cfg.dtype)
    model_dir = resolve_model_dir(cfg.orig_model_id)

    if cfg.max_seq_len is not None:
        dataset.input_ids = [arr[: cfg.max_seq_len] for arr in dataset.input_ids]
        dataset.assistant_mask = [arr[: cfg.max_seq_len] for arr in dataset.assistant_mask]
        dataset.seq_lengths = [len(arr) for arr in dataset.input_ids]

    with open(model_dir / "config.json", encoding="utf-8") as f:
        model_type = json.load(f).get("model_type")

    if model_type == "qwen3_moe":
        from prune_lab.recover.lora_student import load_bf16_qwen3_moe_direct

        model = load_bf16_qwen3_moe_direct(model_dir, device=device, compute_dtype=dtype)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            dtype=dtype,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
            trust_remote_code=False,
        ).to(device=device)
    model.eval()
    base_model = model.model
    lm_head = model.lm_head
    identity = torch.nn.Identity()

    try:
        for batch in tqdm(
            dataset.iter_batches(batch_size=cfg.batch_size),
            total=(len(dataset) + cfg.batch_size - 1) // cfg.batch_size,
            desc="Teacher direct Top-K",
            unit="batch",
        ):
            input_ids = batch.input_ids.to(device=device)
            attention_mask = batch.attention_mask.to(device=device)
            # Run base transformer (includes final RMSNorm), then chunk lm_head to avoid huge vocab alloc
            outputs = base_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            hidden = outputs.last_hidden_state  # (B, S, H), post-norm
            for row_i, s_idx in enumerate(batch.sample_indices):
                seq_len = seq_lengths[s_idx]
                if seq_len < 2:
                    continue
                t_start = int(target_offsets[s_idx])
                t_end = int(target_offsets[s_idx + 1])
                ids_np, lps_np, tail_np = _extract_topk_chunked(
                    hidden[row_i, : seq_len - 1],
                    identity,
                    lm_head,
                    top_k=cfg.top_k,
                    temperature=cfg.temperature,
                    chunk_tokens=cfg.lm_head_chunk_tokens,
                )
                topk_ids_mm[t_start:t_end] = ids_np
                topk_lps_mm[t_start:t_end] = lps_np
                tail_p_mm[t_start:t_end] = tail_np
    finally:
        del model
        _clear_cuda()

    return model_dir


def build_offline_teacher_cache(cfg: TeacherCacheConfig) -> Path:
    """Build a memmap-backed offline Top-K teacher logit cache for Router KD / LoRA KD."""
    t0 = time.perf_counter()
    cache_dir = Path(cfg.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    dataset = CalibrationDataset(cfg.data_path)
    seq_lengths = _truncate_dataset_lengths(dataset, cfg.max_seq_len)
    target_offsets = _compute_target_offsets(seq_lengths)
    total_targets = int(target_offsets[-1])

    ids_path = cache_dir / "topk_ids.int32.bin"
    lps_path = cache_dir / "topk_logprobs.fp16.bin"
    tail_path = cache_dir / "tail_prob.fp16.bin"
    offsets_path = cache_dir / "target_offsets.int64.npy"

    topk_ids_mm = np.memmap(ids_path, dtype=np.int32, mode="w+", shape=(total_targets, cfg.top_k))
    topk_lps_mm = np.memmap(lps_path, dtype=np.float16, mode="w+", shape=(total_targets, cfg.top_k))
    tail_p_mm = np.memmap(tail_path, dtype=np.float16, mode="w+", shape=(total_targets,))

    try:
        if cfg.mode == "streaming":
            model_dir = _build_cache_streaming(
                cfg, dataset, seq_lengths, target_offsets, topk_ids_mm, topk_lps_mm, tail_p_mm
            )
        elif cfg.mode == "direct":
            model_dir = _build_cache_direct(
                cfg, dataset, seq_lengths, target_offsets, topk_ids_mm, topk_lps_mm, tail_p_mm
            )
        else:
            raise ValueError(f"Unsupported cache mode: {cfg.mode}")
        topk_ids_mm.flush()
        topk_lps_mm.flush()
        tail_p_mm.flush()
    finally:
        del topk_ids_mm, topk_lps_mm, tail_p_mm

    np.save(offsets_path, target_offsets)

    meta = {
        "orig_model_id": str(cfg.orig_model_id),
        "resolved_model_dir": str(model_dir),
        "data_path": str(cfg.data_path),
        "mode": cfg.mode,
        "num_samples": len(seq_lengths),
        "total_targets": total_targets,
        "top_k": int(cfg.top_k),
        "temperature": float(cfg.temperature),
        "max_seq_len": cfg.max_seq_len,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    with open(cache_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    return cache_dir


class OfflineTeacherCache:
    """Zero-copy read-only memmap reader for offline Top-K teacher logits."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        with open(self.cache_dir / "meta.json", encoding="utf-8") as f:
            self.meta: dict[str, Any] = json.load(f)
        self.num_samples = int(self.meta["num_samples"])
        self.total_targets = int(self.meta["total_targets"])
        self.top_k = int(self.meta["top_k"])
        self.temperature = float(self.meta["temperature"])
        self.max_seq_len: int | None = self.meta.get("max_seq_len")
        self.target_offsets = np.load(self.cache_dir / "target_offsets.int64.npy")

        self.topk_ids = np.memmap(
            self.cache_dir / "topk_ids.int32.bin",
            dtype=np.int32,
            mode="r",
            shape=(self.total_targets, self.top_k),
        )
        self.topk_logprobs = np.memmap(
            self.cache_dir / "topk_logprobs.fp16.bin",
            dtype=np.float16,
            mode="r",
            shape=(self.total_targets, self.top_k),
        )
        self.tail_prob = np.memmap(
            self.cache_dir / "tail_prob.fp16.bin",
            dtype=np.float16,
            mode="r",
            shape=(self.total_targets,),
        )

    def get_sample(self, sample_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t0 = int(self.target_offsets[sample_idx])
        t1 = int(self.target_offsets[sample_idx + 1])
        return (
            np.array(self.topk_ids[t0:t1], copy=True),
            np.array(self.topk_logprobs[t0:t1], copy=True),
            np.array(self.tail_prob[t0:t1], copy=True),
        )
