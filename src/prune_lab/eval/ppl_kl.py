"""Tier 1: Low-VRAM layer-by-layer streaming PPL and Top-K+Tail KL Divergence evaluator."""

from __future__ import annotations

import gc
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from prune_lab.adapters.registry import create_adapter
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


def _build_token_meta(dataset: CalibrationDataset) -> tuple[np.ndarray, list[str], list[str], np.ndarray]:
    """Compute flat shift-target offsets (seq_len - 1 per sample) and per-sample metadata."""
    target_lengths = [max(0, l - 1) for l in dataset.seq_lengths]
    offsets = np.zeros(len(target_lengths) + 1, dtype=np.int64)
    if target_lengths:
        np.cumsum(target_lengths, out=offsets[1:])
    return offsets, dataset.categories, dataset.languages, np.array(target_lengths, dtype=np.int64)


@torch.no_grad()
def _stream_final_hidden(
    model_id_or_dir: str | Path,
    dataset: CalibrationDataset,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[ActivationStore, Path]:
    """Stream all layers once into a RAM ActivationStore holding post-final-layer hidden states."""
    model_dir = resolve_model_dir(str(model_id_or_dir))
    adapter = create_adapter(model_dir)
    store = ActivationStore(
        total_tokens=dataset.total_tokens,
        hidden_size=adapter.get_hidden_size(),
        sample_offsets=dataset.sample_offsets,
        dtype=dtype,
        backend="ram",
        ping_pong=False,
    )

    with SafetensorsReader(model_dir) as reader:
        adapter.detect_storage_layout(reader)
        _embed_dataset_into_store(
            adapter, reader, dataset, store, batch_size=batch_size, device=device, dtype=dtype, to_read_slot=True
        )
        rotary_emb = adapter.build_rotary_emb(device=device)
        num_layers = adapter.get_num_layers()

        for layer_idx in tqdm(range(num_layers), desc=f"Streaming eval ({Path(model_dir).name})", unit="layer"):
            layer = adapter.load_layer(layer_idx, reader, device=device, dtype=dtype)
            for batch in dataset.iter_batches(batch_size=batch_size):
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

    return store, model_dir


def _finalize_group_metrics(
    accum: dict[str, dict[str, float]],
    *,
    has_teacher: bool,
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for key in sorted(accum.keys()):
        g = accum[key]
        n = max(g["tokens"], 1.0)
        mean_nll = g["nll"] / n
        ppl = math.exp(min(mean_nll, 50.0))
        entry: dict[str, float] = {
            "tokens": int(g["tokens"]),
            "nll": round(mean_nll, 6),
            "ppl": round(ppl, 4),
        }
        if has_teacher:
            t_nll = g["teacher_nll"] / n
            t_ppl = math.exp(min(t_nll, 50.0))
            entry["orig_ppl"] = round(t_ppl, 4)
            entry["delta_ppl"] = round(ppl - t_ppl, 4)
            entry["kl_div"] = round(g["kl"] / n, 6)
            entry["top1_match"] = round(g["top1_match"] / n, 4)
        out[key] = entry
    return out


@torch.no_grad()
def build_teacher_cache(
    *,
    orig_model_id: str | Path,
    eval_data_path: str | Path,
    cache_path: str | Path,
    top_k: int = 64,
    batch_size: int = 8,
    device_str: str = "cuda",
    dtype_str: str = "bfloat16",
) -> Path:
    """Run original model layer-by-layer and cache per-token NLL + Top-K logprobs for reuse."""
    dataset = CalibrationDataset(eval_data_path)
    device = resolve_device(device_str)
    dtype = resolve_dtype(dtype_str)

    store, model_dir = _stream_final_hidden(orig_model_id, dataset, batch_size, device, dtype)
    adapter = create_adapter(model_dir)

    target_offsets, _, _, _ = _build_token_meta(dataset)
    total_targets = int(target_offsets[-1])

    nll_arr = np.zeros((total_targets,), dtype=np.float32)
    topk_ids_arr = np.zeros((total_targets, top_k), dtype=np.int32)
    topk_lps_arr = np.zeros((total_targets, top_k), dtype=np.float16)

    try:
        with SafetensorsReader(model_dir) as reader:
            norm, lm_head = adapter.load_final_norm_and_lm_head(reader, device=device, dtype=dtype)
            for batch in dataset.iter_batches(batch_size=batch_size):
                h = store.read_batch(batch, device=device)
                logits = lm_head(norm(h))  # (B, S, V)
                for row_i, s_idx in enumerate(batch.sample_indices):
                    seq_len = batch.seq_lengths[row_i]
                    if seq_len < 2:
                        continue
                    t_start = int(target_offsets[s_idx])
                    t_end = int(target_offsets[s_idx + 1])
                    seq_logits = logits[row_i, : seq_len - 1].float()  # (L-1, V)
                    log_probs = F.log_softmax(seq_logits, dim=-1)
                    targets = batch.input_ids[row_i, 1:seq_len].to(device=device)

                    nll = -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                    k_eff = min(top_k, log_probs.shape[-1])
                    tk_lps, tk_ids = torch.topk(log_probs, k=k_eff, dim=-1)

                    nll_arr[t_start:t_end] = nll.cpu().numpy()
                    topk_ids_arr[t_start:t_end, :k_eff] = tk_ids.cpu().numpy().astype(np.int32)
                    topk_lps_arr[t_start:t_end, :k_eff] = tk_lps.cpu().numpy().astype(np.float16)
            del norm, lm_head
            _clear_cuda()
    finally:
        store.close()

    out = Path(cache_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        orig_model_id=str(orig_model_id),
        eval_data_path=str(eval_data_path),
        top_k=np.int32(top_k),
        nll=nll_arr,
        topk_ids=topk_ids_arr,
        topk_logprobs=topk_lps_arr,
    )
    tmp.replace(out)
    return out


@torch.no_grad()
def evaluate_ppl_kl(
    *,
    pruned_model_id: str | Path,
    eval_data_path: str | Path,
    orig_model_id: str | Path | None = None,
    teacher_cache_path: str | Path | None = None,
    output_json_path: str | Path | None = None,
    top_k: int = 64,
    batch_size: int = 8,
    device_str: str = "cuda",
    dtype_str: str = "bfloat16",
    masked_only: bool = False,
) -> dict[str, Any]:
    """Compute per-category and per-language PPL & Top-K+Tail KL(orig || pruned) via streaming."""
    dataset = CalibrationDataset(eval_data_path)
    device = resolve_device(device_str)
    dtype = resolve_dtype(dtype_str)

    resolved_cache: Path | None = None
    if teacher_cache_path is not None and Path(teacher_cache_path).exists():
        resolved_cache = Path(teacher_cache_path)
    elif orig_model_id is not None:
        resolved_cache = (
            Path(teacher_cache_path)
            if teacher_cache_path is not None
            else Path(output_json_path).with_suffix(".teacher_cache.npz")
            if output_json_path is not None
            else Path(eval_data_path).with_suffix(".teacher_cache.npz")
        )
        build_teacher_cache(
            orig_model_id=orig_model_id,
            eval_data_path=eval_data_path,
            cache_path=resolved_cache,
            top_k=top_k,
            batch_size=batch_size,
            device_str=device_str,
            dtype_str=dtype_str,
        )

    teacher_nll: np.ndarray | None = None
    teacher_ids: np.ndarray | None = None
    teacher_lps: np.ndarray | None = None
    if resolved_cache is not None:
        with np.load(resolved_cache) as data:
            teacher_nll = data["nll"].astype(np.float32)
            teacher_ids = data["topk_ids"].astype(np.int64)
            teacher_lps = data["topk_logprobs"].astype(np.float32)

    has_teacher = teacher_nll is not None and teacher_ids is not None and teacher_lps is not None
    target_offsets, categories, languages, _ = _build_token_meta(dataset)

    store, model_dir = _stream_final_hidden(pruned_model_id, dataset, batch_size, device, dtype)
    adapter = create_adapter(model_dir)

    def _new_bucket() -> dict[str, float]:
        return {"tokens": 0.0, "nll": 0.0, "teacher_nll": 0.0, "kl": 0.0, "top1_match": 0.0}

    overall = {"overall": _new_bucket()}
    by_category: dict[str, dict[str, float]] = defaultdict(_new_bucket)
    by_language: dict[str, dict[str, float]] = defaultdict(_new_bucket)

    eps = 1e-12
    try:
        with SafetensorsReader(model_dir) as reader:
            norm, lm_head = adapter.load_final_norm_and_lm_head(reader, device=device, dtype=dtype)
            for batch in dataset.iter_batches(batch_size=batch_size):
                h = store.read_batch(batch, device=device)
                logits = lm_head(norm(h))

                for row_i, s_idx in enumerate(batch.sample_indices):
                    seq_len = batch.seq_lengths[row_i]
                    if seq_len < 2:
                        continue
                    t_start = int(target_offsets[s_idx])
                    t_end = int(target_offsets[s_idx + 1])

                    seq_logits = logits[row_i, : seq_len - 1].float()
                    log_q = F.log_softmax(seq_logits, dim=-1)
                    targets = batch.input_ids[row_i, 1:seq_len].to(device=device)
                    nll = -log_q.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

                    if masked_only:
                        sel = batch.assistant_mask[row_i, 1:seq_len].to(device=device)
                    else:
                        sel = torch.ones((seq_len - 1,), dtype=torch.bool, device=device)
                    count = int(sel.sum().item())
                    if count == 0:
                        continue

                    nll_sum = float(nll[sel].sum().item())
                    t_nll_sum = 0.0
                    kl_sum = 0.0
                    top1_sum = 0.0

                    if has_teacher:
                        assert teacher_nll is not None and teacher_ids is not None and teacher_lps is not None
                        sel_np = sel.cpu().numpy()
                        t_nll_seg = teacher_nll[t_start:t_end][sel_np]
                        t_nll_sum = float(t_nll_seg.sum())

                        tk_ids = torch.from_numpy(teacher_ids[t_start:t_end]).to(device=device)[sel]
                        tk_log_p = torch.from_numpy(teacher_lps[t_start:t_end]).to(device=device)[sel]
                        tk_p = torch.exp(tk_log_p)
                        tk_log_q = log_q[sel].gather(-1, tk_ids)
                        tk_q = torch.exp(tk_log_q)

                        # Truncated Top-K + residual tail KL divergence
                        kl_topk = (tk_p * (tk_log_p - tk_log_q)).sum(dim=-1)
                        p_tail = torch.clamp(1.0 - tk_p.sum(dim=-1), min=0.0)
                        q_tail = torch.clamp(1.0 - tk_q.sum(dim=-1), min=eps)
                        kl_tail = torch.where(
                            p_tail > eps,
                            p_tail * (torch.log(torch.clamp(p_tail, min=eps)) - torch.log(q_tail)),
                            torch.zeros_like(p_tail),
                        )
                        kl_vec = torch.clamp(kl_topk + kl_tail, min=0.0)
                        kl_sum = float(kl_vec.sum().item())

                        pred_top1 = log_q[sel].argmax(dim=-1)
                        top1_sum = float((pred_top1 == tk_ids[:, 0]).sum().item())

                    cat = categories[s_idx]
                    lang = languages[s_idx]
                    for bucket in (overall["overall"], by_category[cat], by_language[lang]):
                        bucket["tokens"] += count
                        bucket["nll"] += nll_sum
                        bucket["teacher_nll"] += t_nll_sum
                        bucket["kl"] += kl_sum
                        bucket["top1_match"] += top1_sum
            del norm, lm_head
            _clear_cuda()
    finally:
        store.close()

    result: dict[str, Any] = {
        "mode": "ppl_kl",
        "pruned_model": str(pruned_model_id),
        "orig_model": str(orig_model_id) if orig_model_id else None,
        "teacher_cache": str(resolved_cache) if resolved_cache else None,
        "eval_data": str(eval_data_path),
        "masked_only": masked_only,
        "overall": _finalize_group_metrics(overall, has_teacher=has_teacher)["overall"],
        "by_category": _finalize_group_metrics(by_category, has_teacher=has_teacher),
        "by_language": _finalize_group_metrics(by_language, has_teacher=has_teacher),
    }

    if output_json_path is not None:
        out_p = Path(output_json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

    return result
