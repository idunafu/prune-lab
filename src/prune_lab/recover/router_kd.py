"""Stage 1: Router Knowledge Distillation (arXiv:2603.02217v1).

Optimizes ONLY the MoE router matrices (`model.layers.*.mlp.gate.weight`) to minimize
Top-K + Tail Forward KL divergence against an offline teacher logit cache, keeping all
experts and backbone parameters strictly frozen.
"""

from __future__ import annotations

import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tqdm import tqdm

from prune_lab.config.recover_config import RouterKDConfig
from prune_lab.data.dataset import CalibrationDataset
from prune_lab.engine.runner import resolve_device, resolve_dtype
from prune_lab.recover.fp8_student import load_student_for_router_kd
from prune_lab.recover.teacher_cache import OfflineTeacherCache


def _chunked_topk_kl_grad(
    hidden_states: torch.Tensor,
    lm_head: torch.nn.Module,
    *,
    target_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    teacher_topk_logprobs: torch.Tensor,
    teacher_tail_prob: torch.Tensor,
    temperature: float,
    ce_alpha: float,
    chunk_tokens: int,
) -> tuple[torch.Tensor | None, float, float, int]:
    """Compute exact d(loss)/d(hidden_states) chunk-by-chunk so only ONE `(C, V)` logit block
    ever resides in VRAM at a time (critical for 196k vocab on 32 GB GPUs).

    Assumes `lm_head` is frozen (Stage 1 Router KD). Inputs are flattened valid positions `(N, ...)`.
    Returns `(grad_hidden_states_or_None, kl_mean_float, ce_mean_float, num_active_tokens)`.
    """
    active_idx = torch.nonzero(loss_mask, as_tuple=False).squeeze(-1)
    n_active = int(active_idx.numel())
    if n_active == 0:
        return None, 0.0, 0.0, 0

    h_act = hidden_states[active_idx]  # (N_act, H)
    t_ids = teacher_topk_ids[active_idx].long()  # (N_act, K)
    t_lps = teacher_topk_logprobs[active_idx].float()  # (N_act, K)
    t_tail = teacher_tail_prob[active_idx].float()  # (N_act,)
    y_act = target_ids[active_idx].long()  # (N_act,)

    eps = 1e-7
    kl_sum_val = 0.0
    ce_sum_val = 0.0
    grad_h_act = torch.empty_like(h_act)
    lm_weight = lm_head.weight
    lm_bias = getattr(lm_head, "bias", None)

    for start in range(0, n_active, chunk_tokens):
        end = min(start + chunk_tokens, n_active)
        with torch.enable_grad():
            hc = h_act[start:end].detach().requires_grad_(True)
            logits = F.linear(hc.to(dtype=lm_weight.dtype), lm_weight, lm_bias).float()  # (C, V)

            if temperature != 1.0:
                log_q = F.log_softmax(logits / temperature, dim=-1)
            else:
                log_q = F.log_softmax(logits, dim=-1)

            tk_ids_c = t_ids[start:end]
            tk_lp_c = t_lps[start:end]
            tk_p_c = torch.exp(tk_lp_c)
            tk_lq_c = log_q.gather(-1, tk_ids_c)
            tk_q_c = torch.exp(tk_lq_c)

            kl_topk = (tk_p_c * (tk_lp_c - tk_lq_c)).sum(dim=-1)
            p_tail = torch.clamp(t_tail[start:end], min=0.0, max=1.0)
            q_tail = torch.clamp(1.0 - tk_q_c.sum(dim=-1), min=eps)
            kl_tail = torch.where(
                p_tail > eps,
                p_tail * (torch.log(torch.clamp(p_tail, min=eps)) - torch.log(q_tail)),
                torch.zeros_like(p_tail),
            )
            kl_vec = torch.clamp(kl_topk + kl_tail, min=0.0) * (temperature * temperature)
            kl_chunk_sum = kl_vec.sum()

            if ce_alpha > 0.0:
                log_q_t1 = F.log_softmax(logits, dim=-1) if temperature != 1.0 else log_q
                ce_vec = -log_q_t1.gather(-1, y_act[start:end].unsqueeze(-1)).squeeze(-1)
                ce_chunk_sum = ce_vec.sum()
                chunk_loss = ((1.0 - ce_alpha) * kl_chunk_sum + ce_alpha * ce_chunk_sum) / float(n_active)
                ce_sum_val += float(ce_chunk_sum.detach().item())
            else:
                chunk_loss = kl_chunk_sum / float(n_active)

            (grad_hc,) = torch.autograd.grad(chunk_loss, hc)
            grad_h_act[start:end] = grad_hc.to(dtype=h_act.dtype)
            kl_sum_val += float(kl_chunk_sum.detach().item())
            del logits, log_q, chunk_loss, grad_hc

    if n_active == hidden_states.shape[0]:
        grad_h = grad_h_act
    else:
        grad_h = torch.zeros_like(hidden_states)
        grad_h[active_idx] = grad_h_act

    return grad_h, kl_sum_val / n_active, ce_sum_val / n_active, n_active


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int) -> float:
    if total_steps <= 1:
        return base_lr
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def run_router_kd(cfg: RouterKDConfig) -> dict[str, Any]:
    """Run Stage 1 Router Knowledge Distillation and export calibrated `routers.safetensors`."""
    t0 = time.perf_counter()
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = resolve_device(cfg.device)
    compute_dtype = resolve_dtype(cfg.dtype)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = CalibrationDataset(cfg.data_path)
    teacher_cache = OfflineTeacherCache(cfg.teacher_cache_dir)

    if len(dataset) != teacher_cache.num_samples:
        raise ValueError(
            f"Dataset sample count ({len(dataset)}) != teacher cache sample count ({teacher_cache.num_samples})"
        )
    if abs(cfg.temperature - teacher_cache.temperature) > 1e-5:
        raise ValueError(
            f"RouterKDConfig.temperature ({cfg.temperature}) must match teacher cache temperature "
            f"({teacher_cache.temperature})"
        )

    eff_max_len = cfg.max_seq_len
    if teacher_cache.max_seq_len is not None:
        eff_max_len = (
            min(eff_max_len, teacher_cache.max_seq_len) if eff_max_len is not None else teacher_cache.max_seq_len
        )

    num_samples = len(dataset)
    if cfg.max_samples is not None:
        num_samples = min(num_samples, cfg.max_samples)

    model, router_params = load_student_for_router_kd(
        cfg.student_model_dir,
        student_mode=cfg.student_mode,
        device=device,
        compute_dtype=compute_dtype,
        gradient_checkpointing=cfg.gradient_checkpointing,
    )

    # Sanity assertion: ONLY `*.mlp.gate.weight` parameters are trainable
    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable_names and all(n.endswith(".mlp.gate.weight") for n in trainable_names), (
        f"Unexpected trainable parameters: {trainable_names[:5]}"
    )
    total_trainable_params = sum(p.numel() for _, p in router_params)

    # Snapshot initial router weights to measure L2 drift at the end
    init_router_norms = {n: p.detach().float().clone() for n, p in router_params}

    optimizer = torch.optim.AdamW(
        [p for _, p in router_params],
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    steps_per_epoch = max(1, math.ceil(num_samples / (cfg.batch_size * cfg.grad_accum_steps)))
    total_opt_steps = steps_per_epoch * cfg.epochs
    warmup_steps = int(total_opt_steps * cfg.warmup_ratio)

    base_model = model.model
    lm_head = model.lm_head
    use_autocast = device.type == "cuda"

    history: list[dict[str, Any]] = []
    global_step = 0
    optimizer.zero_grad(set_to_none=True)

    accum_kl = 0.0
    accum_ce = 0.0
    accum_tokens = 0
    micro_in_step = 0

    for epoch in range(cfg.epochs):
        indices = list(range(num_samples))
        rng = random.Random(cfg.seed + epoch)
        rng.shuffle(indices)

        # Mega-batch length grouping when batch_size > 1 to minimize padding waste
        if cfg.batch_size > 1:
            sample_lens = [
                min(len(dataset.input_ids[i]), eff_max_len) if eff_max_len is not None else len(dataset.input_ids[i])
                for i in range(num_samples)
            ]
            mega_size = cfg.batch_size * 16
            batches: list[list[int]] = []
            for ms in range(0, num_samples, mega_size):
                chunk = indices[ms : ms + mega_size]
                chunk.sort(key=lambda idx: sample_lens[idx], reverse=True)
                for b_start in range(0, len(chunk), cfg.batch_size):
                    batches.append(chunk[b_start : b_start + cfg.batch_size])
            rng.shuffle(batches)
        else:
            batches = [indices[i : i + cfg.batch_size] for i in range(0, num_samples, cfg.batch_size)]

        pbar = tqdm(
            enumerate(batches),
            total=len(batches),
            desc=f"Router KD epoch {epoch + 1}/{cfg.epochs}",
            unit="mb",
        )
        for mb_idx, batch_ids in pbar:
            seqs = []
            masks = []
            tk_ids_list = []
            tk_lps_list = []
            tail_list = []
            lengths = []

            for s_idx in batch_ids:
                ids_list = dataset.input_ids[s_idx]
                am_list = dataset.assistant_mask[s_idx]
                if eff_max_len is not None:
                    ids_list = ids_list[:eff_max_len]
                    am_list = am_list[:eff_max_len]
                if len(ids_list) < 2:
                    continue
                t_ids, t_lps, t_tail = teacher_cache.get_sample(s_idx)
                t_len = min(len(ids_list) - 1, t_ids.shape[0])
                if t_len < 1:
                    continue
                seqs.append(np.asarray(ids_list[: t_len + 1], dtype=np.int64))
                masks.append(np.asarray(am_list[: t_len + 1], dtype=np.bool_))
                tk_ids_list.append(t_ids[:t_len])
                tk_lps_list.append(t_lps[:t_len])
                tail_list.append(t_tail[:t_len])
                lengths.append(t_len + 1)

            if not seqs:
                continue

            max_l = max(lengths)
            bsz = len(seqs)
            input_ids = torch.zeros((bsz, max_l), dtype=torch.long, device=device)
            attn_mask = torch.zeros((bsz, max_l), dtype=torch.long, device=device)
            for r, arr in enumerate(seqs):
                ln = len(arr)
                input_ids[r, :ln] = torch.from_numpy(arr.astype(np.int64))
                attn_mask[r, :ln] = 1

            with torch.amp.autocast(device_type=device.type, dtype=compute_dtype, enabled=use_autocast):
                out = base_model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                hidden = out.last_hidden_state  # (B, S, H), post-norm

                # Flatten valid shift positions across batch
                flat_h = []
                flat_y = []
                flat_m = []
                for r, ln in enumerate(lengths):
                    flat_h.append(hidden[r, : ln - 1])
                    flat_y.append(input_ids[r, 1:ln])
                    if cfg.loss_mask == "assistant_only":
                        flat_m.append(torch.from_numpy(masks[r][1:ln].astype(np.bool_)).to(device=device))
                    else:
                        flat_m.append(torch.ones((ln - 1,), dtype=torch.bool, device=device))

                h_cat = torch.cat(flat_h, dim=0)
                y_cat = torch.cat(flat_y, dim=0)
                m_cat = torch.cat(flat_m, dim=0)
                t_ids_cat = torch.from_numpy(np.concatenate(tk_ids_list, axis=0)).to(device=device)
                t_lps_cat = torch.from_numpy(np.concatenate(tk_lps_list, axis=0)).to(device=device)
                t_tail_cat = torch.from_numpy(np.concatenate(tail_list, axis=0)).to(device=device)

                grad_h, kl_val, ce_val, n_tok = _chunked_topk_kl_grad(
                    h_cat,
                    lm_head,
                    target_ids=y_cat,
                    loss_mask=m_cat,
                    teacher_topk_ids=t_ids_cat,
                    teacher_topk_logprobs=t_lps_cat,
                    teacher_tail_prob=t_tail_cat,
                    temperature=cfg.temperature,
                    ce_alpha=cfg.ce_alpha,
                    chunk_tokens=cfg.lm_head_chunk_tokens,
                )

            if n_tok > 0 and grad_h is not None:
                h_cat.backward(grad_h / float(cfg.grad_accum_steps))
                accum_kl += kl_val * n_tok
                accum_ce += ce_val * n_tok
                accum_tokens += n_tok
                micro_in_step += 1

            is_last_mb = (mb_idx + 1) >= len(batches)
            if micro_in_step >= cfg.grad_accum_steps or (is_last_mb and micro_in_step > 0):
                lr_now = _cosine_lr(global_step, total_opt_steps, cfg.learning_rate, warmup_steps)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_([p for _, p in router_params], cfg.max_grad_norm).item()
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                mean_kl = accum_kl / max(accum_tokens, 1)
                mean_ce = accum_ce / max(accum_tokens, 1)
                if global_step == 1 or global_step % cfg.log_every == 0 or global_step == total_opt_steps:
                    rec = {
                        "step": global_step,
                        "epoch": epoch + 1,
                        "lr": lr_now,
                        "kl": round(mean_kl, 6),
                        "ce": round(mean_ce, 6),
                        "grad_norm": round(grad_norm, 6),
                        "tokens": accum_tokens,
                    }
                    history.append(rec)
                    pbar.set_postfix(kl=f"{mean_kl:.4f}", gnorm=f"{grad_norm:.3f}", lr=f"{lr_now:.2e}")
                    vram_str = (
                        f" vram={torch.cuda.max_memory_allocated() / (1024**3):.2f}GiB"
                        if device.type == "cuda"
                        else ""
                    )
                    tqdm.write(
                        f"[step {global_step}/{total_opt_steps}] kl={mean_kl:.4f} "
                        f"gnorm={grad_norm:.3f} lr={lr_now:.2e} tok={accum_tokens}{vram_str}"
                    )

                accum_kl = 0.0
                accum_ce = 0.0
                accum_tokens = 0
                micro_in_step = 0

    # Compute router drift statistics & save calibrated routers (BF16)
    router_tensors: dict[str, torch.Tensor] = {}
    rel_drifts: list[float] = []
    for name, param in router_params:
        w_new = param.detach().float()
        w_old = init_router_norms[name]
        denom = float(w_old.norm().item())
        drift = float((w_new - w_old).norm().item()) / max(denom, 1e-12)
        rel_drifts.append(drift)
        router_tensors[name] = w_new.to(dtype=compute_dtype).cpu().contiguous()

    routers_path = out_dir / "routers.safetensors"
    save_file(router_tensors, str(routers_path), metadata={"format": "pt", "method": "router_kd"})

    summary = {
        "method": "router_kd",
        "student_model_dir": str(cfg.student_model_dir),
        "student_mode": cfg.student_mode,
        "teacher_cache_dir": str(cfg.teacher_cache_dir),
        "data_path": str(cfg.data_path),
        "num_samples": num_samples,
        "epochs": cfg.epochs,
        "global_steps": global_step,
        "trainable_router_tensors": len(router_params),
        "trainable_params": total_trainable_params,
        "mean_router_rel_drift": round(float(np.mean(rel_drifts)), 6) if rel_drifts else 0.0,
        "max_router_rel_drift": round(float(np.max(rel_drifts)), 6) if rel_drifts else 0.0,
        "initial_kl": history[0]["kl"] if history else None,
        "final_kl": history[-1]["kl"] if history else None,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "routers_path": str(routers_path),
        "history": history,
    }
    with open(out_dir / "router_kd_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


def apply_routers_to_checkpoint(
    *,
    src_model_dir: str | Path,
    routers_path: str | Path,
    dst_model_dir: str | Path,
    hardlink_unchanged_shards: bool = True,
) -> Path:
    """Create a new HF checkpoint directory with ONLY `mlp.gate.weight` tensors replaced.

    Works identically on both BF16 and Block-wise FP8 checkpoints (since routers stay BF16).
    Unchanged safetensors shards are hardlinked (zero extra disk space) when possible.
    """
    src = Path(src_model_dir)
    dst = Path(dst_model_dir)
    dst.mkdir(parents=True, exist_ok=True)

    routers = load_file(str(routers_path), device="cpu")
    if not routers:
        raise ValueError(f"No router tensors found in {routers_path}")

    index_path = src / "model.safetensors.index.json"
    if index_path.exists():
        with open(index_path, encoding="utf-8") as f:
            index_data = json.load(f)
        weight_map: dict[str, str] = index_data["weight_map"]
        # Copy metadata files
        for p in src.iterdir():
            if p.is_file() and not p.name.endswith(".safetensors"):
                shutil.copy2(p, dst / p.name)

        shards_to_rewrite: dict[str, list[str]] = {}
        for r_key in routers:
            if r_key not in weight_map:
                raise KeyError(f"Router key {r_key!r} not found in {index_path}")
            shards_to_rewrite.setdefault(weight_map[r_key], []).append(r_key)

        all_shards = sorted(set(weight_map.values()))
        for shard_name in all_shards:
            src_shard = src / shard_name
            dst_shard = dst / shard_name
            if shard_name not in shards_to_rewrite:
                if dst_shard.exists():
                    dst_shard.unlink()
                if hardlink_unchanged_shards:
                    try:
                        dst_shard.hardlink_to(src_shard)
                        continue
                    except OSError:
                        pass
                shutil.copy2(src_shard, dst_shard)
            else:
                tensors: dict[str, torch.Tensor] = {}
                with safe_open(src_shard, framework="pt", device="cpu") as f:
                    for k in f.keys():  # noqa: SIM118
                        t = f.get_tensor(k)
                        if k in routers:
                            new_t = routers[k].to(dtype=t.dtype).contiguous()
                            if new_t.shape != t.shape:
                                raise ValueError(
                                    f"Shape mismatch for {k}: checkpoint {tuple(t.shape)} vs router {tuple(new_t.shape)}"
                                )
                            tensors[k] = new_t
                        else:
                            tensors[k] = t
                save_file(tensors, str(dst_shard), metadata={"format": "pt"})
    else:
        # Single-file model.safetensors checkpoint
        for p in src.iterdir():
            if p.is_file() and not p.name.endswith(".safetensors"):
                shutil.copy2(p, dst / p.name)
        src_file = src / "model.safetensors"
        tensors = {}
        with safe_open(src_file, framework="pt", device="cpu") as f:
            for k in f.keys():  # noqa: SIM118
                t = f.get_tensor(k)
                if k in routers:
                    new_t = routers[k].to(dtype=t.dtype).contiguous()
                    if new_t.shape != t.shape:
                        raise ValueError(
                            f"Shape mismatch for {k}: checkpoint {tuple(t.shape)} vs router {tuple(new_t.shape)}"
                        )
                    tensors[k] = new_t
                else:
                    tensors[k] = t
        save_file(tensors, str(dst / "model.safetensors"), metadata={"format": "pt"})

    return dst
