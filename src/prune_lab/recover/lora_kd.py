"""Stage 2: Attention + Remaining Experts LoRA Recovery Training (KL + CE) & Exact Merge.

Trains asymmetric-rank LoRA adapters on Attention (`q/k/v/o_proj`) and all remaining MoE experts
(`gate_up_proj`, `down_proj`) plus optional low-LR router calibration (`mlp.gate.weight`) against
an offline Top-K + Tail teacher logit cache + Cross-Entropy loss.

Supports both Warmup+Cosine (default) and WSD (Warmup-Stable-Decay, with pre-decay checkpoint).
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
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tqdm import tqdm

from prune_lab.config.recover_config import LoRAKDConfig
from prune_lab.data.dataset import CalibrationDataset
from prune_lab.engine.runner import resolve_device, resolve_dtype
from prune_lab.recover.lora_student import extract_lora_and_router_tensors, load_student_for_lora_kd
from prune_lab.recover.router_kd import _chunked_topk_kl_grad
from prune_lab.recover.teacher_cache import OfflineTeacherCache


def compute_lr_multiplier(
    step: int,
    total_steps: int,
    *,
    schedule: str,
    warmup_ratio: float,
    wsd_decay_ratio: float = 0.2,
) -> float:
    """Compute scalar LR multiplier in [0, 1] for `cosine` or `wsd` schedule."""
    if total_steps <= 1:
        return 1.0
    warmup_steps = int(total_steps * warmup_ratio)
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)

    if schedule == "cosine":
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    if schedule == "wsd":
        decay_steps = max(1, int(total_steps * wsd_decay_ratio)) if wsd_decay_ratio > 0 else 0
        stable_end = max(warmup_steps, total_steps - decay_steps)
        if step < stable_end or decay_steps == 0:
            return 1.0
        decay_prog = float(step - stable_end) / float(max(1, total_steps - stable_end))
        decay_prog = min(max(decay_prog, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * decay_prog))

    raise ValueError(f"Unsupported lr_schedule: {schedule}")


def _save_stage2_artifacts(
    out_dir: Path,
    cfg: LoRAKDConfig,
    lora_params: list[tuple[str, torch.nn.Parameter]],
    router_params: list[tuple[str, torch.nn.Parameter]],
    *,
    save_dtype: torch.dtype,
    num_experts: int,
    moe_intermediate_size: int,
    step: int,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    lora_sd, router_sd = extract_lora_and_router_tensors(lora_params, router_params, save_dtype=save_dtype)

    adapter_path = out_dir / "lora_adapter.safetensors"
    save_file(lora_sd, str(adapter_path), metadata={"format": "pt", "method": "stage2_lora_kd"})

    has_routers = bool(router_sd)
    if has_routers:
        save_file(router_sd, str(out_dir / "routers.safetensors"), metadata={"format": "pt", "method": "stage2_lora_kd"})

    adapter_cfg = {
        "method": "stage2_lora_kd",
        "attn_lora_r": cfg.attn_lora_r,
        "attn_lora_alpha": cfg.attn_lora_alpha,
        "expert_lora_r": cfg.expert_lora_r,
        "expert_lora_alpha": cfg.expert_lora_alpha,
        "num_experts": num_experts,
        "moe_intermediate_size": moe_intermediate_size,
        "has_routers": has_routers,
        "step": step,
        "lr_schedule": cfg.lr_schedule,
    }
    with open(out_dir / "lora_adapter_config.json", "w", encoding="utf-8") as f:
        json.dump(adapter_cfg, f, indent=2, ensure_ascii=False)

    return out_dir


def run_lora_kd(cfg: LoRAKDConfig) -> dict[str, Any]:
    """Run Stage 2 Attention + Remaining Experts LoRA KD+CE training."""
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
            f"LoRAKDConfig.temperature ({cfg.temperature}) must match teacher cache temperature "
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

    model, lora_params, router_params = load_student_for_lora_kd(
        cfg.student_model_dir,
        student_mode=cfg.student_mode,
        plan_path=cfg.plan_path,
        init_routers_path=cfg.init_routers_path,
        attn_lora_r=cfg.attn_lora_r,
        attn_lora_alpha=cfg.attn_lora_alpha,
        expert_lora_r=cfg.expert_lora_r,
        expert_lora_alpha=cfg.expert_lora_alpha,
        lora_dropout=cfg.lora_dropout,
        train_router=cfg.train_router,
        device=device,
        compute_dtype=compute_dtype,
        gradient_checkpointing=cfg.gradient_checkpointing,
    )

    num_experts = int(model.config.num_experts)
    moe_inter = int(model.config.moe_intermediate_size)
    total_lora_params = sum(p.numel() for _, p in lora_params)
    total_router_params = sum(p.numel() for _, p in router_params)

    param_groups: list[dict[str, Any]] = []
    if lora_params:
        param_groups.append(
            {
                "name": "lora",
                "params": [p for _, p in lora_params],
                "lr": cfg.lr_lora,
                "base_lr": cfg.lr_lora,
                "weight_decay": cfg.weight_decay,
            }
        )
    if router_params:
        param_groups.append(
            {
                "name": "router",
                "params": [p for _, p in router_params],
                "lr": cfg.lr_router,
                "base_lr": cfg.lr_router,
                "weight_decay": 0.0,
            }
        )

    all_trainable = [p for _, p in lora_params] + [p for _, p in router_params]
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))

    steps_per_epoch = max(1, math.ceil(num_samples / (cfg.batch_size * cfg.grad_accum_steps)))
    total_opt_steps = steps_per_epoch * cfg.epochs
    decay_steps = max(1, int(total_opt_steps * cfg.wsd_decay_ratio)) if cfg.wsd_decay_ratio > 0 else 0
    pre_decay_step = max(1, total_opt_steps - decay_steps) if cfg.lr_schedule == "wsd" else -1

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
            desc=f"Stage 2 LoRA KD epoch {epoch + 1}/{cfg.epochs}",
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
                hidden = out.last_hidden_state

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
                lr_mult = compute_lr_multiplier(
                    global_step,
                    total_opt_steps,
                    schedule=cfg.lr_schedule,
                    warmup_ratio=cfg.warmup_ratio,
                    wsd_decay_ratio=cfg.wsd_decay_ratio,
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = pg["base_lr"] * lr_mult
                grad_norm = float(torch.nn.utils.clip_grad_norm_(all_trainable, cfg.max_grad_norm).item())
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                mean_kl = accum_kl / max(accum_tokens, 1)
                mean_ce = accum_ce / max(accum_tokens, 1)
                total_obj = (1.0 - cfg.ce_alpha) * mean_kl + cfg.ce_alpha * mean_ce
                lr_lora_now = cfg.lr_lora * lr_mult

                if global_step == 1 or global_step % cfg.log_every == 0 or global_step == total_opt_steps:
                    rec = {
                        "step": global_step,
                        "epoch": epoch + 1,
                        "lr_lora": lr_lora_now,
                        "loss": round(total_obj, 6),
                        "kl": round(mean_kl, 6),
                        "ce": round(mean_ce, 6),
                        "grad_norm": round(grad_norm, 6),
                        "tokens": accum_tokens,
                    }
                    history.append(rec)
                    pbar.set_postfix(loss=f"{total_obj:.4f}", kl=f"{mean_kl:.4f}", ce=f"{mean_ce:.4f}")
                    vram_str = (
                        f" vram={torch.cuda.max_memory_allocated() / (1024**3):.2f}GiB"
                        if device.type == "cuda"
                        else ""
                    )
                    tqdm.write(
                        f"[step {global_step}/{total_opt_steps}] loss={total_obj:.4f} kl={mean_kl:.4f} "
                        f"ce={mean_ce:.4f} gnorm={grad_norm:.3f} lr={lr_lora_now:.2e} tok={accum_tokens}{vram_str}"
                    )

                if cfg.save_pre_decay_checkpoint and global_step == pre_decay_step:
                    _save_stage2_artifacts(
                        out_dir / "pre_decay",
                        cfg,
                        lora_params,
                        router_params,
                        save_dtype=compute_dtype,
                        num_experts=num_experts,
                        moe_intermediate_size=moe_inter,
                        step=global_step,
                    )
                    tqdm.write(f"[checkpoint] Saved WSD pre-decay adapter at step {global_step} -> {out_dir / 'pre_decay'}")

                if cfg.save_every_steps > 0 and global_step % cfg.save_every_steps == 0 and global_step < total_opt_steps:
                    ckpt_dir = out_dir / f"step_{global_step:05d}"
                    _save_stage2_artifacts(
                        ckpt_dir,
                        cfg,
                        lora_params,
                        router_params,
                        save_dtype=compute_dtype,
                        num_experts=num_experts,
                        moe_intermediate_size=moe_inter,
                        step=global_step,
                    )

                accum_kl = 0.0
                accum_ce = 0.0
                accum_tokens = 0
                micro_in_step = 0

    _save_stage2_artifacts(
        out_dir,
        cfg,
        lora_params,
        router_params,
        save_dtype=compute_dtype,
        num_experts=num_experts,
        moe_intermediate_size=moe_inter,
        step=global_step,
    )

    summary = {
        "method": "stage2_lora_kd",
        "student_model_dir": str(cfg.student_model_dir),
        "student_mode": cfg.student_mode,
        "plan_path": cfg.plan_path,
        "init_routers_path": cfg.init_routers_path,
        "teacher_cache_dir": str(cfg.teacher_cache_dir),
        "data_path": str(cfg.data_path),
        "num_samples": num_samples,
        "epochs": cfg.epochs,
        "global_steps": global_step,
        "lr_schedule": cfg.lr_schedule,
        "attn_lora_r": cfg.attn_lora_r,
        "expert_lora_r": cfg.expert_lora_r,
        "trainable_lora_params": total_lora_params,
        "trainable_router_params": total_router_params,
        "trainable_total_params": total_lora_params + total_router_params,
        "initial_loss": history[0]["loss"] if history else None,
        "final_loss": history[-1]["loss"] if history else None,
        "initial_kl": history[0]["kl"] if history else None,
        "final_kl": history[-1]["kl"] if history else None,
        "initial_ce": history[0]["ce"] if history else None,
        "final_ce": history[-1]["ce"] if history else None,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "adapter_path": str(out_dir / "lora_adapter.safetensors"),
        "routers_path": str(out_dir / "routers.safetensors") if router_params else None,
        "history": history,
    }
    with open(out_dir / "lora_kd_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


def merge_lora_to_checkpoint(
    *,
    src_model_dir: str | Path,
    adapter_dir: str | Path,
    dst_model_dir: str | Path,
) -> Path:
    """Merge Stage 2 `lora_adapter.safetensors` (+ optional `routers.safetensors`) into a BF16 HF checkpoint.

    Computes exact FP32 deltas `W_merged = W_base + (B @ A) * (alpha / r)` and casts back to original dtype.
    Supports both per-expert safetensors (`mlp.experts.{e}.{gate,up,down}_proj.weight`) and fused 3D keys.
    """
    src = Path(src_model_dir)
    adp = Path(adapter_dir)
    dst = Path(dst_model_dir)
    dst.mkdir(parents=True, exist_ok=True)

    cfg_path = src / "config.json"
    if cfg_path.exists():
        with open(cfg_path, encoding="utf-8") as f:
            src_cfg = json.load(f)
        if src_cfg.get("quantization_config"):
            raise ValueError(
                f"Cannot merge LoRA directly into quantized checkpoint {src}. "
                "Merge into the BF16 pruned checkpoint first, then re-quantize to FP8."
            )

    with open(adp / "lora_adapter_config.json", encoding="utf-8") as f:
        adp_cfg = json.load(f)

    attn_r = int(adp_cfg["attn_lora_r"])
    attn_scale = float(adp_cfg["attn_lora_alpha"]) / float(attn_r) if attn_r > 0 else 0.0
    exp_r = int(adp_cfg["expert_lora_r"])
    exp_scale = float(adp_cfg["expert_lora_alpha"]) / float(exp_r) if exp_r > 0 else 0.0
    moe_inter = int(adp_cfg["moe_intermediate_size"])

    lora_sd = load_file(str(adp / "lora_adapter.safetensors"), device="cpu")
    routers_file = adp / "routers.safetensors"
    routers_sd = load_file(str(routers_file), device="cpu") if routers_file.exists() else {}

    def _merge_tensor(key: str, tensor: torch.Tensor) -> torch.Tensor:
        if key in routers_sd:
            new_t = routers_sd[key].to(dtype=tensor.dtype).contiguous()
            if new_t.shape != tensor.shape:
                raise ValueError(f"Router shape mismatch for {key}: {tuple(tensor.shape)} vs {tuple(new_t.shape)}")
            return new_t

        # 1. Attention linear projections: `model.layers.{l}.self_attn.{q,k,v,o}_proj.weight`
        if ".self_attn." in key and key.endswith(".weight") and attn_r > 0:
            prefix = key[: -len(".weight")]
            a_key = f"{prefix}.lora_A"
            b_key = f"{prefix}.lora_B"
            if a_key in lora_sd and b_key in lora_sd:
                delta = (lora_sd[b_key].float() @ lora_sd[a_key].float()) * attn_scale
                return (tensor.float() + delta).to(dtype=tensor.dtype).contiguous()

        # 2. Per-expert HF safetensors keys: `model.layers.{l}.mlp.experts.{e}.{gate,up,down}_proj.weight`
        if ".mlp.experts." in key and key.endswith(".weight") and exp_r > 0:
            parts = key.split(".")
            # e.g. ['model', 'layers', '0', 'mlp', 'experts', '12', 'gate_proj', 'weight']
            if len(parts) == 8 and parts[3] == "mlp" and parts[4] == "experts":
                l_prefix = ".".join(parts[:5])  # model.layers.{l}.mlp.experts
                e_idx = int(parts[5])
                proj = parts[6]
                if proj == "gate_proj":
                    a_k = f"{l_prefix}.gate_up_lora_A"
                    b_k = f"{l_prefix}.gate_up_lora_B"
                    if a_k in lora_sd and b_k in lora_sd:
                        b_gate = lora_sd[b_k][e_idx, :moe_inter].float()
                        a_mat = lora_sd[a_k][e_idx].float()
                        delta = (b_gate @ a_mat) * exp_scale
                        return (tensor.float() + delta).to(dtype=tensor.dtype).contiguous()
                elif proj == "up_proj":
                    a_k = f"{l_prefix}.gate_up_lora_A"
                    b_k = f"{l_prefix}.gate_up_lora_B"
                    if a_k in lora_sd and b_k in lora_sd:
                        b_up = lora_sd[b_k][e_idx, moe_inter:].float()
                        a_mat = lora_sd[a_k][e_idx].float()
                        delta = (b_up @ a_mat) * exp_scale
                        return (tensor.float() + delta).to(dtype=tensor.dtype).contiguous()
                elif proj == "down_proj":
                    a_k = f"{l_prefix}.down_lora_A"
                    b_k = f"{l_prefix}.down_lora_B"
                    if a_k in lora_sd and b_k in lora_sd:
                        b_dn = lora_sd[b_k][e_idx].float()
                        a_dn = lora_sd[a_k][e_idx].float()
                        delta = (b_dn @ a_dn) * exp_scale
                        return (tensor.float() + delta).to(dtype=tensor.dtype).contiguous()

        # 3. Fused 3D expert keys: `model.layers.{l}.mlp.experts.{gate_up_proj,down_proj}`
        if ".mlp.experts." in key and exp_r > 0:
            if key.endswith(".gate_up_proj"):
                l_prefix = key[: -len(".gate_up_proj")]
                a_k, b_k = f"{l_prefix}.gate_up_lora_A", f"{l_prefix}.gate_up_lora_B"
                if a_k in lora_sd and b_k in lora_sd:
                    delta = torch.bmm(lora_sd[b_k].float(), lora_sd[a_k].float()) * exp_scale
                    return (tensor.float() + delta).to(dtype=tensor.dtype).contiguous()
            elif key.endswith(".down_proj"):
                l_prefix = key[: -len(".down_proj")]
                a_k, b_k = f"{l_prefix}.down_lora_A", f"{l_prefix}.down_lora_B"
                if a_k in lora_sd and b_k in lora_sd:
                    delta = torch.bmm(lora_sd[b_k].float(), lora_sd[a_k].float()) * exp_scale
                    return (tensor.float() + delta).to(dtype=tensor.dtype).contiguous()

        return tensor

    # Copy all non-safetensors metadata files
    for p in src.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors"):
            shutil.copy2(p, dst / p.name)

    index_path = src / "model.safetensors.index.json"
    if index_path.exists():
        with open(index_path, encoding="utf-8") as f:
            weight_map: dict[str, str] = json.load(f)["weight_map"]
        all_shards = sorted(set(weight_map.values()))
        for shard_name in tqdm(all_shards, desc="Merging LoRA into shards", unit="shard"):
            src_shard = src / shard_name
            tensors: dict[str, torch.Tensor] = {}
            with safe_open(src_shard, framework="pt", device="cpu") as f:
                for k in f.keys():  # noqa: SIM118
                    tensors[k] = _merge_tensor(k, f.get_tensor(k))
            save_file(tensors, str(dst / shard_name), metadata={"format": "pt"})
    else:
        src_file = src / "model.safetensors"
        tensors = {}
        with safe_open(src_file, framework="pt", device="cpu") as f:
            for k in f.keys():  # noqa: SIM118
                tensors[k] = _merge_tensor(k, f.get_tensor(k))
        save_file(tensors, str(dst / "model.safetensors"), metadata={"format": "pt"})

    return dst
