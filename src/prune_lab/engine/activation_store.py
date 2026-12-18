"""Flat zero-padding ActivationStore with RAM and ping-pong NVMe memmap backends."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from prune_lab.data.dataset import CalibrationBatch


def _available_ram_bytes() -> int:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return kb * 1024
    except OSError:
        pass
    # Conservative fallback if /proc/meminfo is unavailable
    return 16 * 1024**3


def _numpy_storage_dtype(dtype: torch.dtype) -> np.dtype:
    if dtype == torch.bfloat16:
        # NumPy lacks native bfloat16; store raw 16-bit bit pattern as uint16
        return np.dtype(np.uint16)
    if dtype == torch.float16:
        return np.dtype(np.float16)
    if dtype == torch.float32:
        return np.dtype(np.float32)
    raise ValueError(f"Unsupported ActivationStore dtype: {dtype}")


def _tensor_to_numpy_raw(t: torch.Tensor) -> np.ndarray:
    t_cpu = t.detach().to(device="cpu").contiguous()
    if t_cpu.dtype == torch.bfloat16:
        return t_cpu.view(torch.uint16).numpy()
    return t_cpu.numpy()


def _numpy_raw_to_tensor(arr: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
    t = torch.from_numpy(np.array(arr, copy=True))
    if dtype == torch.bfloat16:
        return t.view(torch.bfloat16)
    return t.to(dtype=dtype)


class ActivationStore:
    """Stores flat (total_tokens, hidden_size) hidden states without padding waste.

    Supports:
    - RAM backend (in-place updates, fastest)
    - Memmap backend (single-slot or crash-safe ping-pong dual-slot for sequential --resume)
    """

    def __init__(
        self,
        total_tokens: int,
        hidden_size: int,
        sample_offsets: np.ndarray,
        dtype: torch.dtype,
        backend: Literal["auto", "ram", "memmap"] = "auto",
        memmap_dir: str | Path | None = None,
        ping_pong: bool = False,
        initial_active_slot: int = 0,
        load_existing: bool = False,
    ) -> None:
        self.total_tokens = int(total_tokens)
        self.hidden_size = int(hidden_size)
        self.sample_offsets = sample_offsets
        self.dtype = dtype
        self.ping_pong = ping_pong
        self.active_slot = int(initial_active_slot) % 2 if ping_pong else 0

        elem_bytes = torch.tensor([], dtype=dtype).element_size()
        estimated_bytes = self.total_tokens * self.hidden_size * elem_bytes

        if backend == "auto":
            if ping_pong:
                resolved = "memmap"
            else:
                avail = _available_ram_bytes()
                resolved = "ram" if estimated_bytes <= int(avail * 0.6) else "memmap"
        else:
            resolved = backend

        if ping_pong and resolved == "ram":
            # Ping-pong persistence is only meaningful on memmap; allow explicit ram if requested
            pass

        self.backend: Literal["ram", "memmap"] = resolved
        self._ram_buffers: list[torch.Tensor] = []
        self._mmap_buffers: list[np.memmap] = []
        self._mmap_paths: list[Path] = []

        num_slots = 2 if ping_pong else 1
        if self.backend == "ram":
            for _ in range(num_slots):
                self._ram_buffers.append(
                    torch.empty((self.total_tokens, self.hidden_size), dtype=dtype, device="cpu")
                )
        else:
            if memmap_dir is None:
                raise ValueError("memmap_dir must be provided when ActivationStore uses memmap backend")
            mdir = Path(memmap_dir)
            mdir.mkdir(parents=True, exist_ok=True)
            np_dtype = _numpy_storage_dtype(dtype)
            for slot in range(num_slots):
                p = mdir / f"hidden_slot_{slot}.mmap"
                mode = "r+" if (load_existing and p.exists()) else "w+"
                mm = np.memmap(
                    p,
                    dtype=np_dtype,
                    mode=mode,
                    shape=(self.total_tokens, self.hidden_size),
                )
                self._mmap_buffers.append(mm)
                self._mmap_paths.append(p)

    @property
    def read_slot(self) -> int:
        return self.active_slot

    @property
    def write_slot(self) -> int:
        return (1 - self.active_slot) if self.ping_pong else 0

    def read_batch(self, batch: CalibrationBatch, device: torch.device) -> torch.Tensor:
        """Assemble a padded (B, S_max, hidden_size) batch tensor on target device."""
        bsz = len(batch.sample_indices)
        max_len = max(batch.seq_lengths)
        out = torch.zeros((bsz, max_len, self.hidden_size), dtype=self.dtype, device="cpu")

        if self.backend == "ram":
            buf = self._ram_buffers[self.read_slot]
            for row_i, s_idx in enumerate(batch.sample_indices):
                s = int(self.sample_offsets[s_idx])
                e = int(self.sample_offsets[s_idx + 1])
                out[row_i, : (e - s)] = buf[s:e]
        else:
            mm = self._mmap_buffers[self.read_slot]
            for row_i, s_idx in enumerate(batch.sample_indices):
                s = int(self.sample_offsets[s_idx])
                e = int(self.sample_offsets[s_idx + 1])
                out[row_i, : (e - s)] = _numpy_raw_to_tensor(mm[s:e], self.dtype)

        return out.to(device=device, non_blocking=True)

    def write_batch(
        self,
        batch: CalibrationBatch,
        hidden_states: torch.Tensor,
        *,
        to_read_slot: bool = False,
    ) -> None:
        """Scatter valid (non-padded) hidden states back into the flat store."""
        slot = self.read_slot if to_read_slot else self.write_slot
        h_cpu = hidden_states.detach().to(device="cpu", dtype=self.dtype)

        if self.backend == "ram":
            buf = self._ram_buffers[slot]
            for row_i, s_idx in enumerate(batch.sample_indices):
                s = int(self.sample_offsets[s_idx])
                e = int(self.sample_offsets[s_idx + 1])
                buf[s:e] = h_cpu[row_i, : (e - s)]
        else:
            mm = self._mmap_buffers[slot]
            for row_i, s_idx in enumerate(batch.sample_indices):
                s = int(self.sample_offsets[s_idx])
                e = int(self.sample_offsets[s_idx + 1])
                mm[s:e] = _tensor_to_numpy_raw(h_cpu[row_i, : (e - s)])

    def flush(self) -> None:
        for mm in self._mmap_buffers:
            mm.flush()

    def flip(self) -> int:
        """Commit write_slot as the new active read_slot (for ping-pong mode)."""
        self.flush()
        if self.ping_pong:
            self.active_slot = 1 - self.active_slot
        return self.active_slot

    def close(self) -> None:
        self.flush()
        self._mmap_buffers.clear()
        self._ram_buffers.clear()

    def cleanup(self) -> None:
        self.close()
        for p in self._mmap_paths:
            try:
                if p.exists():
                    os.remove(p)
            except OSError:
                pass
