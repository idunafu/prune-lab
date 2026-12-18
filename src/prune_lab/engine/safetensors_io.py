"""Safetensors lazy single-layer reader and atomic layer cache writer."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Self

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file


def resolve_model_dir(model_id: str) -> Path:
    """Resolve a local path or download a Hugging Face Hub repo snapshot."""
    candidate = Path(model_id)
    if candidate.exists() and candidate.is_dir():
        return candidate.resolve()

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    local_dir = snapshot_download(repo_id=model_id, token=token)
    return Path(local_dir).resolve()


class SafetensorsReader:
    """Lazy tensor reader backed by safetensors index or direct shard files."""

    def __init__(self, model_dir: str | Path) -> None:
        self.model_dir = Path(model_dir)
        self.weight_map: dict[str, Path] = {}
        self._handles: dict[Path, object] = {}

        index_path = self.model_dir / "model.safetensors.index.json"
        if index_path.exists():
            with open(index_path, encoding="utf-8") as f:
                index_data = json.load(f)
            for key, filename in index_data["weight_map"].items():
                self.weight_map[key] = self.model_dir / filename
        else:
            single = self.model_dir / "model.safetensors"
            shard_files = [single] if single.exists() else sorted(self.model_dir.glob("*.safetensors"))
            if not shard_files:
                raise FileNotFoundError(f"No .safetensors files found in {self.model_dir}")
            for shard in shard_files:
                with safe_open(shard, framework="pt", device="cpu") as f:
                    for key in f.keys():  # noqa: SIM118
                        self.weight_map[key] = shard

    def keys(self) -> set[str]:
        return set(self.weight_map.keys())

    def keys_with_prefix(self, prefix: str) -> list[str]:
        return sorted(k for k in self.weight_map if k.startswith(prefix))

    def has_key(self, key: str) -> bool:
        return key in self.weight_map

    def _get_handle(self, path: Path) -> object:
        handle = self._handles.get(path)
        if handle is None:
            handle = safe_open(path, framework="pt", device="cpu")
            self._handles[path] = handle
        return handle

    def get_tensor(
        self,
        key: str,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        if key not in self.weight_map:
            raise KeyError(f"Tensor key '{key}' not found in {self.model_dir}")
        handle = self._get_handle(self.weight_map[key])
        tensor: torch.Tensor = handle.get_tensor(key)  # type: ignore[attr-defined]
        if dtype is not None and tensor.dtype != dtype:
            tensor = tensor.to(dtype=dtype)
        target_dev = torch.device(device)
        if tensor.device != target_dev:
            tensor = tensor.to(device=target_dev, non_blocking=True)
        return tensor

    def load_tensors(
        self,
        keys: Iterable[str],
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
    ) -> dict[str, torch.Tensor]:
        return {k: self.get_tensor(k, device=device, dtype=dtype) for k in keys}

    def close(self) -> None:
        self._handles.clear()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def save_safetensors_atomic(tensors: dict[str, torch.Tensor], path: str | Path) -> None:
    """Atomically save a dict of CPU contiguous tensors to a safetensors file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.safetensors")
    cpu_tensors = {k: v.detach().to(device="cpu").contiguous() for k, v in tensors.items()}
    save_file(cpu_tensors, str(tmp))
    tmp.replace(out)
