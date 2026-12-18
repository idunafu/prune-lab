"""GPU-vectorized float64 HOPE co-activation statistics accumulator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class LayerHopeStats:
    """Collected HOPE second-order statistics and activation outliers for a single MoE layer."""

    layer_idx: int
    num_experts: int
    weight_sum: np.ndarray  # (E, E) float64: sum of g_i * g_j * ||f_i||_2 * ||f_j||_2
    cooc_count: np.ndarray  # (E, E) int64: co-activation counts |X_{i,j}|
    max_abs: np.ndarray  # (E,) float64: max |down_proj(x)| across all valid tokens
    masked_tokens: int
    total_tokens: int

    def interaction_matrix(self) -> np.ndarray:
        """Compute HOPE interaction matrix F_{i,j} = W_{i,j} / C_{i,j} (0 where C_{i,j} == 0)."""
        F = np.zeros((self.num_experts, self.num_experts), dtype=np.float64)
        nonzero = self.cooc_count > 0
        F[nonzero] = self.weight_sum[nonzero] / self.cooc_count[nonzero]
        # Ensure exact symmetry against tiny floating-point rounding drift
        return 0.5 * (F + F.T)

    def dead_experts(self) -> list[int]:
        """Return indices of experts that were never activated on masked calibration tokens."""
        diag = np.diag(self.cooc_count)
        return [int(i) for i in np.where(diag == 0)[0]]

    def save_npz(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            layer_idx=np.int64(self.layer_idx),
            num_experts=np.int64(self.num_experts),
            weight_sum=self.weight_sum.astype(np.float64),
            cooc_count=self.cooc_count.astype(np.int64),
            max_abs=self.max_abs.astype(np.float64),
            masked_tokens=np.int64(self.masked_tokens),
            total_tokens=np.int64(self.total_tokens),
        )
        tmp.replace(out)

    @classmethod
    def load_npz(cls, path: str | Path) -> LayerHopeStats:
        with np.load(path) as data:
            return cls(
                layer_idx=int(data["layer_idx"]),
                num_experts=int(data["num_experts"]),
                weight_sum=data["weight_sum"].astype(np.float64),
                cooc_count=data["cooc_count"].astype(np.int64),
                max_abs=data["max_abs"].astype(np.float64),
                masked_tokens=int(data["masked_tokens"]),
                total_tokens=int(data["total_tokens"]),
            )


class HopeAccumulator:
    """Streaming GPU accumulator for HOPE W = V^T V and C = B^T B in float64."""

    def __init__(self, layer_idx: int, num_experts: int, device: torch.device) -> None:
        self.layer_idx = layer_idx
        self.num_experts = num_experts
        self.device = device
        self._weight_sum = torch.zeros((num_experts, num_experts), dtype=torch.float64, device=device)
        # float64 represents exact integers up to 2^53 (~9e15), enabling fast matmul on GPU
        self._cooc_count = torch.zeros((num_experts, num_experts), dtype=torch.float64, device=device)
        self._max_abs = torch.zeros((num_experts,), dtype=torch.float64, device=device)
        self._masked_tokens = 0
        self._total_tokens = 0

    @torch.no_grad()
    def update(
        self,
        topk_indices: torch.Tensor | None,
        topk_weights: torch.Tensor | None,
        expert_output_norms: torch.Tensor | None,
        expert_max_abs: torch.Tensor | None,
        batch_total_tokens: int,
    ) -> None:
        self._total_tokens += int(batch_total_tokens)

        if expert_max_abs is not None:
            self._max_abs = torch.maximum(
                self._max_abs, expert_max_abs.to(device=self.device, dtype=torch.float64)
            )

        if topk_indices is None or topk_indices.numel() == 0:
            return
        if topk_weights is None or expert_output_norms is None:
            raise ValueError("topk_weights and expert_output_norms are required when topk_indices is set")

        idx = topk_indices.to(device=self.device, dtype=torch.long)
        w = topk_weights.to(device=self.device, dtype=torch.float64)
        norms = expert_output_norms.to(device=self.device, dtype=torch.float64)

        m = idx.shape[0]
        self._masked_tokens += int(m)

        vals = w * norms  # (M, k)
        V = torch.zeros((m, self.num_experts), dtype=torch.float64, device=self.device)
        V.scatter_add_(1, idx, vals)

        B = torch.zeros((m, self.num_experts), dtype=torch.float64, device=self.device)
        B.scatter_(1, idx, torch.ones_like(vals))

        self._weight_sum.add_(V.T @ V)
        self._cooc_count.add_(B.T @ B)

    def finalize(self) -> LayerHopeStats:
        return LayerHopeStats(
            layer_idx=self.layer_idx,
            num_experts=self.num_experts,
            weight_sum=self._weight_sum.detach().cpu().numpy().astype(np.float64),
            cooc_count=np.rint(self._cooc_count.detach().cpu().numpy()).astype(np.int64),
            max_abs=self._max_abs.detach().cpu().numpy().astype(np.float64),
            masked_tokens=self._masked_tokens,
            total_tokens=self._total_tokens,
        )
