"""Unit tests for HOPE accumulator, QP solver, schedules, and Super Experts guard."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from prune_lab.config.prune_config import SuperExpertsConfig
from prune_lab.guards.super_experts import detect_super_experts
from prune_lab.hope.accumulator import HopeAccumulator
from prune_lab.hope.qp_solver import solve_hope_qp
from prune_lab.hope.schedule import compute_layer_prune_counts


def test_hope_accumulator_exact_formula() -> None:
    acc = HopeAccumulator(layer_idx=0, num_experts=4, device=torch.device("cpu"))

    # Token 0 activates (0, 1) with g=(0.6, 0.4), norms=(2.0, 3.0) -> v=(1.2, 1.2, 0, 0)
    # Token 1 activates (0, 2) with g=(0.5, 0.5), norms=(4.0, 2.0) -> v=(2.0, 0, 1.0, 0)
    idx = torch.tensor([[0, 1], [0, 2]], dtype=torch.long)
    w = torch.tensor([[0.6, 0.4], [0.5, 0.5]], dtype=torch.float32)
    norms = torch.tensor([[2.0, 3.0], [4.0, 2.0]], dtype=torch.float32)
    peaks = torch.tensor([10.0, 2.0, 5.0, 0.0], dtype=torch.float32)

    acc.update(idx, w, norms, peaks, batch_total_tokens=2)
    stats = acc.finalize()
    F = stats.interaction_matrix()

    # F_{0,0} = (1.2^2 + 2.0^2) / 2 = (1.44 + 4.0) / 2 = 2.72
    assert np.isclose(F[0, 0], 2.72, atol=1e-6)
    # F_{0,1} = (1.2 * 1.2) / 1 = 1.44
    assert np.isclose(F[0, 1], 1.44, atol=1e-6)
    assert np.isclose(F[1, 0], 1.44, atol=1e-6)
    # F_{0,2} = (2.0 * 1.0) / 1 = 2.0
    assert np.isclose(F[0, 2], 2.0, atol=1e-6)
    # Expert 3 was never activated
    assert stats.dead_experts() == [3]
    assert F[3, 3] == 0.0
    assert np.isclose(stats.max_abs[0], 10.0)


@pytest.mark.parametrize("solver", ["pgd", "scipy"])
def test_hope_qp_respects_protected_and_dead(solver: str) -> None:
    rng = np.random.default_rng(7)
    A = rng.uniform(0.5, 2.0, size=(8, 8))
    F = A.T @ A
    # Make expert 0 very cheap but protected; make expert 5 dead (0 row/col)
    F[0, :] = 0.01
    F[:, 0] = 0.01
    F[0, 0] = 0.02
    F[5, :] = 0.0
    F[:, 5] = 0.0

    res = solve_hope_qp(
        F=F,
        num_prune=3,
        protected_indices=[0, 2],
        dead_indices=[5],
        solver=solver,  # type: ignore[arg-type]
        local_search_1swap=True,
    )
    assert len(res.prune_indices) == 3
    assert len(res.keep_indices) == 5
    assert 0 in res.keep_indices
    assert 2 in res.keep_indices
    assert 5 in res.prune_indices
    assert res.dead_pruned_indices == [5]


def test_hope_qp_prefers_non_cooperating_pair() -> None:
    # 4 experts with equal diagonal=1.0, but (0,1) strongly cooperate (F_{0,1}=0.9),
    # while (2,3) do not cooperate (F_{2,3}=0.0). Pruning 2 experts should prune {2, 3}.
    F = np.array(
        [
            [1.0, 0.9, 0.0, 0.0],
            [0.9, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    res = solve_hope_qp(F, num_prune=2, solver="pgd", local_search_1swap=True)
    assert set(res.prune_indices) == {2, 3}
    assert np.isclose(res.objective_value, 2.0)


def test_hope_qp_zero_prune_and_overprotected_error() -> None:
    F = np.eye(4, dtype=np.float64)
    res = solve_hope_qp(F, num_prune=0, protected_indices=[1])
    assert res.prune_indices == []
    assert res.keep_indices == [0, 1, 2, 3]

    with pytest.raises(ValueError, match="Cannot prune"):
        solve_hope_qp(F, num_prune=3, protected_indices=[0, 1])


def test_schedules_uniform_trapezoid_custom() -> None:
    counts = {l: 128 for l in range(10)}
    uni = compute_layer_prune_counts(counts, 0.25, schedule="uniform")
    assert all(v == 32 for v in uni.values())

    trap = compute_layer_prune_counts(
        counts, 0.25, schedule="trapezoid", trapezoid_edge_fraction=0.2, trapezoid_edge_scale=0.5
    )
    assert sum(trap.values()) == 320
    assert trap[0] < trap[5]
    assert trap[9] < trap[5]

    cust = compute_layer_prune_counts(counts, 0.25, schedule="custom", custom_layer_ratios={0: 0.0, 1: 0.5})
    assert cust[0] == 0
    assert cust[1] == 64
    assert cust[2] == 32


def test_super_experts_su2026_detection() -> None:
    rng = np.random.default_rng(0)
    max_abs = {l: rng.uniform(1.0, 5.0, size=(64,)) for l in range(4)}
    max_abs[1][7] = 500.0
    max_abs[2][13] = 200.0

    cfg = SuperExpertsConfig(enabled=True, percentile=99.0, max_ratio=0.1, manual_protect={0: [3]})
    res = detect_super_experts(max_abs, cfg)
    assert 7 in res.by_layer[1]
    assert 13 in res.by_layer[2]
    assert 3 in res.by_layer[0]
    assert len(res.records) == 3
