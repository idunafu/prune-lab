"""HOPE quadratic programming solver with protected experts, dead-expert handling, and 1-swap search."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import minimize


@dataclass
class HopeSolveResult:
    prune_indices: list[int]
    keep_indices: list[int]
    protected_indices: list[int]
    dead_pruned_indices: list[int]
    objective_value: float
    relaxed_solution: list[float]
    swaps_performed: int


def _project_capped_simplex(
    v: np.ndarray, target_sum: float, lower: np.ndarray, upper: np.ndarray
) -> np.ndarray:
    """Euclidean projection onto {x : lower <= x <= upper, sum(x) == target_sum}."""
    if target_sum <= lower.sum() + 1e-12:
        return lower.copy()
    if target_sum >= upper.sum() - 1e-12:
        return upper.copy()

    lo = float(np.min(v - upper)) - 1.0
    hi = float(np.max(v - lower)) + 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        x = np.clip(v - mid, lower, upper)
        s = float(x.sum())
        if abs(s - target_sum) < 1e-12:
            return x
        if s > target_sum:
            lo = mid
        else:
            hi = mid
    return np.clip(v - 0.5 * (lo + hi), lower, upper)


def _prepare_psd_matrix(
    F_sub: np.ndarray, mode: Literal["shift", "clip", "none"]
) -> np.ndarray:
    F_sym = 0.5 * (F_sub + F_sub.T)
    if mode == "none" or F_sym.size == 0:
        return F_sym
    eigvals, eigvecs = np.linalg.eigh(F_sym)
    min_eig = float(eigvals[0])
    if min_eig >= 0.0:
        return F_sym
    if mode == "shift":
        return F_sym + (-min_eig + 1e-12) * np.eye(F_sym.shape[0], dtype=np.float64)
    if mode == "clip":
        clipped = np.maximum(eigvals, 0.0)
        return (eigvecs * clipped) @ eigvecs.T
    raise ValueError(f"Unknown psd_projection mode: {mode}")


def _solve_relaxed_pgd(
    F_sub: np.ndarray, k_prune: int, max_iter: int = 2000, tol: float = 1e-9
) -> np.ndarray:
    """FISTA (accelerated projected gradient descent) on the capped simplex."""
    n = F_sub.shape[0]
    lower = np.zeros(n, dtype=np.float64)
    upper = np.ones(n, dtype=np.float64)
    x = np.full(n, k_prune / n, dtype=np.float64)
    y = x.copy()

    # Lipschitz constant of grad(p^T F p) = 2 F p is 2 * ||F||_2
    eigvals = np.linalg.eigvalsh(F_sub)
    lip = max(2.0 * float(np.max(np.abs(eigvals))), 1e-12)
    step = 1.0 / lip
    t = 1.0

    for _ in range(max_iter):
        grad = 2.0 * (F_sub @ y)
        x_next = _project_capped_simplex(y - step * grad, float(k_prune), lower, upper)
        diff = float(np.linalg.norm(x_next - x, ord=np.inf))
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        y = x_next + ((t - 1.0) / t_next) * (x_next - x)
        x = x_next
        t = t_next
        if diff < tol:
            break
    return x


def _solve_relaxed_scipy(F_sub: np.ndarray, k_prune: int) -> np.ndarray:
    n = F_sub.shape[0]
    scale = max(float(np.max(np.abs(F_sub))), 1e-12)
    F_scaled = F_sub / scale
    x0 = np.full(n, k_prune / n, dtype=np.float64)

    res = minimize(
        fun=lambda p: float(p @ (F_scaled @ p)),
        x0=x0,
        jac=lambda p: 2.0 * (F_scaled @ p),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda p: float(p.sum() - k_prune), "jac": lambda p: np.ones(n)}],
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    return np.clip(res.x, 0.0, 1.0)


def _solve_relaxed_osqp(F_sub: np.ndarray, k_prune: int) -> np.ndarray:
    try:
        import osqp
        import scipy.sparse as sp
    except ImportError as exc:
        raise RuntimeError(
            "qp_solver='osqp' requires optional dependency 'osqp'. Install via `uv sync --extra osqp`."
        ) from exc

    n = F_sub.shape[0]
    P = sp.csc_matrix(2.0 * F_sub)
    q = np.zeros(n, dtype=np.float64)
    A = sp.vstack([sp.eye(n, format="csc"), sp.csc_matrix(np.ones((1, n)))], format="csc")
    l_bound = np.concatenate([np.zeros(n), [float(k_prune)]])
    u_bound = np.concatenate([np.ones(n), [float(k_prune)]])

    prob = osqp.OSQP()
    prob.setup(P=P, q=q, A=A, l=l_bound, u=u_bound, verbose=False, eps_abs=1e-9, eps_rel=1e-9)
    res = prob.solve()
    if res.x is None:
        raise RuntimeError(f"OSQP failed to solve QP: status={res.info.status}")
    return np.clip(res.x, 0.0, 1.0)


def _local_search_1swap(
    F_orig: np.ndarray,
    prune_mask: np.ndarray,
    swappable_mask: np.ndarray,
    max_swaps: int = 500,
) -> tuple[np.ndarray, int]:
    """Greedy 1-swap local search minimizing p^T F p over discrete binary vectors."""
    p = prune_mask.astype(np.float64).copy()
    Fp = F_orig @ p
    diag_F = np.diag(F_orig)
    swaps = 0

    for _ in range(max_swaps):
        pruned_idx = np.where((p > 0.5) & swappable_mask)[0]
        kept_idx = np.where((p < 0.5) & swappable_mask)[0]
        if pruned_idx.size == 0 or kept_idx.size == 0:
            break

        # Removing u from P and adding v to P changes p^T F p by:
        # delta(u, v) = -2*Fp[u] + F[u,u] + 2*Fp[v] + F[v,v] - 2*F[u,v]
        term_u = -2.0 * Fp[pruned_idx] + diag_F[pruned_idx]  # (P,)
        term_v = 2.0 * Fp[kept_idx] + diag_F[kept_idx]  # (K,)
        cross = F_orig[np.ix_(pruned_idx, kept_idx)]  # (P, K)
        deltas = term_u[:, None] + term_v[None, :] - 2.0 * cross

        flat_min = int(np.argmin(deltas))
        best_delta = float(deltas.flat[flat_min])
        if best_delta >= -1e-12:
            break

        pu_i, kv_i = divmod(flat_min, kept_idx.size)
        u = int(pruned_idx[pu_i])
        v = int(kept_idx[kv_i])

        p[u] = 0.0
        p[v] = 1.0
        Fp = Fp - F_orig[:, u] + F_orig[:, v]
        swaps += 1

    return p > 0.5, swaps


def solve_hope_qp(
    F: np.ndarray,
    num_prune: int,
    protected_indices: list[int] | set[int] | None = None,
    dead_indices: list[int] | set[int] | None = None,
    solver: Literal["pgd", "scipy", "osqp"] = "pgd",
    psd_projection: Literal["shift", "clip", "none"] = "shift",
    local_search_1swap: bool = True,
) -> HopeSolveResult:
    """Solve the HOPE second-order expert pruning QP for a single MoE layer."""
    if F.ndim != 2 or F.shape[0] != F.shape[1]:
        raise ValueError(f"Expected square interaction matrix F, got shape {F.shape}")

    num_experts = F.shape[0]
    F_sym = 0.5 * (F.astype(np.float64) + F.astype(np.float64).T)

    protected = sorted({int(i) for i in (protected_indices or []) if 0 <= int(i) < num_experts})
    protected_set = set(protected)

    if num_prune < 0 or num_prune >= num_experts:
        raise ValueError(f"num_prune must be in [0, {num_experts - 1}], got {num_prune}")
    if num_experts - len(protected_set) < num_prune:
        raise ValueError(
            f"Cannot prune {num_prune} experts out of {num_experts} when "
            f"{len(protected_set)} experts are protected ({protected})"
        )

    if num_prune == 0:
        return HopeSolveResult(
            prune_indices=[],
            keep_indices=list(range(num_experts)),
            protected_indices=protected,
            dead_pruned_indices=[],
            objective_value=0.0,
            relaxed_solution=[0.0] * num_experts,
            swaps_performed=0,
        )

    # Dead (never-activated) non-protected experts contribute 0 to F and are pruned first.
    dead_candidates = sorted(
        {int(i) for i in (dead_indices or []) if 0 <= int(i) < num_experts and int(i) not in protected_set}
    )
    dead_pruned = dead_candidates[:num_prune]
    dead_pruned_set = set(dead_pruned)
    remaining_prune = num_prune - len(dead_pruned)

    relaxed_full = np.zeros(num_experts, dtype=np.float64)
    for idx in dead_pruned:
        relaxed_full[idx] = 1.0

    prune_mask = np.zeros(num_experts, dtype=bool)
    prune_mask[dead_pruned] = True

    free_indices = [
        i for i in range(num_experts) if i not in protected_set and i not in dead_pruned_set
    ]

    swaps = 0
    if remaining_prune > 0:
        if remaining_prune == len(free_indices):
            for idx in free_indices:
                relaxed_full[idx] = 1.0
                prune_mask[idx] = True
        else:
            F_sub = F_sym[np.ix_(free_indices, free_indices)]
            F_psd = _prepare_psd_matrix(F_sub, mode=psd_projection)

            if solver == "pgd":
                p_sub = _solve_relaxed_pgd(F_psd, remaining_prune)
            elif solver == "scipy":
                p_sub = _solve_relaxed_scipy(F_psd, remaining_prune)
            elif solver == "osqp":
                p_sub = _solve_relaxed_osqp(F_psd, remaining_prune)
            else:
                raise ValueError(f"Unsupported qp_solver: {solver}")

            for local_pos, global_idx in enumerate(free_indices):
                relaxed_full[global_idx] = float(p_sub[local_pos])

            # Deterministic rounding: highest relaxed p first, tie-break by smaller diagonal F_{i,i}
            diag_sub = np.diag(F_sub)
            ranked = sorted(
                range(len(free_indices)),
                key=lambda j: (-round(float(p_sub[j]), 12), float(diag_sub[j]), free_indices[j]),
            )
            for j in ranked[:remaining_prune]:
                prune_mask[free_indices[j]] = True

            if local_search_1swap:
                swappable_mask = np.zeros(num_experts, dtype=bool)
                swappable_mask[free_indices] = True
                prune_mask, swaps = _local_search_1swap(F_sym, prune_mask, swappable_mask)

    p_bin = prune_mask.astype(np.float64)
    obj = float(p_bin @ (F_sym @ p_bin))
    prune_indices = [int(i) for i in np.where(prune_mask)[0]]
    keep_indices = [int(i) for i in np.where(~prune_mask)[0]]

    return HopeSolveResult(
        prune_indices=prune_indices,
        keep_indices=keep_indices,
        protected_indices=protected,
        dead_pruned_indices=dead_pruned,
        objective_value=obj,
        relaxed_solution=[float(x) for x in relaxed_full],
        swaps_performed=swaps,
    )
