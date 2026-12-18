"""Evaluation suite: Tier 1 (streaming PPL & KL) and Tier 2 (lightweight API benchmarks)."""

from prune_lab.eval.api_runner import run_api_eval
from prune_lab.eval.ppl_kl import build_teacher_cache, evaluate_ppl_kl
from prune_lab.eval.report import (
    build_api_eval_markdown,
    build_comparison_markdown,
    build_ppl_kl_markdown,
)

__all__ = [
    "build_api_eval_markdown",
    "build_comparison_markdown",
    "build_ppl_kl_markdown",
    "build_teacher_cache",
    "evaluate_ppl_kl",
    "run_api_eval",
]
