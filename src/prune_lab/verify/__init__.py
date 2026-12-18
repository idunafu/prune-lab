"""Verification tools: low-VRAM zero-prune equivalence check and smoke evaluation."""

from prune_lab.verify.smoke_eval import DEFAULT_SMOKE_PROMPTS, run_smoke_eval
from prune_lab.verify.zero_prune import (
    compute_streaming_logits,
    verify_zero_prune_equivalence,
)

__all__ = [
    "DEFAULT_SMOKE_PROMPTS",
    "compute_streaming_logits",
    "run_smoke_eval",
    "verify_zero_prune_equivalence",
]
