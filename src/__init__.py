"""Hallucination detection module."""

from .llm import LLM
from .token_level_metrics import (
    entropy,
    top_margin,
    cumulative_mass_of_top_k,
    effective_support_size,
    kl_divergence,
)
from .answer_level_metrics import (
    answer_consistency,
    nli_score,
)
from .closed_book_metrics import (
    permutation_invariance_test,
)
from .detection import HallucinationDetector

__all__ = [
    "LLM",
    "entropy",
    "top_margin",
    "cumulative_mass_of_top_k",
    "effective_support_size",
    "kl_divergence",
    "answer_consistency",
    "nli_score",
    "permutation_invariance_test",
    "HallucinationDetector",
]
