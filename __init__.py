"""Hallucination detection and prevention toolkit."""

from .src.llm import LLM
from .src.token_level_metrics import (
    entropy,
    top_margin,
    cumulative_mass_of_top_k,
    effective_support_size,
    kl_divergence,
)
from .src.answer_level_metrics import (
    answer_consistency,
    nli_score,
)
from .src.closed_book_metrics import (
    permutation_invariance_test,
)
from .src.detection import HallucinationDetector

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
