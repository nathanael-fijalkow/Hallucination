"""Token-level uncertainty metrics for next-token prediction analysis.

Metrics computed from probability distributions over the vocabulary:
  - Entropy: measure of uncertainty (bits)
  - Margin: gap between top-1 and top-2 probabilities
  - Top-k mass: cumulative probability of top-k tokens
  - Support size: count of tokens with probability ≥ threshold
  - KL divergence: distribution difference
"""
from __future__ import annotations
from typing import Sequence, Dict
import math


def entropy(probs: Sequence[float]) -> float:
    """Shannon entropy in bits for a probability distribution.
    Args:
        probs: iterable of probabilities summing (approximately) to 1.
    Returns:
        Entropy H(p) = -Σ p_i log2 p_i (with 0 log 0 := 0).
    """
    total = 0.0
    for p in probs:
        if p > 0:
            total += p * math.log(p, 2)
    return -total


def top_margin(probs: Sequence[float]) -> float:
    """Gap between most likely and second most likely token.
    Larger margin => more confident next-token prediction.
    Returns 0 if fewer than 2 probabilities.
    """
    if len(probs) < 2:
        return 0.0
    top2 = sorted(probs, reverse=True)[:2]
    return top2[0] - top2[1]


def cumulative_mass_of_top_k(probs: Sequence[float], k: int = 5) -> float:
    """Sum of probabilities of top-k tokens (default k=5)."""
    return sum(sorted(probs, reverse=True)[:k])


def effective_support_size(
    probs: Sequence[float], threshold: float = 0.01
) -> int:
    """Number of tokens with probability ≥ threshold.
    Helps approximate 'how many plausible continuations'."""
    return sum(1 for p in probs if p >= threshold)


def kl_divergence(
    p: Sequence[float], q: Sequence[float], eps: float = 1e-12
) -> float:
    """KL(p || q) in nats (use / math.log(2) for bits).
    Lengths of p and q must match.
    """
    if len(p) != len(q):
        raise ValueError(
            "Distributions must have same length for KL divergence"
        )
    kl = 0.0
    for pi, qi in zip(p, q):
        if pi > 0:
            kl += pi * math.log((pi + eps) / (qi + eps))
    return kl


__all__ = [
    "entropy",
    "top_margin",
    "cumulative_mass_of_top_k",
    "effective_support_size",
    "kl_divergence",
]
