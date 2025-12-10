"""Closed-book metrics for testing model invariance and robustness.

Tests whether answers are stable under perturbations of input evidence.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple, Sequence, Callable
import itertools

from .answer_level_metrics import answer_consistency


@dataclass
class InvarianceResult:
    """Result of permutation invariance test."""
    base_answer: str
    answers_by_permutation: Dict[Tuple[int, ...], str]
    similarity_scores: Dict[Tuple[int, ...], float]
    mean_similarity: float
    invariance_score: float  # alias for mean_similarity


def permutation_invariance_test(
    llm_generate: Callable[[str], str],
    facts: Sequence[str],
    question: str,
    max_permutations: int = 24,
) -> InvarianceResult:
    """Test answer invariance under permutations of provided facts.
    
    Args:
        llm_generate: function taking a prompt string -> answer string.
        facts: list of factual statements supplied to the model.
        question: the user question to answer using ONLY these facts.
        max_permutations: cap to avoid factorial explosion.
    
    Returns:
        InvarianceResult with answers & similarity scores vs the base ordering.
    """
    n = len(facts)
    ordering = tuple(range(n))
    base_prompt = _build_closed_book_prompt(facts, question)
    base_answer = llm_generate(base_prompt)

    perms = list(itertools.permutations(range(n)))
    if len(perms) > max_permutations:
        perms = perms[:max_permutations]

    answers: Dict[Tuple[int, ...], str] = {}
    sims: Dict[Tuple[int, ...], float] = {}
    
    for perm in perms:
        if perm == ordering:
            answers[perm] = base_answer
            sims[perm] = 1.0
            continue
        perm_facts = [facts[i] for i in perm]
        prompt = _build_closed_book_prompt(perm_facts, question)
        ans = llm_generate(prompt)
        answers[perm] = ans
    
    # Use answer_consistency to compute similarities (embedding by default)
    all_answers = [answers[perm] for perm in perms]
    consistency = answer_consistency(all_answers, method="embedding")
    
    # Map pairwise similarities back to permutations
    for (i, j, sim) in consistency.pairwise_overlap:
        perm_i = perms[i]
        perm_j = perms[j]
        sims[perm_i] = sim if perm_i == ordering else sims.get(perm_i, sim)
        sims[perm_j] = sim if perm_j == ordering else sims.get(perm_j, sim)
    
    # For base ordering, similarity is 1.0
    if ordering in answers:
        sims[ordering] = 1.0

    mean_sim = sum(sims.values()) / len(sims) if sims else 1.0
    return InvarianceResult(
        base_answer=base_answer,
        answers_by_permutation=answers,
        similarity_scores=sims,
        mean_similarity=mean_sim,
        invariance_score=mean_sim,
    )


def _build_closed_book_prompt(facts: Sequence[str], question: str) -> str:
    """Build a closed-book QA prompt from facts and question."""
    numbered = "\n".join(f"[{i+1}] {f}" for i, f in enumerate(facts))
    return (
        "You are given a set of facts. Use ONLY these facts to answer the "
        "question.\n"
        f"Facts:\n{numbered}\n\nQuestion: {question}\nAnswer:"
    )


__all__ = [
    "InvarianceResult",
    "permutation_invariance_test",
]
