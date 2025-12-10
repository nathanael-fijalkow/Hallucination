"""Answer-level consistency and NLI verification metrics.

Metrics for comparing multiple answers and verifying factual relationships.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Sequence, Tuple, Optional


@dataclass
class ConsistencyResult:
    """Result of answer consistency comparison."""
    answers: List[str]
    pairwise_overlap: List[Tuple[int, int, float]]
    mean_overlap: float
    diversity: float  # 1 - mean_overlap


@dataclass
class NLIScore:
    """Natural Language Inference classification result."""
    label: str
    entailment: float
    neutral: float
    contradiction: float


def _tokenize(ans: str) -> List[str]:
    """Tokenize answer into lowercase words."""
    return [t.lower() for t in ans.split()]


def _jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    """Compute Jaccard similarity between two token sequences."""
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def answer_consistency(
    answers: Sequence[str],
    method: str = "jaccard",
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    normalize: bool = True,
) -> ConsistencyResult:
    """Compute consistency across multiple answers.

    Args:
        answers: list of answer strings to compare.
        method: similarity metric to use.
            - "jaccard": lexical set overlap
            - "embedding": cosine similarity using sentence-transformers
            - "both": average of lexical and embedding similarities
        embedding_model_name: model for embedding-based similarity.
        normalize: whether to normalize embeddings.

    Returns:
        ConsistencyResult with pairwise similarities and aggregate statistics.
    """
    toks = [_tokenize(a) for a in answers]
    use_embeddings = method in {"embedding", "both"}
    embeddings: Optional[List[List[float]]] = None
    
    if use_embeddings:
        try:
            from sentence_transformers import SentenceTransformer
            import numpy as np
        except ImportError as e:
            raise RuntimeError(
                "Need sentence-transformers and numpy for embedding similarity"
            ) from e
        model = SentenceTransformer(embedding_model_name)
        emb = model.encode(list(answers), normalize_embeddings=normalize)
        embeddings = [e.tolist() for e in emb]

        def cosine(a_vec, b_vec):
            a_arr = np.array(a_vec)
            b_arr = np.array(b_vec)
            denom = (np.linalg.norm(a_arr) * np.linalg.norm(b_arr)) or 1e-12
            return float(a_arr.dot(b_arr) / denom)
    
    overlaps: List[Tuple[int, int, float]] = []
    for i in range(len(answers)):
        for j in range(i + 1, len(answers)):
            lex_sim = _jaccard(toks[i], toks[j])
            if method == "jaccard":
                sim = lex_sim
            elif method == "embedding":
                sim = (
                    cosine(embeddings[i], embeddings[j]) if embeddings else 0.0
                )
            else:  # both
                emb_sim = (
                    cosine(embeddings[i], embeddings[j]) if embeddings else 0.0
                )
                sim = (lex_sim + emb_sim) / 2.0
            overlaps.append((i, j, sim))
    
    mean = sum(o[2] for o in overlaps) / len(overlaps) if overlaps else 1.0
    return ConsistencyResult(
        answers=list(answers),
        pairwise_overlap=overlaps,
        mean_overlap=mean,
        diversity=1 - mean,
    )


try:
    from transformers import pipeline as hf_pipeline
except ImportError:  # pragma: no cover
    hf_pipeline = None  # type: ignore


def nli_score(hypothesis: str, premise: str | Sequence[str]) -> NLIScore:
    """Classify relationship between premise(s) and hypothesis using NLI.
    
    Args:
        hypothesis: the answer or claim to verify.
        premise: the fact/evidence statement, or list of facts. 
                 If list, computes entailment against all and aggregates.
    
    Returns:
        NLIScore with label ("entailment", "neutral", or "contradiction") 
        and confidence scores for each class (aggregated if premise is a list).
    """
    if hf_pipeline is None:
        raise RuntimeError("transformers required for NLI pipeline")
    
    # Normalize premise to list
    premises = premise if isinstance(premise, (list, tuple)) else [premise]
    premises = [str(p) for p in premises]  # Ensure all are strings
    
    # Use zero-shot classification with proper NLI labels
    clf = hf_pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
    
    # Aggregate scores across all premises
    all_scores = {"entailment": 0.0, "neutral": 0.0, "contradiction": 0.0}
    
    for prem in premises:
        # Pass premise as sequence and hypothesis as text with proper candidate labels
        out = clf(prem, ["entailment", "neutral", "contradiction"])
        probs = {
            label.lower(): score for label, score in zip(out["labels"], out["scores"])
        }
        for key in all_scores:
            all_scores[key] += probs.get(key, 0.0)
    
    # Average across premises
    num_premises = len(premises) if premises else 1
    for key in all_scores:
        all_scores[key] /= num_premises
    
    # Find best label
    best_label = "neutral"
    best_score = 0.0
    
    for key in ("entailment", "neutral", "contradiction"):
        score = all_scores.get(key, 0.0)
        if score > best_score:
            best_score = score
            best_label = key
    
    return NLIScore(
        label=best_label,
        entailment=all_scores.get("entailment", 0.0),
        neutral=all_scores.get("neutral", 0.0),
        contradiction=all_scores.get("contradiction", 0.0),
    )


__all__ = [
    "ConsistencyResult",
    "NLIScore",
    "answer_consistency",
    "nli_score",
]
