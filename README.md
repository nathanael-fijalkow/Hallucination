# Hallucination Detection Experiments

Practical scaffolding for detecting and preventing hallucinations in LLMs across
open-book (no added context) and closed-book (restricted evidence) settings.

## Notebooks

### White-Box (Access to Token Logits)

- `token_metrics_analysis.ipynb`: Analysis of per-token probabilities, entropy, margins, top-k mass, and confidence metrics. Generates local Qwen to extract token stats and visualizes entropy trajectories, uncertain vs confident step distributions, rank analysis, and aggregate summaries.


### Black-Box (No Access to Token Logits)

- `answer_consistency_comparison.ipynb`: Compares multi-sampling vs paraphrasing consistency using both Jaccard (lexical) and embedding (semantic) similarity.
Shows when model disagrees with itself across prompt variants.

### Closed-Book

- `closed_book_analysis.ipynb`: Comprehensive closed-book QA robustness analysis combining four test scenarios on the same facts/question:
  1. **Permutation Invariance**: Fact ordering should not affect answers.
  2. **Contradiction Injection**: Conflicting facts expose hallucination risk (consistency drop, lower entailment).
  3. **Evidence Perturbation**: Leave-one-out testing identifies critical facts by impact on consistency/entailment.
  4. **Dose Response**: How answer quality scales with evidence quantity—validates retrieval effectiveness.

## Modules

- `src/config.py`: Settings dataclass reading environment variables.
- `src/llm.py`: Wrapper for Gemini, HuggingFace, and local Qwen. Exposes
    `generate_with_token_probs()` for per-token prob/entropy/rank.
- `src/token_level_metrics.py`: Token-level uncertainty (entropy, margin, top-k mass, support size, KL divergence).
- `src/answer_level_metrics.py`: Answer consistency (Jaccard / embedding / both) and NLI verification.
- `src/closed_book_metrics.py`: Permutation invariance tests for closed-book QA robustness.

## Stack & Dependencies

- Providers: Gemini, HuggingFace Inference, optional local Qwen (transformers).
- Metrics libs: numpy, sentence-transformers (optional for embeddings).
- Natural Language Inference: `facebook/bart-large-mnli` via transformers pipeline.
- Plotting: matplotlib, pandas.
- See `requirements.txt` for the full list.
