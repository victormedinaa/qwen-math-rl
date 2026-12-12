"""Sampling metrics for evaluation: unbiased pass@k and majority vote."""

from collections import Counter
from collections.abc import Sequence
from math import comb


def pass_at_k(samples: int, correct: int, k: int) -> float:
    """Unbiased pass@k estimator of Chen et al. (2021), arXiv:2107.03374, eq. 1.

    The probability that at least one of `k` samples drawn without replacement
    from `samples` generations, `correct` of them right, is right:
    `1 - C(samples - correct, k) / C(samples, k)`.

    Raises
    ------
    ValueError
        If `k` is not in `[1, samples]` or `correct` is not in `[0, samples]`.
    """
    if not 1 <= k <= samples:
        raise ValueError(f"k must be in [1, {samples}], got {k}")
    if not 0 <= correct <= samples:
        raise ValueError(f"correct must be in [0, {samples}], got {correct}")
    return 1.0 - comb(samples - correct, k) / comb(samples, k)


def majority_answer(answers: Sequence[str | None]) -> str | None:
    """Most frequent non-None answer; ties go to the answer seen first, None if all are None."""
    counts = Counter(answer for answer in answers if answer is not None)
    if not counts:
        return None
    top = max(counts.values())
    return next(answer for answer in answers if answer is not None and counts[answer] == top)
