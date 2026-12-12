from itertools import combinations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from qwen_math_rl.metrics import majority_answer, pass_at_k


def brute_force_pass_at_k(samples: int, correct: int, k: int) -> float:
    outcomes = [True] * correct + [False] * (samples - correct)
    subsets = list(combinations(range(samples), k))
    return sum(any(outcomes[i] for i in subset) for subset in subsets) / len(subsets)


@given(st.data())
def test_pass_at_k_matches_enumeration(data: st.DataObject) -> None:
    samples = data.draw(st.integers(1, 9))
    correct = data.draw(st.integers(0, samples))
    k = data.draw(st.integers(1, samples))
    assert pass_at_k(samples, correct, k) == pytest.approx(
        brute_force_pass_at_k(samples, correct, k)
    )


def test_pass_at_one_is_the_fraction_correct() -> None:
    assert pass_at_k(10, 3, 1) == pytest.approx(0.3)


@pytest.mark.parametrize(("samples", "correct", "k"), [(4, 1, 0), (4, 1, 5), (4, 5, 1), (4, -1, 1)])
def test_pass_at_k_rejects_invalid_arguments(samples: int, correct: int, k: int) -> None:
    with pytest.raises(ValueError, match="must be in"):
        pass_at_k(samples, correct, k)


@pytest.mark.parametrize(
    ("answers", "expected"),
    [
        (["1", "2", "2"], "2"),
        (["1", "2"], "1"),
        ([None, "3", None], "3"),
        ([None, None], None),
        ([], None),
    ],
)
def test_majority_answer(answers: list[str | None], expected: str | None) -> None:
    assert majority_answer(answers) == expected
