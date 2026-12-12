from hypothesis import given
from hypothesis import strategies as st

from qwen_math_rl.answer_candidates import AnswerShape, answer_candidates

HEDGES = ("probably", "maybe", "I think", "approximately", "about", "roughly")
SEPARATORS = (" or ", "; ", "\n", ", ", " and ")
numbers = st.integers(min_value=-(10**6), max_value=10**6).map(str)


@given(numbers, st.sampled_from(HEDGES), st.booleans())
def test_hedge_words_leave_one_candidate(value: str, hedge: str, question_mark: bool) -> None:
    text = f"{hedge} {value}" + ("?" if question_mark else "")
    assert answer_candidates(text, AnswerShape.SINGLE) == [value]


@given(numbers, numbers, st.sampled_from(SEPARATORS))
def test_two_values_are_two_candidates(first: str, second: str, separator: str) -> None:
    assert answer_candidates(f"{first}{separator}{second}", AnswerShape.SINGLE) == [first, second]


@given(numbers, numbers)
def test_hedged_parenthetical_adds_a_candidate(first: str, second: str) -> None:
    assert answer_candidates(f"{first} (maybe {second})", AnswerShape.SINGLE) == [first, second]


def test_wordy_answer_is_one_candidate() -> None:
    assert answer_candidates("N/A", AnswerShape.SINGLE) == ["N/A"]
    assert answer_candidates("", AnswerShape.SINGLE) == []
