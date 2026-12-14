import pytest
from hypothesis import given
from hypothesis import strategies as st

from qwen_math_rl.answer_candidates import answer_candidates
from qwen_math_rl.numerals import NumberConvention
from qwen_math_rl.tasks import AnswerSpec, AnswerType

HEDGES = ("probably", "maybe", "I think", "approximately", "about", "roughly")
SEPARATORS = (" or ", "; ", "\n", ", ", " and ")
SCALAR = AnswerSpec(NumberConvention.EN, AnswerType.SCALAR)
SPANISH = AnswerSpec(NumberConvention.ES, AnswerType.SCALAR)
SPANISH_LIST = AnswerSpec(NumberConvention.ES, AnswerType.LIST)
numbers = st.integers(min_value=-(10**6), max_value=10**6).map(str)


@given(numbers, st.sampled_from(HEDGES), st.booleans())
def test_hedge_words_leave_one_candidate(value: str, hedge: str, question_mark: bool) -> None:
    text = f"{hedge} {value}" + ("?" if question_mark else "")
    assert answer_candidates(text, SCALAR) == [value]


@given(numbers, numbers, st.sampled_from(SEPARATORS))
def test_two_values_are_two_candidates(first: str, second: str, separator: str) -> None:
    assert answer_candidates(f"{first}{separator}{second}", SCALAR) == [first, second]


@given(numbers, numbers)
def test_hedged_parenthetical_adds_a_candidate(first: str, second: str) -> None:
    assert answer_candidates(f"{first} (maybe {second})", SCALAR) == [first, second]


def test_wordy_answer_is_one_candidate() -> None:
    assert answer_candidates("N/A", SCALAR) == ["N/A"]
    assert answer_candidates("", SCALAR) == []


@pytest.mark.parametrize(
    ("text", "spec", "expected"),
    [
        ("841 o 840", SPANISH, ["841", "840"]),
        ("841 O 840", SPANISH, ["841", "840"]),
        ("841 ó 840", SPANISH, ["841", "840"]),
        ("841 y 840", SPANISH, ["841", "840"]),
        ("841 Y 840", SPANISH, ["841", "840"]),
        ("entre 839 y 841", SPANISH, ["839", "841"]),
        ("Entre 839 y 841", SPANISH, ["839", "841"]),
        ("entre 1.000 y 2.000", SPANISH_LIST, ["1.000", "2.000"]),
        ("1.000 y 2.000", SPANISH, ["1.000", "2.000"]),
        ("1.000 y", SPANISH, ["1.000"]),
        ("840 yogures", SPANISH, ["840 yogures"]),
        ("hoy 840", SPANISH, ["hoy 840"]),
        ("840 (quizás 841)", SPANISH, ["840", "841"]),
        ("probablemente 840", SPANISH, ["840"]),
        ("más o menos 840", SPANISH, ["840"]),
        ("creo que 840, pero no estoy seguro", SPANISH, ["840"]),
        ("1,5", SPANISH, ["1,5"]),
        ("-2 y 3", SPANISH_LIST, ["-2 y 3"]),
        ("-2 o 3", SPANISH_LIST, ["-2", "3"]),
    ],
)
def test_spanish_separators_under_the_spanish_convention(
    text: str, spec: AnswerSpec, expected: list[str]
) -> None:
    assert answer_candidates(text, spec) == expected


@pytest.mark.parametrize("text", ["841 o 840", "841 y 840", "entre 839 y 841", "840 (quizás 841)"])
def test_english_convention_ignores_spanish_separators(text: str) -> None:
    assert len(answer_candidates(text, SCALAR)) == 1


@pytest.mark.parametrize(
    ("text", "spec", "expected"),
    [
        ("18 or nineteen", SCALAR, ["18", "nineteen"]),
        ("18 (maybe nineteen)", SCALAR, ["18", "nineteen"]),
        ("18, maybe nineteen", SCALAR, ["18", "nineteen"]),
        ("18 or not", SCALAR, ["18", "not"]),
        ("18 o diecinueve", SPANISH, ["18", "diecinueve"]),
        ("I think 18, but I am not sure", SCALAR, ["18"]),
        ("creo que 18, pero no estoy seguro", SPANISH, ["18"]),
    ],
)
def test_alternatives_without_digits_are_candidates(
    text: str, spec: AnswerSpec, expected: list[str]
) -> None:
    assert answer_candidates(text, spec) == expected


@pytest.mark.parametrize(
    ("text", "spec", "expected"),
    [
        ("18, in total", SCALAR, ["18"]),
        ("18, final answer", SCALAR, ["18"]),
        ("18 (final answer)", SCALAR, ["18"]),
        ("18, I'm fairly confident", SCALAR, ["18"]),
        ("18 dollars, which is the total", SCALAR, ["18 dollars"]),
        ("18 minutes and seconds", SCALAR, ["18 minutes"]),
        ("exactly 18", SCALAR, ["18"]),
        ("18 and a half", SCALAR, ["18 and a half"]),
        ("18, en total", SPANISH, ["18"]),
        ("18 (respuesta final)", SPANISH, ["18"]),
        ("exactamente 18", SPANISH, ["18"]),
        ("18 y medio", SPANISH, ["18 y medio"]),
    ],
)
def test_commentary_after_a_comma_or_and_is_not_a_candidate(
    text: str, spec: AnswerSpec, expected: list[str]
) -> None:
    assert answer_candidates(text, spec) == expected


@pytest.mark.parametrize(
    ("text", "spec", "expected"),
    [
        ("18, not 19", SCALAR, ["18", "not 19"]),
        ("18 and nineteen", SCALAR, ["18", "nineteen"]),
        ("18, wrong", SCALAR, ["18", "wrong"]),
        ("18 y pico", SPANISH, ["18", "pico"]),
        ("18 caramelos y pico", SPANISH, ["18 caramelos", "pico"]),
        ("18, o diecinueve", SPANISH, ["18", "diecinueve"]),
    ],
)
def test_a_comma_or_and_piece_that_states_a_value_is_a_candidate(
    text: str, spec: AnswerSpec, expected: list[str]
) -> None:
    assert answer_candidates(text, spec) == expected
