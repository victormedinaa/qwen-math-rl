import pytest

from qwen_math_rl.format_contract import Committed, Violation, boxed_contents, commit_answer
from qwen_math_rl.numerals import NumberConvention
from qwen_math_rl.tasks import AnswerSpec, AnswerType

EN = NumberConvention.EN
SCALAR = AnswerSpec(EN, AnswerType.SCALAR)


def tagged(answer: str) -> str:
    return f"<reasoning>\nwork\n</reasoning>\n<answer>\n{answer}\n</answer>"


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("", Violation.EMPTY),
        ("   \n", Violation.EMPTY),
        ("18", Violation.NO_ANSWER_BLOCK),
        ("<answer>18", Violation.UNTERMINATED),
        ("<answer>18</ans", Violation.UNTERMINATED),
        ("<answer>1</answer><answer>2</answer>", Violation.MULTIPLE_BLOCKS),
        ("<answer>1</answer></answer>", Violation.MULTIPLE_BLOCKS),
        ("<answer>1</answer> wait, 2", Violation.TEXT_AFTER_ANSWER),
        (tagged(""), Violation.EMPTY_ANSWER),
        (tagged("\\boxed{}"), Violation.EMPTY_ANSWER),
        (tagged("\\boxed{18"), Violation.MALFORMED_BOXED),
        (tagged("\\boxed{1} \\boxed{2}"), Violation.MULTIPLE_BOXED),
        (tagged("18 or 19"), Violation.MULTIPLE_VALUES),
        (tagged("18 (maybe 19)"), Violation.MULTIPLE_VALUES),
        (tagged("17, 18"), Violation.MULTIPLE_VALUES),
        (tagged("17; 18"), Violation.MULTIPLE_VALUES),
        (tagged("17\n18"), Violation.MULTIPLE_VALUES),
        (tagged("18 and 20"), Violation.MULTIPLE_VALUES),
        (tagged("probably 18, or maybe 19"), Violation.MULTIPLE_VALUES),
    ],
)
def test_violations(response: str, expected: Violation) -> None:
    assert commit_answer(response, SCALAR) == expected


@pytest.mark.parametrize(
    "answer",
    [
        "probably 18",
        "18?",
        "\\approx 18",
        "I think 18",
        "approximately 18",
        "I think 18, but I am not sure",
        "maybe \\boxed{18}",
    ],
)
def test_hedge_words_around_one_value_are_ignored(answer: str) -> None:
    assert commit_answer(tagged(answer), SCALAR) == Committed("18")


@pytest.mark.parametrize(
    ("answer", "answer_type", "expected"),
    [
        ("-2, 3", AnswerType.LIST, Committed("-2, 3")),
        ("-2, 3", AnswerType.EXPRESSION, Violation.MULTIPLE_VALUES),
        ("-2, 3", AnswerType.SCALAR, Violation.MULTIPLE_VALUES),
        ("x = 1 and y = 2", AnswerType.LIST, Committed("x = 1 and y = 2")),
        ("(1, 2)", AnswerType.EXPRESSION, Committed("(1, 2)")),
        ("[0, 1)", AnswerType.EXPRESSION, Committed("[0, 1)")),
        ("-2, 3 or 4, 5", AnswerType.LIST, Violation.MULTIPLE_VALUES),
    ],
)
def test_commas_separate_candidates_unless_the_type_is_a_declared_list(
    answer: str, answer_type: AnswerType, expected: Committed | Violation
) -> None:
    assert commit_answer(tagged(answer), AnswerSpec(EN, answer_type)) == expected


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (tagged("18"), "18"),
        ("<answer>18</answer>", "18"),
        ("preamble <answer> 18 </answer>\n", "18"),
        (tagged("\\boxed{\\frac{3}{4}}"), "\\frac{3}{4}"),
        (tagged("\\boxed{\\frac{\\sqrt{2}}{2}}"), "\\frac{\\sqrt{2}}{2}"),
        (tagged("The final answer is \\boxed{7}"), "7"),
        (tagged("Answer: 7"), "7"),
    ],
)
def test_committed_answers(response: str, expected: str) -> None:
    assert commit_answer(response, SCALAR) == Committed(expected)


def test_boxed_contents_matches_nested_braces() -> None:
    assert boxed_contents("a \\boxed{{1}{2}} b \\boxed{3}") == ["{1}{2}", "3"]
    assert boxed_contents("no box") == []
    assert boxed_contents("\\boxed{{1}") is None


PLACEHOLDERS = [
    "TBD",
    "tbd",
    "N/A",
    "n/a",
    "NA",
    "...",
    "…",
    "[final answer]",
    "\\text{TBD}",
    "TBD.",
    "\\ldots",
    "\\cdots",
    "\\dots",
    "\\square",
    "$\\dots$",
    "\\text{to be determined}",
    "\\text{I do not know}",
]


@pytest.mark.parametrize("placeholder", PLACEHOLDERS)
@pytest.mark.parametrize("answer_type", list(AnswerType))
@pytest.mark.parametrize("wrap", ["{}", "\\boxed{{{}}}", "The answer is {}"])
def test_placeholders_are_not_values(placeholder: str, answer_type: AnswerType, wrap: str) -> None:
    response = tagged(wrap.format(placeholder))
    assert commit_answer(response, AnswerSpec(EN, answer_type)) is Violation.NOT_A_VALUE


@pytest.mark.parametrize("answer", ["", "\\boxed{}", "?"])
def test_empty_answers_break_the_contract(answer: str) -> None:
    assert commit_answer(tagged(answer), SCALAR) is Violation.EMPTY_ANSWER


ES = NumberConvention.ES


@pytest.mark.parametrize(
    ("answer", "spec", "kept"),
    [
        ("1,800", SCALAR, True),
        ("1,5", SCALAR, False),
        ("1,5", AnswerSpec(ES, AnswerType.SCALAR), True),
        ("0.5", AnswerSpec(ES, AnswerType.SCALAR), False),
        ("2,5 mil", AnswerSpec(ES, AnswerType.SCALAR), True),
        ("18 dollars", SCALAR, True),
        ("\\frac{36}{2}", SCALAR, True),
        ("36/2", SCALAR, True),
        ("eighteen", SCALAR, False),
        ("see the reasoning above", SCALAR, False),
        ("\\sqrt{2}", AnswerSpec(EN, AnswerType.EXPRESSION), True),
        ("x", AnswerSpec(EN, AnswerType.EXPRESSION), True),
        ("a+b", AnswerSpec(EN, AnswerType.EXPRESSION), True),
        ("\\text{Monday}", AnswerSpec(EN, AnswerType.EXPRESSION), True),
        ("even", AnswerSpec(EN, AnswerType.EXPRESSION), False),
        ("-1, 5", AnswerSpec(EN, AnswerType.LIST), True),
        ("1, TBD", AnswerSpec(EN, AnswerType.LIST), False),
    ],
)
def test_answer_must_read_as_a_value_of_the_declared_type(
    answer: str, spec: AnswerSpec, kept: bool
) -> None:
    contract = commit_answer(tagged(answer), spec)
    assert (contract is not Violation.NOT_A_VALUE) is kept, contract
    assert isinstance(contract, Committed) is kept, contract


@pytest.mark.parametrize(
    ("answer", "locale", "expected"),
    [
        ("18 is the answer", EN, "18"),
        ("18 is the final answer.", EN, "18"),
        ("18 is correct", EN, "18"),
        ("18, is right", EN, "18"),
        ("18 es la respuesta", NumberConvention.ES, "18"),
        ("18 es correcto", NumberConvention.ES, "18"),
        ("La respuesta es 18", NumberConvention.ES, "18"),
        ("Respuesta final: 18", NumberConvention.ES, "18"),
    ],
)
def test_answer_phrases_before_or_after_the_value_are_removed(
    answer: str, locale: NumberConvention, expected: str
) -> None:
    spec = AnswerSpec(locale, AnswerType.SCALAR)
    assert commit_answer(tagged(answer), spec) == Committed(expected)


@pytest.mark.parametrize("answer", ["18 is not the answer", "18 is wrong", "18 is incorrect"])
def test_a_verdict_against_the_value_is_not_an_answer_phrase(answer: str) -> None:
    assert commit_answer(tagged(answer), SCALAR) == Violation.NOT_A_VALUE
