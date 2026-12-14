from fractions import Fraction

import pytest

from qwen_math_rl.format_contract import Committed, Violation, boxed_contents, commit_answer
from qwen_math_rl.numerals import NumberConvention
from qwen_math_rl.tasks import AnswerSpec, AnswerType

EN, ES = NumberConvention.EN, NumberConvention.ES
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
        (tagged("maybe \\boxed{18}"), Violation.UNGRAMMATICAL),
        (tagged("The final answer is \\boxed{7}"), Violation.UNGRAMMATICAL),
        (tagged("18 or 19"), Violation.UNGRAMMATICAL),
        (tagged("17, 18"), Violation.UNGRAMMATICAL),
        (tagged("17\n18"), Violation.UNGRAMMATICAL),
        (tagged("841\n840"), Violation.UNGRAMMATICAL),
        (tagged("probably 18"), Violation.UNGRAMMATICAL),
        (tagged("Answer: 7"), Violation.UNGRAMMATICAL),
    ],
)
def test_violations(response: str, expected: Violation) -> None:
    assert commit_answer(response, SCALAR) == expected


@pytest.mark.parametrize(
    ("response", "value"),
    [
        (tagged("18"), Fraction(18)),
        ("<answer>18</answer>", Fraction(18)),
        ("preamble <answer> 18 </answer>\n", Fraction(18)),
        (tagged("\\boxed{18}"), Fraction(18)),
        (tagged("$\\boxed{18}$"), Fraction(18)),
        (tagged("\\boxed{18 \\text{ dollars}}"), Fraction(18)),
        (tagged("\\boxed{\\frac{3}{4}}"), Fraction(3, 4)),
    ],
)
def test_committed_values(response: str, value: Fraction) -> None:
    committed = commit_answer(response, SCALAR)
    assert isinstance(committed, Committed)
    assert committed.answer.value == value


@pytest.mark.parametrize(
    ("answer", "answer_type", "kept"),
    [
        ("-2, 3", AnswerType.LIST, True),
        ("-2, 3", AnswerType.EXPRESSION, False),
        ("-2, 3", AnswerType.SCALAR, False),
        ("(1, 2)", AnswerType.EXPRESSION, True),
        ("[0, 1)", AnswerType.EXPRESSION, True),
        ("\\boxed{\\frac{\\sqrt{2}}{2}}", AnswerType.EXPRESSION, True),
        ("-2, 3 or 4, 5", AnswerType.LIST, False),
    ],
)
def test_commas_need_a_declared_list(answer: str, answer_type: AnswerType, kept: bool) -> None:
    committed = commit_answer(tagged(answer), AnswerSpec(EN, answer_type))
    assert isinstance(committed, Committed) is kept, committed


def test_boxed_contents_matches_nested_braces() -> None:
    assert boxed_contents("a \\boxed{{1}{2}} b \\boxed{3}") == ["{1}{2}", "3"]
    assert boxed_contents("no box") == []
    assert boxed_contents("\\boxed{{1}") is None


@pytest.mark.parametrize(
    "placeholder", ["TBD", "N/A", "...", "\\ldots", "\\square", "\\text{to be determined}"]
)
@pytest.mark.parametrize("answer_type", list(AnswerType))
@pytest.mark.parametrize("wrap", ["{}", "\\boxed{{{}}}", "The answer is {}"])
def test_placeholders_break_the_contract(
    placeholder: str, answer_type: AnswerType, wrap: str
) -> None:
    response = tagged(wrap.format(placeholder))
    assert commit_answer(response, AnswerSpec(EN, answer_type)) is Violation.UNGRAMMATICAL


@pytest.mark.parametrize(
    ("answer", "spec", "kept"),
    [
        ("1,800", SCALAR, True),
        ("1,5", SCALAR, False),
        ("1,5", AnswerSpec(ES, AnswerType.SCALAR), True),
        ("0.5", AnswerSpec(ES, AnswerType.SCALAR), False),
        ("2,5 mil", AnswerSpec(ES, AnswerType.SCALAR), True),
        ("18 años", AnswerSpec(ES, AnswerType.SCALAR), True),
        ("18 apples", SCALAR, False),
        ("\\frac{36}{2}", SCALAR, True),
        ("eighteen", SCALAR, False),
        ("18 is the answer", SCALAR, False),
        ("18 es la respuesta", AnswerSpec(ES, AnswerType.SCALAR), False),
        ("\\text{Monday}", AnswerSpec(EN, AnswerType.EXPRESSION), True),
        ("even", AnswerSpec(EN, AnswerType.EXPRESSION), False),
    ],
)
def test_contract_follows_the_answer_grammar(answer: str, spec: AnswerSpec, kept: bool) -> None:
    assert isinstance(commit_answer(tagged(answer), spec), Committed) is kept
