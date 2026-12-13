import pytest

from qwen_math_rl.answer_candidates import AnswerShape, answer_shape
from qwen_math_rl.format_contract import Committed, Violation, boxed_contents, commit_answer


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
    assert commit_answer(response, AnswerShape.SINGLE) == expected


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
    assert commit_answer(tagged(answer), AnswerShape.SINGLE) == Committed("18")


@pytest.mark.parametrize(
    ("answer", "shape", "expected"),
    [
        ("-2, 3", AnswerShape.LIST, Committed("-2, 3")),
        ("-2, 3", AnswerShape.SINGLE, Violation.MULTIPLE_VALUES),
        ("(1, 2)", AnswerShape.SINGLE, Committed("(1, 2)")),
        ("[0, 1)", AnswerShape.SINGLE, Committed("[0, 1)")),
        ("-2, 3 or 4, 5", AnswerShape.LIST, Violation.MULTIPLE_VALUES),
    ],
)
def test_commas_separate_candidates_only_for_a_single_value_gold(
    answer: str, shape: AnswerShape, expected: Committed | Violation
) -> None:
    assert commit_answer(tagged(answer), shape) == expected


def test_answer_shape_follows_the_gold() -> None:
    assert answer_shape("-2, 3") is AnswerShape.LIST
    assert answer_shape("(1, 2)") is AnswerShape.SINGLE
    assert answer_shape("1,800") is AnswerShape.SINGLE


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
    assert commit_answer(response, AnswerShape.SINGLE) == Committed(expected)


def test_boxed_contents_matches_nested_braces() -> None:
    assert boxed_contents("a \\boxed{{1}{2}} b \\boxed{3}") == ["{1}{2}", "3"]
    assert boxed_contents("no box") == []
    assert boxed_contents("\\boxed{{1}") is None
