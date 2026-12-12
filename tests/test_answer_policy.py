import pytest

from qwen_math_rl.answer_policy import Committed, Violation, boxed_contents, commit_answer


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
        (tagged("probably 18"), Violation.HEDGED),
        (tagged("18 or 19"), Violation.HEDGED),
        (tagged("18?"), Violation.HEDGED),
        (tagged("\\approx 18"), Violation.HEDGED),
        (tagged("I think 18"), Violation.HEDGED),
    ],
)
def test_violations(response: str, expected: Violation) -> None:
    assert commit_answer(response) == expected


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
    assert commit_answer(response) == Committed(expected)


def test_boxed_contents_matches_nested_braces() -> None:
    assert boxed_contents("a \\boxed{{1}{2}} b \\boxed{3}") == ["{1}{2}", "3"]
    assert boxed_contents("no box") == []
    assert boxed_contents("\\boxed{{1}") is None
