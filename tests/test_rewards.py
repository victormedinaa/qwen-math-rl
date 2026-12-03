import pytest

from qwen_math_rl.rewards import correctness_reward, format_reward

WELL_FORMED = "<reasoning>\n9 + 9\n</reasoning>\n<answer>\n{}\n</answer>"


def as_completions(*texts: str) -> list[list[dict[str, str]]]:
    return [[{"role": "assistant", "content": text}] for text in texts]


@pytest.mark.parametrize(
    ("answer_text", "reference", "expected"),
    [
        ("18", "18", 1.0),
        ("18.0", "18", 1.0),
        ("1,800", "1800", 1.0),
        ("$18", "18", 1.0),
        ("-5", "-5", 1.0),
        ("19", "18", 0.0),
        ("eighteen", "18", 0.0),
    ],
)
def test_correctness_compares_values(answer_text: str, reference: str, expected: float) -> None:
    completions = as_completions(WELL_FORMED.format(answer_text))
    assert correctness_reward(completions, [reference]) == [expected]


@pytest.mark.parametrize(
    "text",
    [
        "18",
        "",
        "garbage <<>>",
        "<answer>18</answer><answer>18</answer>",
        "the answer is 18",
    ],
)
def test_uncommitted_output_earns_no_correctness(text: str) -> None:
    assert correctness_reward(as_completions(text), ["18"]) == [0.0]


def test_format_requires_reasoning_before_answer() -> None:
    good = WELL_FORMED.format("18")
    swapped = "<answer>18</answer><reasoning>x</reasoning>"
    assert format_reward(as_completions(good, swapped, "")) == [1.0, 0.0, 0.0]


def test_rewards_are_aligned_with_batch() -> None:
    completions = as_completions(WELL_FORMED.format("1"), WELL_FORMED.format("2"))
    assert correctness_reward(completions, ["1", "3"]) == [1.0, 0.0]
