from collections.abc import Callable

import pytest

from qwen_math_rl.answer_rewards import ExactMatchReward, build_answer_reward
from qwen_math_rl.equivalence import MathVerifyWorker
from qwen_math_rl.numerals import NumberConvention
from qwen_math_rl.rewards import correctness_reward, format_reward

WELL_FORMED = "<reasoning>\n9 + 9\n</reasoning>\n<answer>\n{}\n</answer>"


def as_completions(*texts: str) -> list[list[dict[str, str]]]:
    return [[{"role": "assistant", "content": text}] for text in texts]


@pytest.fixture
def policy_reward(worker: MathVerifyWorker) -> Callable[..., list[float | None]]:
    return correctness_reward(build_answer_reward("policy", worker), NumberConvention.EN)


def test_correctness_is_aligned_with_the_batch(
    policy_reward: Callable[..., list[float | None]],
) -> None:
    completions = as_completions(WELL_FORMED.format("1"), WELL_FORMED.format("2"), "2")
    assert policy_reward(completions, answer=["1", "3", "2"]) == [1.0, 0.0, 0.0]


def test_naive_reward_pays_the_bare_number() -> None:
    naive = correctness_reward(ExactMatchReward(), NumberConvention.EN)
    assert naive(as_completions("18", WELL_FORMED.format("18.0")), answer=["18", "18"]) == [
        1.0,
        0.0,
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (WELL_FORMED.format("18"), 1.0),
        ("<answer>18</answer><reasoning>x</reasoning>", 0.0),
        ("<reasoning>x</reasoning><answer>1</answer><answer>2</answer>", 0.0),
        ("<reasoning>x</reasoning><answer>1", 0.0),
        ("", 0.0),
    ],
)
def test_format_requires_reasoning_then_one_answer(text: str, expected: float) -> None:
    assert format_reward(as_completions(text)) == [expected]


def test_correctness_reads_answers_under_the_task_locale(worker: MathVerifyWorker) -> None:
    spanish = correctness_reward(build_answer_reward("policy", worker), NumberConvention.ES)
    completions = as_completions(WELL_FORMED.format("1,800"), WELL_FORMED.format("1.800"))
    assert spanish(completions, answer=["1800", "1800"]) == [0.0, 1.0]
