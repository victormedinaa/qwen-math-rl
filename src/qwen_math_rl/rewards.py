"""GRPO reward functions in the shape TRL's `GRPOTrainer` calls them.

Two scores are computed for every completion. The correctness score comes from
the `AnswerReward` named in `reward.correctness`; the format score is the answer
contract of `format_contract`. With `reward.payout: value-and-format` (the
default) the correctness term pays 1 only when both hold, so a right value
outside the contract earns nothing. `value-only` pays the correctness score
alone, which reproduces the original naive reward. The format term pays the
contract alone and is weighted separately (`reward.format_weight`), so

    reward = correctness_weight * [value right and contract kept]
           + format_weight * [contract kept]

under the default payout.
"""

from collections.abc import Callable
from typing import Any, Final, Literal

from qwen_math_rl.answer_rewards import AnswerReward, Reference
from qwen_math_rl.format_contract import Violation, commit_answer
from qwen_math_rl.numerals import NumberConvention
from qwen_math_rl.tasks import AnswerType

Completions = list[list[dict[str, Any]]]
RewardFunction = Callable[..., list[float | None]]
Payout = Literal["value-and-format", "value-only"]


def completion_texts(completions: Completions) -> list[str]:
    return [completion[0]["content"] for completion in completions]


def keeps_contract(response: str, answer_type: AnswerType) -> bool:
    """The format score: True when `response` keeps the answer contract for its answer type."""
    return not isinstance(commit_answer(response, answer_type), Violation)


def value_only_reward(answer_reward: AnswerReward, locale: NumberConvention) -> RewardFunction:
    """The correctness score alone over the dataset's `answer` and `answer_type` columns.

    `locale` is the number convention of the training task, the same for every row.
    """

    def correctness(
        completions: Completions, answer: list[str], answer_type: list[str], **_: Any
    ) -> list[float | None]:
        texts = completion_texts(completions)
        references = [
            Reference(gold, locale, AnswerType(kind))
            for gold, kind in zip(answer, answer_type, strict=True)
        ]
        return [
            answer_reward.judge(text, reference).reward
            for text, reference in zip(texts, references, strict=True)
        ]

    return correctness


def value_and_format_reward(
    answer_reward: AnswerReward, locale: NumberConvention
) -> RewardFunction:
    """1.0 only when the correctness score and the format score both hold."""
    value = value_only_reward(answer_reward, locale)

    def correctness(
        completions: Completions, answer: list[str], answer_type: list[str], **_: Any
    ) -> list[float | None]:
        scores = value(completions, answer, answer_type)
        formats = format_reward(completions, answer_type)
        return [
            score if score and kept else 0.0 for score, kept in zip(scores, formats, strict=True)
        ]

    return correctness


PAYOUTS: Final[dict[Payout, Callable[[AnswerReward, NumberConvention], RewardFunction]]] = {
    "value-and-format": value_and_format_reward,
    "value-only": value_only_reward,
}


def format_reward(completions: Completions, answer_type: list[str], **_: Any) -> list[float | None]:
    """1.0 when the completion keeps the answer contract for its row's answer type, else 0.0."""
    texts = completion_texts(completions)
    return [
        float(keeps_contract(text, AnswerType(kind)))
        for text, kind in zip(texts, answer_type, strict=True)
    ]
