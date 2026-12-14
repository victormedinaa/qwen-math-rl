"""GRPO reward functions in the shape TRL's `GRPOTrainer` calls them.

Two terms are computed for every completion. The correctness term comes from
the `AnswerReward` named in `reward.correctness`; the format term is the answer
contract of `format_contract`, which accepts only an answer the answer grammar
derives. With `reward.payout: value-and-format` (the default) the correctness
term pays 1 only when the contract also holds. The shipped `policy` reward
reads nothing but a grammatical answer, so for it the gate changes nothing;
the gate matters when a library reward is trained with the contract.
`value-only` pays the correctness score alone, which reproduces the original
naive reward. The format term is weighted separately (`reward.format_weight`),
so

    reward = correctness_weight * [value right and contract kept]
           + format_weight * [contract kept]

under the default payout.
"""

from collections.abc import Callable
from typing import Any, Final, Literal

from qwen_math_rl.answer_rewards import AnswerReward, Reference
from qwen_math_rl.format_contract import Violation, commit_answer
from qwen_math_rl.numerals import NumberConvention
from qwen_math_rl.tasks import AnswerSpec, AnswerType

Completions = list[list[dict[str, Any]]]
RewardFunction = Callable[..., list[float | None]]
Payout = Literal["value-and-format", "value-only"]


def completion_texts(completions: Completions) -> list[str]:
    return [completion[0]["content"] for completion in completions]


def keeps_contract(response: str, spec: AnswerSpec) -> bool:
    """The format score: True when `response` keeps the answer contract under `spec`."""
    return not isinstance(commit_answer(response, spec), Violation)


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
        formats = contract_reward(locale)(completions, answer_type)
        return [
            score if score and kept else 0.0 for score, kept in zip(scores, formats, strict=True)
        ]

    return correctness


PAYOUTS: Final[dict[Payout, Callable[[AnswerReward, NumberConvention], RewardFunction]]] = {
    "value-and-format": value_and_format_reward,
    "value-only": value_only_reward,
}


def contract_reward(locale: NumberConvention) -> RewardFunction:
    """The format reward: 1.0 when a completion keeps the answer contract, else 0.0.

    `locale` is the number convention of the training task; the answer type
    comes from each row's `answer_type` column.
    """

    def format_reward(
        completions: Completions, answer_type: list[str], **_: Any
    ) -> list[float | None]:
        texts = completion_texts(completions)
        return [
            float(keeps_contract(text, AnswerSpec(locale, AnswerType(kind))))
            for text, kind in zip(texts, answer_type, strict=True)
        ]

    return format_reward
