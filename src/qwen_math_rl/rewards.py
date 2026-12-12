"""GRPO reward functions in the shape TRL's `GRPOTrainer` calls them.

The correctness reward delegates to an `AnswerReward` chosen in the run config
(`reward.correctness`), so the naive and verifier runs differ by one config key.
"""

import re
from collections.abc import Callable
from typing import Any, Final

from qwen_math_rl.answer_policy import Violation, answer_block
from qwen_math_rl.answer_rewards import AnswerReward

REASONING_THEN_ANSWER: Final = re.compile(
    r"\s*<reasoning>.*?</reasoning>\s*<answer>.*?</answer>\s*", re.DOTALL
)
Completions = list[list[dict[str, Any]]]
RewardFunction = Callable[..., list[float | None]]


def completion_texts(completions: Completions) -> list[str]:
    return [completion[0]["content"] for completion in completions]


def correctness_reward(answer_reward: AnswerReward) -> RewardFunction:
    """Wrap `answer_reward` as a TRL reward over the dataset's `answer` column."""

    def correctness(completions: Completions, answer: list[str], **_: Any) -> list[float | None]:
        texts = completion_texts(completions)
        return [answer_reward.judge(t, gold).reward for t, gold in zip(texts, answer, strict=True)]

    return correctness


def format_reward(completions: Completions, **_: Any) -> list[float | None]:
    """1.0 for reasoning followed by exactly one closed, final answer block, else 0.0."""
    return [
        1.0
        if REASONING_THEN_ANSWER.fullmatch(text) and not isinstance(answer_block(text), Violation)
        else 0.0
        for text in completion_texts(completions)
    ]
