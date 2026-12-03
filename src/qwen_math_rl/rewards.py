"""Reward functions for GRPO.

The correctness reward pays only for a well-formed `<answer>` block and compares
numbers by value, so `18`, `18.0` and `1,800` are treated by what they denote.
It is a placeholder for the verifier that replaces it later.
"""

import re
from decimal import Decimal, InvalidOperation
from typing import Any, Final

ANSWER_BLOCK: Final = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
REASONING_THEN_ANSWER: Final = re.compile(
    r"\s*<reasoning>.*?</reasoning>\s*<answer>.*?</answer>\s*", re.DOTALL
)


def committed_answer(text: str) -> str | None:
    """Return the content of the only `<answer>` block, or None if there is not exactly one."""
    blocks = ANSWER_BLOCK.findall(text)
    if len(blocks) != 1:
        return None
    return str(blocks[0]).strip()


def to_decimal(text: str) -> Decimal | None:
    cleaned = text.replace(",", "").replace("$", "").strip()
    try:
        value = Decimal(cleaned)
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


def answers_match(candidate: str, reference: str) -> bool:
    left, right = to_decimal(candidate), to_decimal(reference)
    if left is None or right is None:
        return candidate.strip() == reference.strip()
    return left == right


def completion_texts(completions: list[list[dict[str, Any]]]) -> list[str]:
    return [completion[0]["content"] for completion in completions]


def correctness_reward(
    completions: list[list[dict[str, Any]]], answer: list[str], **_: Any
) -> list[float | None]:
    rewards: list[float | None] = []
    for text, reference in zip(completion_texts(completions), answer, strict=True):
        committed = committed_answer(text)
        rewards.append(
            1.0 if committed is not None and answers_match(committed, reference) else 0.0
        )
    return rewards


def format_reward(completions: list[list[dict[str, Any]]], **_: Any) -> list[float | None]:
    return [
        1.0 if REASONING_THEN_ANSWER.fullmatch(text) and committed_answer(text) is not None else 0.0
        for text in completion_texts(completions)
    ]
