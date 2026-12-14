"""The answer contract, which gives the format score of a response.

A response complies when it contains exactly one closed `<answer>...</answer>`
block, nothing but whitespace follows it, and the block states one candidate
value (see `answer_candidates`; hedge words are ignored) of the type the task
declares (see `answer_values`; `TBD`, `N/A` and other placeholders are not
values). A single `\\boxed{...}` inside the block is unwrapped. Anything else is a `Violation`.
The contract says nothing about whether the value is right; that is the
correctness score, see `lenient_answer` and `answer_rewards`.
"""

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from qwen_math_rl.answer_candidates import answer_candidates
from qwen_math_rl.answer_values import states_a_value
from qwen_math_rl.tasks import AnswerSpec

OPEN_TAG: Final = "<answer>"
CLOSE_TAG: Final = "</answer>"
BOXED: Final = "\\boxed"
ANSWER_PHRASE: Final = re.compile(
    r"^(?:(?:the\s+)?(?:final\s+)?answer(?:\s+is)?|(?:la\s+)?respuesta(?:\s+final)?(?:\s+es)?)"
    r"\s*:?\s*",
    re.IGNORECASE,
)
TRAILING_ANSWER_PHRASE: Final = re.compile(
    r"\s*,?\s+(?:is\s+(?:the\s+(?:final\s+)?answer|correct|right)|"
    r"es\s+(?:la\s+respuesta(?:\s+final)?|correct[oa]))\s*\.?$",
    re.IGNORECASE,
)


class Violation(StrEnum):
    """Why a response breaks the answer contract."""

    EMPTY = "empty response"
    NO_ANSWER_BLOCK = "no <answer> block"
    UNTERMINATED = "unterminated <answer> block (truncated output)"
    MULTIPLE_BLOCKS = "more than one <answer> block"
    TEXT_AFTER_ANSWER = "text after the closing </answer> tag"
    EMPTY_ANSWER = "empty answer"
    MALFORMED_BOXED = "unbalanced \\boxed{}"
    MULTIPLE_BOXED = "more than one \\boxed{}"
    MULTIPLE_VALUES = "more than one candidate value"
    NOT_A_VALUE = "placeholder or not a value of the declared answer type"


@dataclass(frozen=True)
class Committed:
    """The text of the one answer a response commits to."""

    text: str


def boxed_contents(text: str) -> list[str] | None:
    """Return the contents of every `\\boxed{...}`, or None if a brace is unbalanced.

    Nested braces are matched, so `\\boxed{\\frac{3}{4}}` yields `\\frac{3}{4}`.
    """
    contents: list[str] = []
    start = text.find(BOXED + "{")
    while start != -1:
        cursor = start + len(BOXED) + 1
        depth = 1
        while cursor < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[cursor], 0)
            cursor += 1
        if depth:
            return None
        contents.append(text[start + len(BOXED) + 1 : cursor - 1])
        start = text.find(BOXED + "{", cursor)
    return contents


def without_answer_phrases(text: str) -> str:
    """Remove a leading `The answer is` or `La respuesta es` and a trailing `is the answer`.

    The trailing forms are `is the answer`, `is the final answer`, `is correct`,
    `is right`, `es la respuesta` and `es correcto`; `18 is not the answer`
    keeps its words and is refused as a verdict.
    """
    return TRAILING_ANSWER_PHRASE.sub("", ANSWER_PHRASE.sub("", text.strip())).strip()


def answer_block(response: str) -> str | Violation:
    """Return the raw content of the single, closed, final `<answer>` block."""
    if not response.strip():
        return Violation.EMPTY
    opens, closes = response.count(OPEN_TAG), response.count(CLOSE_TAG)
    if opens == 0:
        return Violation.NO_ANSWER_BLOCK
    if opens > closes:
        return Violation.UNTERMINATED
    if opens > 1 or closes > 1:
        return Violation.MULTIPLE_BLOCKS
    inside, _, after = response.partition(OPEN_TAG)[2].partition(CLOSE_TAG)
    if after.strip():
        return Violation.TEXT_AFTER_ANSWER
    return inside.strip()


def unwrap_answer(content: str, spec: AnswerSpec) -> str | Violation:
    """Strip an answer phrase, a single `\\boxed{}` and hedge words; return the one value."""
    content = without_answer_phrases(content)
    boxed = boxed_contents(content)
    if boxed is None:
        return Violation.MALFORMED_BOXED
    if len(boxed) > 1:
        return Violation.MULTIPLE_BOXED
    if boxed:
        content = boxed[0].strip()
    candidates = answer_candidates(content, spec)
    if not candidates:
        return Violation.EMPTY_ANSWER
    if len(candidates) > 1:
        return Violation.MULTIPLE_VALUES
    if not states_a_value(candidates[0], spec):
        return Violation.NOT_A_VALUE
    return candidates[0]


def commit_answer(response: str, spec: AnswerSpec) -> Committed | Violation:
    """Apply the answer contract to a full model response.

    Parameters
    ----------
    response
        The full model output.
    spec
        The task's number convention and declared answer type; only a `LIST`
        answer may contain commas, and Spanish separators count only under
        the Spanish convention.

    Returns
    -------
    Committed or Violation
        The committed answer text, or the first rule the response breaks.
    """
    content = answer_block(response)
    if isinstance(content, Violation):
        return content
    unwrapped = unwrap_answer(content, spec)
    if isinstance(unwrapped, Violation):
        return unwrapped
    return Committed(unwrapped)
