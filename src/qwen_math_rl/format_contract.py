"""The answer contract, which gives the format score of a response.

A response complies when it contains exactly one closed `<answer>...</answer>`
block, nothing but whitespace follows it, and the block holds one answer that
the answer grammar derives (see `answer_grammar`). The whole answer may be
wrapped in a single `\\boxed{...}`, optionally followed by one full stop; a
box with anything else beside it is outside the grammar. Anything else is a
`Violation`. The contract says nothing about whether the value is right;
`answer_rewards.PolicyVerifier` compares the committed answer with the gold.
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from qwen_math_rl.answer_grammar import GrammaticalAnswer, parse_answer
from qwen_math_rl.numerals import normalise_spacing
from qwen_math_rl.tasks import AnswerSpec

OPEN_TAG: Final = "<answer>"
CLOSE_TAG: Final = "</answer>"
BOXED: Final = "\\boxed"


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
    UNGRAMMATICAL = "answer outside the answer grammar"


@dataclass(frozen=True)
class Committed:
    """The one answer a response commits to, as the grammar parsed it."""

    answer: GrammaticalAnswer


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


def unboxed(content: str) -> str | Violation:
    """The content of a `\\boxed{}` that spans the whole answer, or the answer itself.

    A full stop after the box moves inside it (`\\boxed{18}.` reads as `18.`),
    so the grammar sees at most the one final stop it allows.
    """
    boxed = boxed_contents(content)
    if boxed is None:
        return Violation.MALFORMED_BOXED
    if len(boxed) > 1:
        return Violation.MULTIPLE_BOXED
    if not boxed:
        return content
    whole = f"{BOXED}{{{boxed[0]}}}"
    if content not in (whole, f"{whole}."):
        return Violation.UNGRAMMATICAL
    return boxed[0].strip() + content.removeprefix(whole)


def unwrap_answer(content: str, spec: AnswerSpec) -> GrammaticalAnswer | Violation:
    """Unwrap a single whole-answer `\\boxed{}` and parse the rest with the answer grammar."""
    if "\n" in content.strip():
        return Violation.UNGRAMMATICAL
    inner = unboxed(normalise_spacing(content))
    if isinstance(inner, Violation):
        return inner
    if not inner:
        return Violation.EMPTY_ANSWER
    parsed = parse_answer(inner, spec)
    return Violation.UNGRAMMATICAL if parsed is None else parsed


def commit_answer(response: str, spec: AnswerSpec) -> Committed | Violation:
    """Apply the answer contract to a full model response.

    Parameters
    ----------
    response
        The full model output.
    spec
        The task's number convention and declared answer type; only a `LIST`
        answer may hold several values.

    Returns
    -------
    Committed or Violation
        The parsed answer, or the first rule the response breaks.
    """
    content = answer_block(response)
    if isinstance(content, Violation):
        return content
    unwrapped = unwrap_answer(content, spec)
    if isinstance(unwrapped, Violation):
        return unwrapped
    return Committed(unwrapped)
