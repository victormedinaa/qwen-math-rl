"""Lenient extraction of the stated answer, for the evaluation diagnostic only.

The diagnostic (`lenient_diagnostic`) asks whether the value a response states
is right, whatever its form; no reward uses it. The answer is read from, in
order of preference:

1. every `<answer>` block, closed or cut off (`<answer>18`, `<answer>18</ans`);
2. otherwise every `\\boxed{...}`;
3. otherwise the whole response, once a closed `<reasoning>` block is removed,
   provided no other tag is left (`18`, `The answer is 18.`).

Free reasoning text is never searched for a number, so `The total is 18` inside
an unfinished `<reasoning>` block states no answer. Each source is split into
candidate values as in `answer_candidates`; repeated identical candidates count
once.
"""

import re
from typing import Final

from qwen_math_rl.answer_candidates import answer_candidates
from qwen_math_rl.format_contract import CLOSE_TAG, OPEN_TAG, boxed_contents
from qwen_math_rl.tasks import AnswerSpec

PARTIAL_CLOSING_TAG: Final = re.compile(r"\s*</?[A-Za-z]*$")
REASONING_BLOCK: Final = re.compile(r"<reasoning>.*?</reasoning>", re.DOTALL)
TAG: Final = re.compile(r"</?[A-Za-z]+>?")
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


def without_answer_phrases(text: str) -> str:
    """Remove a leading `The answer is` or `La respuesta es` and a trailing `is the answer`.

    The trailing forms are `is the answer`, `is the final answer`, `is correct`,
    `is right`, `es la respuesta` and `es correcto`; `18 is not the answer`
    keeps its words and is refused as a verdict.
    """
    return TRAILING_ANSWER_PHRASE.sub("", ANSWER_PHRASE.sub("", text.strip())).strip()


def answer_block_texts(response: str) -> list[str]:
    """The content of every `<answer>` block, with a cut-off closing tag removed."""
    segments = response.split(OPEN_TAG)[1:]
    return [PARTIAL_CLOSING_TAG.sub("", segment.split(CLOSE_TAG, 1)[0]) for segment in segments]


def answer_sources(response: str) -> list[str]:
    """The texts the answer is read from, by the order of preference in the module docstring."""
    if OPEN_TAG in response:
        return answer_block_texts(response)
    boxed = boxed_contents(response)
    if boxed:
        return boxed
    bare = REASONING_BLOCK.sub("", response)
    return [] if TAG.search(bare) else [bare]


def source_candidates(source: str, spec: AnswerSpec) -> list[str]:
    """Candidates of one source after removing an answer phrase and unwrapping `\\boxed{}`."""
    text = without_answer_phrases(source)
    boxed = boxed_contents(text)
    if boxed is None:
        return []
    parts = boxed or [text]
    return [candidate for part in parts for candidate in answer_candidates(part, spec)]


def lenient_candidates(response: str, spec: AnswerSpec) -> list[str]:
    """Distinct candidate values the response states, in order of appearance."""
    found = [c for source in answer_sources(response) for c in source_candidates(source, spec)]
    return list(dict.fromkeys(found))
