"""Lenient extraction of the stated answer, for the correctness score.

The correctness score asks whether the value a response states is right,
whatever the answer contract says about its form. The answer is read from, in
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
from qwen_math_rl.format_contract import ANSWER_PHRASE, CLOSE_TAG, OPEN_TAG, boxed_contents
from qwen_math_rl.tasks import AnswerType

PARTIAL_CLOSING_TAG: Final = re.compile(r"\s*</?[A-Za-z]*$")
REASONING_BLOCK: Final = re.compile(r"<reasoning>.*?</reasoning>", re.DOTALL)
TAG: Final = re.compile(r"</?[A-Za-z]+>?")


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


def source_candidates(source: str, answer_type: AnswerType) -> list[str]:
    """Candidates of one source after removing an answer phrase and unwrapping `\\boxed{}`."""
    text = ANSWER_PHRASE.sub("", source.strip())
    boxed = boxed_contents(text)
    if boxed is None:
        return []
    parts = boxed or [text]
    return [candidate for part in parts for candidate in answer_candidates(part, answer_type)]


def lenient_candidates(response: str, answer_type: AnswerType) -> list[str]:
    """Distinct candidate values the response states, in order of appearance."""
    found = [
        c for source in answer_sources(response) for c in source_candidates(source, answer_type)
    ]
    return list(dict.fromkeys(found))
