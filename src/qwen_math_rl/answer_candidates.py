"""How many candidate values an answer states, with hedge words ignored.

An answer is wrong only when it states more than one candidate value: `841 or
840`, `840 (maybe 841)`, `17, 18`. Hedge words alone (`probably 840`, `I think
840, but I am not sure`, `18?`, `\\approx 18`) are removed and do not change a
single unambiguous answer.

Alternatives are separated by `or`, `and`, `;`, a line break, a parenthesis
that opens with a hedge word, and a comma followed by whitespace outside any
brackets. The comma and `and` separate candidates only when the gold is a
single value; a gold such as `-2, 3` is a list, and `3, -2` is then one answer.
The vocabulary is English.
"""

import re
from enum import StrEnum
from typing import Final

HEDGE_PHRASES: Final = re.compile(
    r"\b(?:i\s+(?:think|guess|believe)|maybe|probably|perhaps|possibly|likely|approximately|"
    r"about|around|roughly|(?:might|could)\s+be|not\s+sure|unsure)\b|\?|≈|\\approx",
    re.IGNORECASE,
)
HEDGED_PARENTHETICAL: Final = re.compile(
    r"\(\s*((?:maybe|perhaps|possibly|probably|or)\b[^()]*)\)", re.IGNORECASE
)
ALWAYS_SEPARATES: Final = re.compile(r"\s+or\s+|;|\n", re.IGNORECASE)
AND_SEPARATES: Final = re.compile(r"\s+and\s+", re.IGNORECASE)
VALUE_MARK: Final = re.compile(r"\d|\\[A-Za-z]+")
OPENING: Final = "([{"
CLOSING: Final = ")]}"
TOP_LEVEL_COMMA_LOOKAHEAD: Final = re.compile(r",\s")


class AnswerShape(StrEnum):
    """Whether the gold is one value or a comma-separated list of values."""

    SINGLE = "single"
    LIST = "list"


def split_top_level_commas(text: str) -> list[str]:
    """Split at every `, ` that is outside parentheses, brackets and braces."""
    pieces, depth, start = [], 0, 0
    for index, char in enumerate(text):
        depth += (char in OPENING) - (char in CLOSING)
        if depth == 0 and TOP_LEVEL_COMMA_LOOKAHEAD.match(text, index):
            pieces.append(text[start:index])
            start = index + 1
    return [*pieces, text[start:]]


def answer_shape(gold: str) -> AnswerShape:
    """`LIST` when the gold has a comma followed by whitespace outside brackets."""
    return AnswerShape.LIST if len(split_top_level_commas(gold)) > 1 else AnswerShape.SINGLE


def without_hedges(piece: str) -> str:
    """Remove hedge words, then surrounding spaces and commas."""
    return " ".join(HEDGE_PHRASES.sub(" ", piece).split()).strip(" ,")


def split_alternatives(text: str, shape: AnswerShape) -> list[str]:
    """Split `text` wherever it introduces another candidate value."""
    pieces = ALWAYS_SEPARATES.split(HEDGED_PARENTHETICAL.sub(r"\n\1", text))
    if shape is AnswerShape.SINGLE:
        pieces = [part for piece in pieces for part in AND_SEPARATES.split(piece)]
        pieces = [part for piece in pieces for part in split_top_level_commas(piece)]
    return pieces


def answer_candidates(text: str, shape: AnswerShape) -> list[str]:
    """Return the candidate values `text` states, hedge words removed.

    Pieces holding a digit or a LaTeX command are candidates. When no piece
    holds one (`N/A`, `eighteen`), the first non-empty piece is the only
    candidate, so a wordy answer still counts as one answer.
    """
    pieces = [piece for piece in map(without_hedges, split_alternatives(text, shape)) if piece]
    valued = [piece for piece in pieces if VALUE_MARK.search(piece)]
    return valued or pieces[:1]
