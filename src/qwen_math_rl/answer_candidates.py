"""How many candidate values an answer states, with hedge words ignored.

An answer is wrong only when it states more than one candidate value: `841 or
840`, `840 (maybe 841)`, `17, 18`. Hedge and qualifier words alone (`probably 840`,
`I think 840, but I am not sure`, `18?`, `\\approx 18`, `exactly 18`) are
removed and do not change a single unambiguous answer.

A piece introduced by `or`, `;`, a line break or a hedged parenthetical is a
candidate whether or not it holds a digit: `18 or nineteen`, `18 (maybe
nineteen)` and `18 or not` state two candidates. A piece introduced by a comma
or `and` is a candidate only when it states or denies a value (a digit, a LaTeX
command, a number word or a verdict such as `not`), so `18, in total`, `18, I'm
fairly confident` and `18 minutes and seconds` state one value while
`18, maybe nineteen` and `841 and 840` state two. A piece made entirely of
filler words (`but I am`, `final answer`, `en total`) adds none, and a
parenthetical of filler words (`18 (final answer)`) is removed. `and a half`
and `y medio` are part of the number, not a second piece.

Alternatives are separated by `or`, `and`, `;`, a line break, a parenthesis
that opens with a hedge word, and a comma followed by whitespace outside any
brackets. The comma and `and` separate candidates unless the task data declares
the answer a list (`AnswerType.LIST`); the gold string is never inspected, so
`-2, 3` is one answer only to a problem declared as a list.

Under the Spanish convention the Spanish words also count: `o` (or `ó`) always
separates, `y` separates like `and`, and `entre X y Y` is a range that states
two candidates, X and Y, whatever the answer type. The words match only as
whole tokens, case-insensitively, so the `y` in `yogures` or `hoy` and a `y`
with nothing after it (`1.000 y`) add no candidate. Spanish hedge phrases
(`probablemente`, `más o menos`, `unos`) are removed before splitting, so the
`o` in `más o menos` is not a separator. Under the English convention only the
English vocabulary applies.
"""

import re
from typing import Final

from qwen_math_rl.lenient_numerals import has_value_word
from qwen_math_rl.numerals import NumberConvention
from qwen_math_rl.tasks import AnswerSpec, AnswerType

HEDGE_PHRASES: Final = re.compile(
    r"\b(?:i\s+(?:think|guess|believe)|maybe|probably|perhaps|possibly|likely|approximately|"
    r"about|around|roughly|exactly|(?:might|could)\s+be|not\s+sure|unsure)\b|\?|≈|\\approx",
    re.IGNORECASE,
)
SPANISH_HEDGE_PHRASES: Final = re.compile(
    r"(?<!\w)(?:creo\s+que|probablemente|quizás?|tal\s+vez|posiblemente|aproximadamente|exactamente|"
    r"alrededor\s+de|cerca\s+de|unos|unas|más\s+o\s+menos|no\s+estoy\s+segur[oa])(?!\w)|¿",
    re.IGNORECASE,
)
HEDGED_PARENTHETICAL: Final = re.compile(
    r"\(\s*((?:maybe|perhaps|possibly|probably|or)\b[^()]*)\)", re.IGNORECASE
)
SPANISH_HEDGED_PARENTHETICAL: Final = re.compile(
    r"\(\s*((?:quizás?|tal\s+vez|probablemente|posiblemente|[oó])(?!\w)[^()]*)\)", re.IGNORECASE
)
SPANISH_RANGE: Final = re.compile(r"(?<!\w)entre\s+(.+?)\s+y\s+(.+)", re.IGNORECASE)
ALWAYS_SEPARATES: Final = {
    NumberConvention.EN: re.compile(r"\s+or\s+|;|\n", re.IGNORECASE),
    NumberConvention.ES: re.compile(r"\s+or\s+|(?<!\S)[oó](?!\S)|;|\n", re.IGNORECASE),
}
AND_SEPARATES: Final = {
    NumberConvention.EN: re.compile(r"\s+and\s+(?!a\s+half\b)", re.IGNORECASE),
    NumberConvention.ES: re.compile(
        r"\s+and\s+(?!a\s+half\b)|(?<!\S)y(?!\S)(?!\s+medi[oa]\b)", re.IGNORECASE
    ),
}
VALUE_MARK: Final = re.compile(r"\d|\\[A-Za-z]+")
OPENING: Final = "([{"
CLOSING: Final = ")]}"
TOP_LEVEL_COMMA_LOOKAHEAD: Final = re.compile(r",\s")
FILLER_WORD: Final = re.compile(
    r"but|though|although|however|i|i'm|am|it|is|so|well|which|that|the|in|total|all|"
    r"altogether|final|answer|fairly|very|quite|pretty|confident|certain|sure|"
    r"pero|aunque|sin|embargo|es|en|la|respuesta|bastante|segur[oa]",
    re.IGNORECASE,
)
PARENTHETICAL: Final = re.compile(r"\(([^()]*)\)")


def split_top_level_commas(text: str) -> list[str]:
    """Split at every `, ` that is outside parentheses, brackets and braces."""
    pieces, depth, start = [], 0, 0
    for index, char in enumerate(text):
        depth += (char in OPENING) - (char in CLOSING)
        if depth == 0 and TOP_LEVEL_COMMA_LOOKAHEAD.match(text, index):
            pieces.append(text[start:index])
            start = index + 1
    return [*pieces, text[start:]]


def without_hedges(piece: str) -> str:
    """Remove hedge words, then surrounding spaces and commas."""
    return " ".join(HEDGE_PHRASES.sub(" ", piece).split()).strip(" ,")


def spanish_alternatives_marked(text: str) -> str:
    """Remove Spanish hedges and put a line break between the two ends of a range or aside."""
    text = SPANISH_HEDGED_PARENTHETICAL.sub(r"\n\1", text)
    text = SPANISH_HEDGE_PHRASES.sub(" ", text)
    return SPANISH_RANGE.sub(r"\1\n\2", text)


def is_filler(piece: str) -> bool:
    """True when every word of `piece` is a filler word such as `but`, `I`, `am` or `pero`."""
    return all(FILLER_WORD.fullmatch(word) for word in piece.split())


def without_filler_parentheticals(text: str) -> str:
    """Remove every parenthetical made only of filler words, such as `(final answer)`."""
    return PARENTHETICAL.sub(lambda match: " " if is_filler(match[1]) else match[0], text)


def mentions_a_value(piece: str) -> bool:
    """True when `piece` has a digit, a LaTeX command, a number word or a verdict."""
    return VALUE_MARK.search(piece) is not None or has_value_word(piece)


def joined_pieces(piece: str, spec: AnswerSpec) -> list[str]:
    """Split one alternative at `and` and top-level commas, dropping pure commentary.

    Parts that mention a value once hedges are removed stay; when none does,
    every part stays, so a wordy answer such as `N/A` is still seen.
    """
    parts = [
        comma_part
        for and_part in AND_SEPARATES[spec.locale].split(piece)
        for comma_part in split_top_level_commas(and_part)
    ]
    valued = [part for part in parts if mentions_a_value(without_hedges(part))]
    return valued or parts


def split_alternatives(text: str, spec: AnswerSpec) -> list[str]:
    """Split `text` wherever it introduces another candidate value."""
    text = HEDGED_PARENTHETICAL.sub(r"\n\1", without_filler_parentheticals(text))
    if spec.locale is NumberConvention.ES:
        text = spanish_alternatives_marked(text)
    pieces = ALWAYS_SEPARATES[spec.locale].split(text)
    if spec.answer_type is AnswerType.LIST:
        return pieces
    return [part for piece in pieces for part in joined_pieces(piece, spec)]


def answer_candidates(text: str, spec: AnswerSpec) -> list[str]:
    """Return the candidate values `text` states, hedge words and filler removed.

    Every non-empty piece that is not pure filler is a candidate, including a
    wordy one (`N/A`, `nineteen`), so an alternative without a digit is never
    dropped.
    """
    pieces = map(without_hedges, split_alternatives(text, spec))
    return [piece for piece in pieces if piece and not is_filler(piece)]
