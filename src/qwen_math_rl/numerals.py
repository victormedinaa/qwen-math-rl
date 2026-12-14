"""Strict number reading under English and Spanish writing conventions.

English writes `1,234.5` (comma groups thousands, point marks decimals). Spanish
as written in Spain writes `1.234,5`. Both accept groups separated by an ASCII
space, a no-break space (U+00A0), a narrow no-break space (U+202F) or a thin
space (U+2009), and a leading decimal separator (`.5`, `,5`). Some strings are
valid under both conventions with different values (`1.000`, `1,500`), so a
string is always read under exactly one convention, chosen by the caller from
the task. Nothing but the number is accepted here: no unit, no word, no
currency sign. Digits are the ASCII digits 0 to 9 only; superscript, subscript,
circled and fullwidth digits (`²`, `₂`, `①`, U+FF11) are not digits here.
"""

import re
from decimal import Decimal
from enum import StrEnum
from typing import Final


class NumberConvention(StrEnum):
    """How a written number groups thousands and marks decimals."""

    EN = "en"
    ES = "es"


GROUP_SPACES: Final = ("\u00a0", "\u202f", "\u2009")
LATEX_SPACES: Final = re.compile(r"\\[,;: ]|~")
MATH_DELIMITERS: Final = re.compile(r"^\$(.*)\$$|^\\\((.*)\\\)$", re.DOTALL)
MINUS_SIGN: Final = "\u2212"
SEPARATORS: Final = {NumberConvention.EN: (",", "."), NumberConvention.ES: (".", ",")}


def number_pattern(convention: NumberConvention) -> str:
    """The regular expression of one signed number under `convention`, without anchors.

    Named groups: `sign`, `integer` and `fraction`, or `sign` and `leading`
    when the number starts with the decimal separator. Grouped integers are
    tried first, so a prefix match takes `1 000` whole rather than `1`.
    """
    group, decimal = (re.escape(mark) for mark in SEPARATORS[convention])
    integer = rf"[1-9][0-9]{{0,2}}(?:{group}[0-9]{{3}})+|[1-9][0-9]{{0,2}}(?: [0-9]{{3}})+|[0-9]+"
    return (
        rf"(?P<sign>[+\-{MINUS_SIGN}]?)"
        rf"(?:(?P<integer>{integer})(?:{decimal}(?P<fraction>[0-9]+))?|{decimal}(?P<leading>[0-9]+))"
    )


NUMBERS: Final = {
    convention: re.compile(number_pattern(convention)) for convention in NumberConvention
}


def normalise_spacing(text: str) -> str:
    """Remove math delimiters and LaTeX spacing, and map every group space to an ASCII space.

    `1\\,000`, `1{,}5` and `$18$` become `1 000`, `1,5` and `18`; runs of
    whitespace are collapsed.
    """
    text = text.strip().replace("{,}", ",").replace("\\!", "")
    delimited = MATH_DELIMITERS.match(text)
    if delimited:
        text = next(group for group in delimited.groups() if group is not None)
    text = LATEX_SPACES.sub(" ", text)
    for space in GROUP_SPACES:
        text = text.replace(space, " ")
    return " ".join(text.split())


def number_value(match: re.Match[str]) -> Decimal:
    """The value of a match of `NUMBERS`."""
    sign = "-" if match["sign"] in ("-", MINUS_SIGN) else ""
    integer = re.sub(r"[ ,.]", "", match["integer"] or "0")
    fraction = match["fraction"] or match["leading"] or "0"
    return Decimal(f"{sign}{integer}.{fraction}")


def read_number(text: str, convention: NumberConvention) -> Decimal | None:
    """Read `text` as exactly one number under `convention`, or return None."""
    match = NUMBERS[convention].fullmatch(text.strip())
    return None if match is None else number_value(match)
