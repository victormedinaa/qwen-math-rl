"""Plain-number parsing under English and Spanish writing conventions.

English writes `1,234.5` (comma groups thousands, point marks decimals). Spanish
as written in Spain writes `1.234,5`, and the word `mil` multiplies by 1000.
Both accept groups separated by an ASCII space, a no-break space (U+00A0), a
narrow no-break space (U+202F) or a thin space (U+2009). Some strings are valid
under both conventions with different values (`1.000`, `1,500`); the order of
the conventions passed to `parse_plain_number` decides which reading wins.
"""

import re
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Final


class NumberConvention(StrEnum):
    """How a written number groups thousands and marks decimals."""

    EN = "en"
    ES = "es"


THOUSAND: Final = Decimal(1000)
GROUP_SPACES: Final = ("\u00a0", "\u202f", "\u2009")
LATEX_SPACES: Final = re.compile(r"\\[,;: ]|~")
LATEX_TEXT: Final = re.compile(r"\\(?:text|mathrm|textrm|mbox)\s*\{([^{}]*)\}")
MATH_DELIMITERS: Final = re.compile(r"^\$(.*)\$$|^\\\((.*)\\\)$", re.DOTALL)
CURRENCY_PREFIX: Final = re.compile(r"^(?:\\\$|\$|€|£)\s*")
CURRENCY_SUFFIX: Final = re.compile(r"\s*(?:€|\\\$|\$)$")
PERCENT_SUFFIX: Final = re.compile(r"\s*(?:\\%|%)$")
ASSIGNMENT_PREFIX: Final = re.compile(r"^[A-Za-z]\s*=\s*")
SPANISH_THOUSANDS_WORD: Final = re.compile(r"\s+mil$", re.IGNORECASE)
TRAILING_UNIT_WORDS: Final = re.compile(r"(?:\s+[A-Za-z]+){1,3}$")
NUMBER_LIKE: Final = re.compile(r"^[+-]?[\d.,\s]*\d[\d.,\s]*$")
GRAMMARS: Final = {
    NumberConvention.EN: re.compile(
        r"^(?P<sign>[+-]?)(?P<integer>\d+|[1-9]\d{0,2}(?:,\d{3})+|[1-9]\d{0,2}(?: \d{3})+)"
        r"(?:\.(?P<fraction>\d+))?$"
    ),
    NumberConvention.ES: re.compile(
        r"^(?P<sign>[+-]?)(?P<integer>\d+|[1-9]\d{0,2}(?:\.\d{3})+|[1-9]\d{0,2}(?: \d{3})+)"
        r"(?:,(?P<fraction>\d+))?$"
    ),
}


def normalise_number_text(text: str) -> str:
    """Remove LaTeX spacing, `\\text{}` wrappers, math delimiters and exotic spaces.

    `1\\,000`, `1{,}5` and `$18$` become `1 000`, `1,5` and `18`. Every group
    space is mapped to an ASCII space and runs of whitespace are collapsed.
    """
    text = text.strip().replace("{,}", ",").replace("\\!", "")
    delimited = MATH_DELIMITERS.match(text)
    if delimited:
        text = next(group for group in delimited.groups() if group is not None)
    text = LATEX_TEXT.sub(r" \1", LATEX_SPACES.sub(" ", text))
    for space in GROUP_SPACES:
        text = text.replace(space, " ")
    return " ".join(text.split())


def strip_decorations(text: str) -> str:
    """Remove an assignment prefix, currency, percent sign and one final full stop."""
    text = ASSIGNMENT_PREFIX.sub("", text).removesuffix(".").strip()
    text = CURRENCY_SUFFIX.sub("", CURRENCY_PREFIX.sub("", text))
    return PERCENT_SUFFIX.sub("", text).strip()


def read_number(text: str, convention: NumberConvention) -> Decimal | None:
    """Read `text` as one number under `convention`, or return None if it is not one."""
    match = GRAMMARS[convention].fullmatch(text)
    if match is None:
        return None
    integer = re.sub(r"[ ,.]", "", match["integer"])
    fraction = match["fraction"] or "0"
    try:
        return Decimal(f"{match['sign']}{integer}.{fraction}")
    except InvalidOperation:
        return None


def read_with_convention(text: str, convention: NumberConvention) -> Decimal | None:
    """Apply the Spanish `mil` multiplier and unit stripping, then the grammar."""
    if convention is NumberConvention.ES and SPANISH_THOUSANDS_WORD.search(text):
        base = read_number(SPANISH_THOUSANDS_WORD.sub("", text), convention)
        return None if base is None else base * THOUSAND
    direct = read_number(text, convention)
    if direct is not None:
        return direct
    without_units = TRAILING_UNIT_WORDS.sub("", text)
    if without_units == text:
        return None
    return read_number(without_units, convention)


def parse_plain_number(text: str, conventions: Sequence[NumberConvention]) -> Decimal | None:
    """Return the value of a plain written number, or None.

    Parameters
    ----------
    text
        An answer such as `1,800`, `$18.00`, `15 %`, `x = 3`, `2,5 mil` or `18 apples`.
    conventions
        Tried in order; the first that reads the whole string decides the value.

    Returns
    -------
    Decimal or None
        None when no convention reads the text as exactly one number.
    """
    cleaned = strip_decorations(normalise_number_text(text))
    for convention in conventions:
        value = read_with_convention(cleaned, convention)
        if value is not None:
            return value
    return None


def looks_like_number(text: str) -> bool:
    """True when the decorated-free text holds only digits, separators and spaces."""
    return NUMBER_LIKE.fullmatch(strip_decorations(normalise_number_text(text))) is not None
