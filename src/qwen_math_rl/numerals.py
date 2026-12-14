"""Plain-number parsing under English and Spanish writing conventions.

English writes `1,234.5` (comma groups thousands, point marks decimals). Spanish
as written in Spain writes `1.234,5`, and the word `mil` multiplies by 1000.
Both accept groups separated by an ASCII space, a no-break space (U+00A0), a
narrow no-break space (U+202F) or a thin space (U+2009). Some strings are valid
under both conventions with different values (`1.000`, `1,500`), so a string is
always read under exactly one convention, chosen by the caller from the task.

Up to three trailing words are read as a unit (`18 apples`, `18 km per hour`)
unless one of them could change the value or deny it: a number or scale word
(`nineteen`, `thousand`, `dozen`, `half`, `millones`, `medio`, `pico`), an
operator or connective (`and`, `minus`, `y`, `menos`) or a verdict (`not`,
`wrong`, `incorrecto`). Such an answer is not a plain number, so `18 thousand`
is never read as 18.
"""

import re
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
PERCENT_SUFFIX: Final = re.compile(
    r"(?:\s*(?:\\%|%)|\s+(?:per\s*cent|por\s+ciento))$", re.IGNORECASE
)
ASSIGNMENT_PREFIX: Final = re.compile(r"^[A-Za-z]\s*=\s*")
SPANISH_THOUSANDS_WORD: Final = re.compile(r"\s+mil$", re.IGNORECASE)
TRAILING_UNIT_WORDS: Final = re.compile(r"(?:\s+[A-Za-z]+){1,3}$")
VALUE_CHANGING_WORD: Final = re.compile(
    r"zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\w+teen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundreds?|thousands?|"
    r"\w+illions?|dozens?|half|halves|quarters?|thirds?|point|"
    r"and|or|plus|minus|times|over|squared|cubed|not|no|wrong|incorrect|false|is|"
    r"cero|uno|una|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|once|doce|trece|"
    r"catorce|quince|dieci\w+|veint\w+|treinta|cuarenta|cincuenta|sesenta|setenta|"
    r"ochenta|noventa|cien|cientos?|\w+cientos|\w+cientas|\w+illones|millardos?|"
    r"docenas?|medio|media|cuartos?|tercios?|pico|coma|y|o|u|e|mas|menos|"
    r"incorrect[oa]|mal|fals[oa]|es",
    re.IGNORECASE,
)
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
    units = TRAILING_UNIT_WORDS.search(text)
    if units is None or any(map(VALUE_CHANGING_WORD.fullmatch, units[0].split())):
        return None
    return read_number(text[: units.start()], convention)


def parse_plain_number(text: str, convention: NumberConvention) -> Decimal | None:
    """Return the value of a plain written number, or None.

    Parameters
    ----------
    text
        An answer such as `1,800`, `$18.00`, `15 %`, `x = 3`, `2,5 mil` or `18 apples`.
    convention
        The only convention the text is read under. There is no fallback:
        `1,800` is 1800 under English and 1.8 under Spanish.

    Returns
    -------
    Decimal or None
        None when the text is not exactly one number under `convention`.
    """
    return read_with_convention(strip_decorations(normalise_number_text(text)), convention)


def looks_like_number(text: str) -> bool:
    """True when the decorated-free text holds only digits, separators and spaces."""
    return NUMBER_LIKE.fullmatch(strip_decorations(normalise_number_text(text))) is not None
