"""Plain-number parsing under English and Spanish writing conventions.

English writes `1,234.5` (comma groups thousands, point marks decimals). Spanish
as written in Spain writes `1.234,5`. Both accept groups separated by an ASCII
space, a no-break space (U+00A0), a narrow no-break space (U+202F) or a thin
space (U+2009). Some strings are valid under both conventions with different
values (`1.000`, `1,500`), so a string is always read under exactly one
convention, chosen by the caller from the task.

Words after the number are read in three steps. A first scale word of the
convention's language multiplies (`18 thousand` in English, `2,5 mil` and
`3 millones` in Spanish) and a first `and a half` or `y medio` adds one half,
so `18 thousand` is 18000, never 18; a scale word of the other language is
refused. Then up to three words
are read as a unit (`18 apples`, `18 años`, `18 one-way tickets`, `18 times as
many`) unless one of them could change the value or deny it:

- a number, fraction or scale word anywhere (`nineteen`, `half`, `pico`,
  `bn`, `grand`, `decenas`);
- a verdict anywhere (`not`, `wrong`, `incorrecto`);
- a counting noun as the last word (`18 dozen`, but `18 dozen eggs` is a
  unit);
- an operator or connective followed by another word, unless that word starts
  a comparison (`18 minus one` is refused, `18 times`, `18 times as many` and
  `18 veces más` are units).

Plural fractions (`quarters`, `cuartos`, `thirds`, `tercios`, `halves`) count
objects and are units. A closing summary phrase (`in total`, `en total`,
`de media`, `on average`) is removed first.
"""

import re
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Final


class NumberConvention(StrEnum):
    """How a written number groups thousands and marks decimals."""

    EN = "en"
    ES = "es"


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
WORD: Final = r"[^\W\d_]+(?:-[^\W\d_]+)*"
TRAILING_WORDS: Final = re.compile(rf"(?:\s+{WORD})+$")
MAX_UNIT_WORDS: Final = 3
HALF: Final = Decimal("0.5")
SUMMARY_PHRASE: Final = re.compile(
    r"\s+(?:in\s+total|in\s+all|altogether|on\s+average|en\s+total|de\s+media|en\s+promedio)$",
    re.IGNORECASE,
)
MULTIPLIERS: Final = {
    NumberConvention.EN: {
        "hundred": Decimal(100),
        "thousand": Decimal(1000),
        "million": Decimal(10**6),
        "billion": Decimal(10**9),
    },
    NumberConvention.ES: {
        "mil": Decimal(1000),
        "millón": Decimal(10**6),
        "millon": Decimal(10**6),
        "millones": Decimal(10**6),
    },
}
HALF_PHRASES: Final = (("and", "a", "half"), ("y", "medio"), ("y", "media"))
NUMBER_WORD: Final = re.compile(
    r"zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\w+teen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    r"(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)-\w+|"
    r"hundreds?|thousands?|\w+illions?|half|quarter|third|"
    r"cero|uno|una|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|once|doce|trece|"
    r"catorce|quince|dieci\w+|veint\w+|treinta|cuarenta|cincuenta|sesenta|setenta|"
    r"ochenta|noventa|cien|cientos?|\w+cientos|\w+cientas|mil|millón|millon|\w+illones|"
    r"millardos?|medio|media|cuarto|tercio|pico|"
    r"bn|k|grand|lakhs?|crores?|decenas?|centenar(?:es)?|millar(?:es)?",
    re.IGNORECASE,
)
VERDICT_WORD: Final = re.compile(
    r"not|no|wrong|incorrect|false|incorrect[oa]|mal|fals[oa]", re.IGNORECASE
)
COUNTING_NOUN: Final = re.compile(r"dozens?|docenas?|score|gross", re.IGNORECASE)
OPERATOR_WORD: Final = re.compile(
    r"and|or|plus|minus|times|over|point|is|y|o|u|e|mas|más|menos|coma|veces|es",
    re.IGNORECASE,
)
COMPARISON_START: Final = re.compile(
    r"as|more|fewer|less|larger|bigger|smaller|greater|longer|higher|mas|más|menos|mayor|menor",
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


def changes_the_value(words: list[str], index: int) -> bool:
    """True when `words[index]` could change or deny the number the words follow."""
    word, following = words[index], words[index + 1 :]
    if NUMBER_WORD.fullmatch(word) or VERDICT_WORD.fullmatch(word):
        return True
    if COUNTING_NOUN.fullmatch(word):
        return not following
    if OPERATOR_WORD.fullmatch(word):
        return bool(following) and COMPARISON_START.fullmatch(following[0]) is None
    return False


def has_value_word(text: str) -> bool:
    """True when `text` holds a number, fraction, scale or verdict word."""
    words = text.split()
    return any(NUMBER_WORD.fullmatch(w) or VERDICT_WORD.fullmatch(w) for w in words)


def scaled(
    number: Decimal, words: list[str], convention: NumberConvention
) -> tuple[Decimal, list[str]]:
    """Apply a leading scale word or half phrase; return the value and the words left."""
    lowered = [word.lower() for word in words]
    multipliers = MULTIPLIERS[convention]
    if lowered and lowered[0] in multipliers:
        return number * multipliers[lowered[0]], words[1:]
    for phrase in HALF_PHRASES:
        if tuple(lowered[: len(phrase)]) == phrase:
            return number + HALF.copy_sign(number), words[len(phrase) :]
    return number, words


def read_with_convention(text: str, convention: NumberConvention) -> Decimal | None:
    """Read the number, then a scale word or half phrase and unit words after it."""
    text = SUMMARY_PHRASE.sub("", text)
    direct = read_number(text, convention)
    if direct is not None:
        return direct
    tail = TRAILING_WORDS.search(text)
    number = None if tail is None else read_number(text[: tail.start()], convention)
    if tail is None or number is None:
        return None
    value, units = scaled(number, tail[0].split(), convention)
    if len(units) > MAX_UNIT_WORDS or any(changes_the_value(units, i) for i in range(len(units))):
        return None
    return value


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
