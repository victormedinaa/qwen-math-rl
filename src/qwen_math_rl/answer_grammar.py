"""The answer grammar: the only answers the shipped reward accepts inside `<answer>`.

The grammar is an allow-list. An answer that it does not derive is a format
violation and earns nothing, whatever words it holds: spelled-out numbers,
scale words of the other language, commentary, hedges, bounds (`at least`,
`como mínimo`), operator words, verdicts and placeholders are all outside it.
An answer is one line. It is first normalised by
`numerals.normalise_spacing` (math delimiters, LaTeX spacing and group
spaces), so a space below is one ASCII space.

::

    answer      := element                          answer type SCALAR or EXPRESSION
                 | element (", " element)*          answer type LIST only
    element     := quantity | fraction | latex | text
    quantity    := [currency] number [" " scale] [unit]
                                                    at most one of currency and unit
    number      := [sign] (integer [decimal digits] | decimal digits)
    integer     := digits | groups of three joined by the task's group mark or a space
    digits      := one or more of the ASCII digits 0 to 9
    sign        := "+" | "-" | U+2212
    fraction    := [sign] number "/" number
                 | [sign] ("\\frac" | "\\dfrac" | "\\tfrac") "{" number "}" "{" number "}"
    latex       := tokens: numbers, the symbols of NUMERIC_SYMBOLS and the commands of
                   NUMERIC_COMMANDS; under EXPRESSION also single-letter variables,
                   FORMULA_SYMBOLS, FORMULA_COMMANDS and commas inside brackets
    text        := "\\text{" word "}"                 EXPRESSION and LIST only
    scale       := a word of SCALE_WORDS for the task's convention
    unit        := " " a word of UNIT_WORDS for the task's convention
                 | [" "] a symbol of UNIT_SYMBOLS
    currency    := "$" | "\\$" | "€" | "£"

`decimal` and the group mark come from the task's number convention: `.` and
`,` in English, `,` and `.` in Spanish. A unit may be wrapped in `\\text{}`
(`18 \\text{ dollars}`). A `latex` answer under `SCALAR` has no variable. A
`text` word is one word of letters, or a letter in parentheses (`\\text{(C)}`),
and never a placeholder word (`PLACEHOLDER_WORDS`). Every bracket balances and
every `{}` group holds something.

A quantity's value is its number times the scale (`18 thousand` is 18000,
`2,5 mil` is 2500); the unit and the currency never change it, so `15 %` is
15. A fraction's value is exact. A `latex`, `text` or list answer has no
value here and is compared symbolically by the caller.
"""

import re
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from fractions import Fraction
from typing import Final

from qwen_math_rl.numerals import (
    NUMBERS,
    SEPARATORS,
    NumberConvention,
    normalise_spacing,
    number_value,
)
from qwen_math_rl.tasks import AnswerSpec, AnswerType

EN, ES = NumberConvention.EN, NumberConvention.ES


def word_set(words: str) -> frozenset[str]:
    """The whitespace-separated words of `words`."""
    return frozenset(words.split())


SHARED_UNIT_WORDS: Final = word_set("mm cm m km g kg mg l ml s min h km/h euro euros")
ENGLISH_UNIT_WORDS: Final = word_set(
    """
    dollar dollars cent cents pound pounds
    second seconds minute minutes hour hours day days week weeks month months year years
    inch inches foot feet yard yards mile miles meter meters metre metres
    kilometer kilometers kilometre kilometres centimeter centimeters centimetre centimetres
    gram grams kilogram kilograms lb lbs ounce ounces oz ton tons
    liter liters litre litres gallon gallons mph degree degrees percent
    """
)
SPANISH_UNIT_WORDS: Final = word_set(
    """
    dólar dólares céntimo céntimos peso pesos libra libras
    segundo segundos minuto minutos hora horas día días semana semanas mes meses año años
    milímetro milímetros centímetro centímetros metro metros kilómetro kilómetros
    pulgada pulgadas pie pies milla millas
    gramo gramos kilo kilos kilogramo kilogramos onza onzas tonelada toneladas
    litro litros mililitro mililitros galón galones grado grados
    """
)
UNIT_WORDS: Final[dict[NumberConvention, frozenset[str]]] = {
    EN: SHARED_UNIT_WORDS | ENGLISH_UNIT_WORDS | {"per cent"},
    ES: SHARED_UNIT_WORDS | SPANISH_UNIT_WORDS | {"por ciento"},
}
UNIT_SYMBOLS: Final = frozenset({"%", "\\%", "€", "$", "\\$", "£", "°"})
CURRENCY: Final = re.compile(r"(?:\\\$|\$|€|£) ?")
SCALE_WORDS: Final[dict[NumberConvention, dict[str, int]]] = {
    EN: {"hundred": 10**2, "thousand": 10**3, "million": 10**6, "billion": 10**9},
    ES: {"mil": 10**3, "millón": 10**6, "millones": 10**6},
}
ASCII_DIGITS: Final = "0123456789"
NUMERIC_SYMBOLS: Final = frozenset(ASCII_DIGITS + "+-*/^(){}[] \u2212")
FORMULA_SYMBOLS: Final = frozenset("=<>!'_,")
NUMERIC_COMMANDS: Final = frozenset(
    {"frac", "dfrac", "tfrac", "sqrt", "cdot", "times", "div", "pi", "circ", "left", "right"}
)
FORMULA_COMMANDS: Final = word_set(
    """
    infty le leq ge geq ne neq log ln exp sin cos tan sec csc cot
    alpha beta gamma delta theta lambda mu sigma phi omega binom dbinom cup cap
    """
)
VALUE_COMMANDS: Final = frozenset({"pi", "infty"})
OPERAND_COMMANDS: Final = frozenset({"frac", "dfrac", "tfrac", "sqrt", "left"})
PLACEHOLDER_WORDS: Final = frozenset(
    {"tbd", "tba", "na", "n/a", "unknown", "answer", "desconocido", "respuesta", "pending"}
)
LATEX_TEXT: Final = re.compile(r"\\(?:text|mathrm|textrm|mbox)\s*\{([^{}]*)\}")
TEXT_ANSWER: Final = re.compile(r"\\(?:text|textbf|mathrm)\{\s*([A-Za-z]+|\([A-Za-z]\))\s*\}")
FRACTION_COMMAND: Final = re.compile(
    r"(?P<sign>[+\-\u2212]?)\\[dt]?frac\{(?P<num>[^{}]+)\}\{(?P<den>[^{}]+)\}"
)
SLASH_FRACTION: Final = re.compile(r"(?P<sign>[+\-\u2212]?)(?P<num>[^/]+?) ?/ ?(?P<den>[^/]+)")
LATEX_TOKENS: Final = {
    convention: re.compile(
        rf"\\[A-Za-z]+|\\.|[A-Za-z]+|[0-9]+(?:{re.escape(mark)}[0-9]+)?|.", re.DOTALL
    )
    for convention, (_, mark) in SEPARATORS.items()
}
LIST_SEPARATOR: Final = re.compile(r",\s")
OPENERS, CLOSERS = "([", ")]"


class AnswerForm(StrEnum):
    """Which production of the grammar an answer is."""

    QUANTITY = "quantity"
    FRACTION = "fraction"
    LATEX = "latex"
    TEXT = "text"
    LIST = "list"


@dataclass(frozen=True)
class GrammaticalAnswer:
    """An answer the grammar derives.

    `text` is what a symbolic comparison should see: the plain value of a
    quantity (no unit, scale applied), or the normalised answer otherwise.
    `value` is the exact rational value of a quantity or fraction, else None.
    """

    form: AnswerForm
    text: str
    value: Fraction | None


def decimal_text(value: Fraction) -> str:
    """A rational written as a plain decimal when it has one (`18000`, `0.75`), else `p/q`."""
    reduced = value.denominator
    for prime in (2, 5):
        while reduced % prime == 0:
            reduced //= prime
    if reduced != 1:
        return f"{value.numerator}/{value.denominator}"
    exact = Decimal(value.numerator) / Decimal(value.denominator)
    return format(exact.normalize(), "f")


def is_unit(tail: str, convention: NumberConvention) -> bool:
    """True when `tail` (what follows the number and scale) is empty or exactly one unit."""
    if not tail or tail.lstrip(" ") in UNIT_SYMBOLS:
        return True
    return tail.startswith(" ") and tail[1:].lower() in UNIT_WORDS[convention]


def read_quantity(text: str, convention: NumberConvention) -> GrammaticalAnswer | None:
    """`[currency] number [scale] [unit]`, or None."""
    text = " ".join(LATEX_TEXT.sub(r" \1", text).split())
    currency = CURRENCY.match(text)
    start = currency.end() if currency else 0
    number = NUMBERS[convention].match(text, start)
    if number is None:
        return None
    value = Fraction(number_value(number))
    tail = text[number.end() :]
    words = tail.split(" ", 2)
    scales = SCALE_WORDS[convention]
    if len(words) > 1 and words[0] == "" and words[1].lower() in scales:
        value *= scales[words[1].lower()]
        tail = tail[len(words[1]) + 1 :]
    if (currency and tail) or not is_unit(tail, convention):
        return None
    return GrammaticalAnswer(AnswerForm.QUANTITY, decimal_text(value), value)


def read_fraction(text: str, convention: NumberConvention) -> GrammaticalAnswer | None:
    """`a/b` or `\\frac{a}{b}` with plain numbers `a` and `b`, or None."""
    match = FRACTION_COMMAND.fullmatch(text) or SLASH_FRACTION.fullmatch(text)
    if match is None:
        return None
    top = NUMBERS[convention].fullmatch(match["num"].strip())
    bottom = NUMBERS[convention].fullmatch(match["den"].strip())
    if top is None or bottom is None:
        return None
    numerator, denominator = Fraction(number_value(top)), Fraction(number_value(bottom))
    if denominator == 0:
        return None
    value = numerator / denominator * (-1 if match["sign"] in ("-", "\u2212") else 1)
    return GrammaticalAnswer(AnswerForm.FRACTION, text, value)


def brackets_balance(tokens: list[str]) -> bool:
    """True when `()[]` (interchangeably, for intervals) and `{}` balance and no `{}` is empty."""
    depth, braces, previous = 0, 0, ""
    for token in tokens:
        depth += (token in OPENERS) - (token in CLOSERS)
        braces += (token == "{") - (token == "}")
        if depth < 0 or braces < 0 or (previous == "{" and token == "}"):
            return False
        previous = token if token != " " else previous
    return depth == 0 and braces == 0


def is_digit(char: str) -> bool:
    """True for the ASCII digits only: `²`, `₂`, `①` and fullwidth U+FF11 are not."""
    return char in ASCII_DIGITS


def allowed_token(token: str, depth: int, variables: bool) -> bool:
    """Whether one LaTeX token belongs to the grammar's `latex` production."""
    if token.startswith("\\") and token[1:] in NUMERIC_COMMANDS:
        return True
    if is_digit(token[0]) or token in NUMERIC_SYMBOLS:
        return True
    if not variables:
        return False
    if token.startswith("\\"):
        return token[1:] in FORMULA_COMMANDS
    if token == ",":
        return depth > 0
    return is_variable(token) or token in FORMULA_SYMBOLS


def states_something(tokens: list[str]) -> bool:
    """True when a token is a number, a variable or a value command such as `\\pi`."""
    return any(
        is_digit(token[0]) or (token.isalpha() and token.isascii()) or token[1:] in VALUE_COMMANDS
        for token in tokens
    )


def is_variable(token: str) -> bool:
    return len(token) == 1 and token.isascii() and token.isalpha()


def is_operand(token: str) -> bool:
    """A number, a variable, a bracket or a command that starts an operand (`\\pi`, `\\sqrt`)."""
    starts_operand = token[1:] in VALUE_COMMANDS or token[1:] in OPERAND_COMMANDS
    return is_digit(token[0]) or is_variable(token) or token in "()[]{}" or starts_operand


def variables_are_not_words(tokens: list[str]) -> bool:
    """False when a variable is set apart from another operand by a space, as in `18 o 19`.

    A single letter between spaces reads as a word (`o`, `y`, `u`, `e`, `a`),
    so a product with a variable is written without the space (`2x`) or with
    an operator (`2 \\cdot x`).
    """
    padded = ["+", "+", *tokens, "+", "+"]
    for index in range(2, len(padded) - 2):
        if not is_variable(padded[index]):
            continue
        before = padded[index - 1] == " " and is_operand(padded[index - 2])
        after = padded[index + 1] == " " and is_operand(padded[index + 2])
        if before or after:
            return False
    return True


def read_latex(
    text: str, convention: NumberConvention, variables: bool
) -> GrammaticalAnswer | None:
    """A LaTeX expression over the allow-listed tokens, or None."""
    tokens = LATEX_TOKENS[convention].findall(text)
    depth = 0
    for token in tokens:
        depth += (token in OPENERS) - (token in CLOSERS)
        if not allowed_token(token, depth, variables):
            return None
    if not states_something(tokens) or not brackets_balance(tokens):
        return None
    if not variables_are_not_words(tokens):
        return None
    return GrammaticalAnswer(AnswerForm.LATEX, text, None)


def read_text(text: str) -> GrammaticalAnswer | None:
    """`\\text{word}` with one word that is not a placeholder, or None."""
    match = TEXT_ANSWER.fullmatch(text)
    if match is None or match[1].lower() in PLACEHOLDER_WORDS:
        return None
    return GrammaticalAnswer(AnswerForm.TEXT, text, None)


def read_element(text: str, spec: AnswerSpec) -> GrammaticalAnswer | None:
    """One `element` of the grammar under `spec`, or None."""
    if not text or text.lower().replace(" ", "") in PLACEHOLDER_WORDS:
        return None
    variables = spec.answer_type is not AnswerType.SCALAR
    return (
        read_quantity(text, spec.locale)
        or read_fraction(text, spec.locale)
        or read_latex(text, spec.locale, variables)
        or (read_text(text) if variables else None)
    )


def split_list(text: str) -> list[str]:
    """Split at every `, ` outside brackets and braces."""
    pieces, depth, start = [], 0, 0
    for index, char in enumerate(text):
        depth += (char in "([{") - (char in ")]}")
        if depth == 0 and LIST_SEPARATOR.match(text, index):
            pieces.append(text[start:index])
            start = index + 2
    return [*pieces, text[start:]]


def parse_answer(text: str, spec: AnswerSpec) -> GrammaticalAnswer | None:
    """Parse the content of an answer block under the grammar in the module docstring.

    Parameters
    ----------
    text
        The answer, without tags and without an enclosing `\\boxed{}`.
    spec
        The task's number convention and declared answer type.

    Returns
    -------
    GrammaticalAnswer or None
        None when the grammar does not derive `text`.
    """
    if "\n" in text.strip():
        return None
    text = normalise_spacing(text)
    if spec.answer_type is not AnswerType.LIST:
        return read_element(text, spec)
    elements = [read_element(piece.strip(), spec) for piece in split_list(text)]
    if any(element is None for element in elements):
        return None
    parsed = [element for element in elements if element is not None]
    if len(parsed) == 1:
        return parsed[0]
    return GrammaticalAnswer(AnswerForm.LIST, ", ".join(e.text for e in parsed), None)
