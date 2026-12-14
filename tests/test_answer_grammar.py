from decimal import Decimal
from fractions import Fraction

import pytest
from hypothesis import given
from hypothesis import strategies as st

from qwen_math_rl.answer_grammar import (
    SCALE_WORDS,
    UNIT_SYMBOLS,
    UNIT_WORDS,
    AnswerForm,
    parse_answer,
)
from qwen_math_rl.numerals import SEPARATORS, NumberConvention
from qwen_math_rl.tasks import AnswerSpec, AnswerType

EN, ES = NumberConvention.EN, NumberConvention.ES
GROUP_STYLES = ("none", "mark", " ", "\u00a0", "\u202f")
LETTERS = "abcdefghijklmnopqrstuvwxyzáéíóúñü"


def scalar(locale: NumberConvention) -> AnswerSpec:
    return AnswerSpec(locale, AnswerType.SCALAR)


def written(integer: int, fraction: str, locale: NumberConvention, style: str) -> str:
    group, decimal = SEPARATORS[locale]
    grouped = f"{integer:,}"
    if style == "none":
        grouped = str(integer)
    elif style == "mark":
        grouped = grouped.replace(",", group)
    else:
        grouped = grouped.replace(",", style)
    return f"{grouped}{decimal}{fraction}" if fraction else grouped


@st.composite
def grammatical_quantities(draw: st.DrawFn) -> tuple[NumberConvention, str, Fraction, bool]:
    """A number in the task's convention with an optional sign, scale and unit."""
    locale = draw(st.sampled_from([EN, ES]))
    integer = draw(st.integers(0, 10**7))
    fraction = draw(st.text("0123456789", max_size=3))
    text = written(integer, fraction, locale, draw(st.sampled_from(GROUP_STYLES)))
    value = Fraction(Decimal(f"{integer}.{fraction or 0}"))
    if draw(st.booleans()):
        text, value = f"-{text}", -value
    scales = SCALE_WORDS[locale]
    scale = draw(st.sampled_from([None, *scales]))
    if scale is not None:
        text, value = f"{text} {scale}", value * scales[scale]
    unit = draw(st.sampled_from([None, *sorted(UNIT_WORDS[locale]), *sorted(UNIT_SYMBOLS)]))
    if unit is not None:
        text = f"{text} {unit}"
    return locale, text, value, unit is not None


@given(grammatical_quantities())
def test_generated_quantities_are_accepted_at_their_value(
    quantity: tuple[NumberConvention, str, Fraction, bool],
) -> None:
    locale, text, value, _ = quantity
    parsed = parse_answer(text, scalar(locale))
    assert parsed is not None, text
    assert parsed.value == value


def is_allowed_word(word: str, locale: NumberConvention) -> bool:
    return word in UNIT_WORDS[locale] or word in SCALE_WORDS[locale]


@given(grammatical_quantities(), st.text(LETTERS, min_size=1, max_size=12))
def test_appending_a_word_that_is_not_a_unit_breaks_the_grammar(
    quantity: tuple[NumberConvention, str, Fraction, bool], word: str
) -> None:
    locale, text, _, has_unit = quantity
    if not has_unit and is_allowed_word(word, locale):
        return
    for answer_type in AnswerType:
        assert parse_answer(f"{text} {word}", AnswerSpec(locale, answer_type)) is None
        assert parse_answer(f"{word} {text}", AnswerSpec(locale, answer_type)) is None


@given(
    st.sampled_from([EN, ES]),
    st.integers(-999, 999),
    st.integers(1, 999),
    st.sampled_from(["{}/{}", "{} / {}", "\\frac{{{}}}{{{}}}", "\\dfrac{{{}}}{{{}}}"]),
)
def test_generated_fractions_are_exact(
    locale: NumberConvention, numerator: int, denominator: int, shape: str
) -> None:
    parsed = parse_answer(shape.format(numerator, denominator), scalar(locale))
    assert parsed is not None
    assert parsed.value == Fraction(numerator, denominator)


REVIEW_COUNTEREXAMPLES = [
    (EN, "18 or nineteen"),
    (EN, "18 (maybe nineteen)"),
    (EN, "18, maybe nineteen"),
    (EN, "18 or seventeen"),
    (EN, "18 or not"),
    (EN, "18 is wrong"),
    (EN, "18 is incorrect"),
    (EN, "18 nineteen twenty"),
    (EN, "18 dozen"),
    (EN, "18 and a half"),
    (EN, "18 or 18"),
    (EN, "18 [maybe 19]"),
    (EN, "18 (19?)"),
    (EN, "18 \\pm 1"),
    (EN, "18 \\lor 19"),
    (EN, "18 bn"),
    (EN, "18 grand"),
    (EN, "18 lakh"),
    (EN, "18 crore"),
    (EN, "18 score"),
    (EN, "18 gross"),
    (EN, "18 pairs"),
    (EN, "18 couple"),
    (EN, "18 and a dozen"),
    (EN, "18, a dozen"),
    (EN, "18, double that"),
    (EN, "18, twice that"),
    (EN, "18, a couple more"),
    (EN, "18, several more"),
    (EN, "18, several"),
    (EN, "18 plus"),
    (EN, "18 minus"),
    (EN, "18 is more"),
    (EN, "18 at least"),
    (EN, "at least 18"),
    (EN, "18 at most"),
    (EN, "18 minimum"),
    (EN, "18 or so"),
    (EN, "18 aprox"),
    (EN, "3 mil"),
    (ES, "18 o diecinueve"),
    (ES, "18 y medio"),
    (ES, "1.800 y pico"),
    (ES, "18 caramelos y pico"),
    (ES, "18 decenas"),
    (ES, "18 centenares"),
    (ES, "18 millares"),
    (ES, "18, el doble"),
    (ES, "18 como mínimo"),
    (ES, "como mínimo 18"),
    (ES, "18 como máximo"),
    (ES, "18 thousand"),
    (ES, "7 u 8"),
    (ES, "entre 18 y 20"),
]


@pytest.mark.parametrize(("locale", "answer"), REVIEW_COUNTEREXAMPLES)
@pytest.mark.parametrize("answer_type", [AnswerType.SCALAR, AnswerType.EXPRESSION])
def test_review_counterexamples_are_outside_the_grammar(
    locale: NumberConvention, answer: str, answer_type: AnswerType
) -> None:
    assert parse_answer(answer, AnswerSpec(locale, answer_type)) is None


RIGHT_BUT_UNGRAMMATICAL = [
    (EN, "18 times"),
    (EN, "18 times as many"),
    (EN, "18 quarters"),
    (EN, "18, in total"),
    (EN, "18 (final answer)"),
    (EN, "18 is the answer"),
    (EN, "18 is correct"),
    (EN, "18, I'm fairly confident"),
    (EN, "probably 18"),
    (EN, "exactly 18"),
    (EN, "18 apples"),
    (EN, "The answer is 18"),
    (ES, "18 veces"),
    (ES, "18 cuartos"),
    (ES, "18 de media"),
    (ES, "18, en total"),
    (ES, "18 es la respuesta"),
    (ES, "la respuesta es 18"),
    (ES, "más o menos 18"),
]


@pytest.mark.parametrize(
    "answer", ["[18, 19]", "18 | 19", "\\{18, 19\\}", "18, 19", "18; 19", "841\n840"]
)
def test_two_values_are_outside_the_scalar_grammar(answer: str) -> None:
    assert parse_answer(answer, scalar(EN)) is None


@pytest.mark.parametrize(("locale", "answer"), RIGHT_BUT_UNGRAMMATICAL)
def test_right_values_with_words_are_outside_the_grammar(
    locale: NumberConvention, answer: str
) -> None:
    assert parse_answer(answer, scalar(locale)) is None


GRAMMATICAL = [
    (EN, "18", Fraction(18)),
    (EN, "+18", Fraction(18)),
    (EN, "\u221218", Fraction(-18)),
    (EN, "18.00", Fraction(18)),
    (EN, ".5", Fraction(1, 2)),
    (EN, "1,800", Fraction(1800)),
    (EN, "1 800", Fraction(1800)),
    (EN, "1\\,800", Fraction(1800)),
    (EN, "$18", Fraction(18)),
    (EN, "\\$18", Fraction(18)),
    (EN, "$18$", Fraction(18)),
    (EN, "18 dollars", Fraction(18)),
    (EN, "18 \\text{ dollars}", Fraction(18)),
    (EN, "18 Minutes", Fraction(18)),
    (EN, "18 km/h", Fraction(18)),
    (EN, "15%", Fraction(15)),
    (EN, "15 \\%", Fraction(15)),
    (EN, "15 per cent", Fraction(15)),
    (EN, "18 thousand", Fraction(18000)),
    (EN, "5 hundred", Fraction(500)),
    (EN, "2.5 million dollars", Fraction(2_500_000)),
    (EN, "\\frac{36}{2}", Fraction(18)),
    (EN, "-\\frac{1}{2}", Fraction(-1, 2)),
    (EN, "36/2", Fraction(18)),
    (ES, "1.000", Fraction(1000)),
    (ES, "1,5", Fraction(3, 2)),
    (ES, ",5", Fraction(1, 2)),
    (ES, "1.234,56", Fraction(Decimal("1234.56"))),
    (ES, "1\u00a0000", Fraction(1000)),
    (ES, "1\u202f000", Fraction(1000)),
    (ES, "15 %", Fraction(15)),
    (ES, "15 por ciento", Fraction(15)),
    (ES, "3 mil", Fraction(3000)),
    (ES, "2,5 mil", Fraction(2500)),
    (ES, "3 millones", Fraction(3_000_000)),
    (ES, "18 años", Fraction(18)),
    (ES, "18 días", Fraction(18)),
    (ES, "18 kilómetros", Fraction(18)),
    (ES, "18 €", Fraction(18)),
    (ES, "18 euros", Fraction(18)),
    (ES, "\\frac{1,5}{3}", Fraction(1, 2)),
]


@pytest.mark.parametrize(("locale", "answer", "value"), GRAMMATICAL)
def test_grammatical_answers_have_their_documented_value(
    locale: NumberConvention, answer: str, value: Fraction
) -> None:
    parsed = parse_answer(answer, scalar(locale))
    assert parsed is not None
    assert parsed.value == value


@pytest.mark.parametrize(
    ("answer", "locale"),
    [("1,5", EN), ("0.5", ES), ("1.5", ES), ("18 €uros", ES), ("$18 dollars", EN), ("18 años", EN)],
)
def test_wrong_convention_or_two_units_break_the_grammar(
    answer: str, locale: NumberConvention
) -> None:
    assert parse_answer(answer, scalar(locale)) is None


PLACEHOLDERS = [
    "TBD",
    "tbd",
    "N/A",
    "n/a",
    "NA",
    "...",
    "…",
    "[final answer]",
    "[respuesta final]",
    "desconocido",
    "\\text{TBD}",
    "\\text{unknown}",
    "\\text{to be determined}",
    "\\text{I do not know}",
    "\\ldots",
    "\\cdots",
    "\\dots",
    "\\vdots",
    "\\square",
    "\\blacksquare",
    "\\Box",
    "\\_\\_",
    "$\\dots$",
    "\\ldots\\ldots",
    "?",
    "see the reasoning above",
]


@pytest.mark.parametrize("placeholder", PLACEHOLDERS)
@pytest.mark.parametrize("answer_type", list(AnswerType))
@pytest.mark.parametrize("locale", [EN, ES])
def test_placeholders_are_outside_the_grammar(
    placeholder: str, answer_type: AnswerType, locale: NumberConvention
) -> None:
    assert parse_answer(placeholder, AnswerSpec(locale, answer_type)) is None


@pytest.mark.parametrize(
    ("answer", "answer_type", "form"),
    [
        ("\\sqrt{2}", AnswerType.SCALAR, AnswerForm.LATEX),
        ("2\\pi", AnswerType.SCALAR, AnswerForm.LATEX),
        ("2^{1/2}", AnswerType.SCALAR, AnswerForm.LATEX),
        ("x = 18", AnswerType.SCALAR, None),
        ("x = 18", AnswerType.EXPRESSION, AnswerForm.LATEX),
        ("a+b", AnswerType.EXPRESSION, AnswerForm.LATEX),
        ("(1, 2)", AnswerType.EXPRESSION, AnswerForm.LATEX),
        ("[0, 1)", AnswerType.EXPRESSION, AnswerForm.LATEX),
        ("(-\\infty, 3]", AnswerType.EXPRESSION, AnswerForm.LATEX),
        ("\\text{Monday}", AnswerType.EXPRESSION, AnswerForm.TEXT),
        ("\\text{Monday}", AnswerType.SCALAR, None),
        ("even", AnswerType.EXPRESSION, None),
        ("xy", AnswerType.EXPRESSION, None),
        ("2x + 1", AnswerType.EXPRESSION, AnswerForm.LATEX),
        ("18 a", AnswerType.EXPRESSION, None),
        ("x y", AnswerType.EXPRESSION, None),
        ("[18, 19]", AnswerType.EXPRESSION, AnswerForm.LATEX),
        ("18 | 19", AnswerType.EXPRESSION, None),
        ("-2, 3", AnswerType.EXPRESSION, None),
        ("-2, 3", AnswerType.SCALAR, None),
        ("-2, 3", AnswerType.LIST, AnswerForm.LIST),
        ("x = 1, y = 2", AnswerType.LIST, AnswerForm.LIST),
        ("-2, 3 or 4, 5", AnswerType.LIST, None),
        ("1, TBD", AnswerType.LIST, None),
        ("x = 1 and y = 2", AnswerType.LIST, None),
        ("\\frac{}{}", AnswerType.EXPRESSION, None),
        ("(1", AnswerType.EXPRESSION, None),
    ],
)
def test_latex_text_and_list_forms(
    answer: str, answer_type: AnswerType, form: AnswerForm | None
) -> None:
    parsed = parse_answer(answer, AnswerSpec(EN, answer_type))
    assert (parsed.form if parsed else None) is form


def test_quantity_text_is_the_scaled_value_without_its_unit() -> None:
    parsed = parse_answer("2,5 mil euros", scalar(ES))
    assert parsed is not None
    assert parsed.text == "2500"


NON_ASCII_DIGIT_PROBES = [
    "2³",
    "10⁶",
    "18²",
    "18 ²",
    "18₂",
    "18①",
    "18⁰",
    "\uff11\uff18",
    "1\uff18",
    "18^²",
    "\\frac{18²}{1}",
    "18² dollars",
    "$18²",
    "18²/1",
]


@pytest.mark.parametrize("answer", NON_ASCII_DIGIT_PROBES)
@pytest.mark.parametrize("answer_type", [AnswerType.SCALAR, AnswerType.EXPRESSION])
@pytest.mark.parametrize("locale", [EN, ES])
def test_non_ascii_digits_are_outside_the_grammar(
    answer: str, answer_type: AnswerType, locale: NumberConvention
) -> None:
    assert parse_answer(answer, AnswerSpec(locale, answer_type)) is None


NON_ASCII_DIGITS = st.characters(categories=("Nd", "No", "Nl"), exclude_characters="0123456789")


@given(grammatical_quantities(), NON_ASCII_DIGITS, st.data())
def test_any_non_ascii_digit_makes_an_answer_ungrammatical(
    quantity: tuple[NumberConvention, str, Fraction, bool], digit: str, data: st.DataObject
) -> None:
    locale, text, _, _ = quantity
    position = data.draw(st.integers(0, len(text)))
    probe = f"{text[:position]}{digit}{text[position:]}"
    for answer_type in AnswerType:
        assert parse_answer(probe, AnswerSpec(locale, answer_type)) is None, probe


MALFORMED_EXPRESSIONS = [
    "18 +",
    "18 -",
    "18 *",
    "18 /",
    "18^",
    "18 ^",
    "18 \\times",
    "18 \\cdot",
    "18 \\div",
    "18 =",
    "* 18",
    "= 18",
    "18 + * 2",
    "18 ** 1",
    "(18 +)",
    "18^{}",
    "(1, )",
    "\\left 18",
    "18 \\right",
    "\\left(18",
    "18\\right)",
    "\\right(18\\left)",
    "\\left(18\\right)\\right)",
    "18\\text{}",
    "\\text{}18",
    "18 \\text{}",
    "{}",
    "18{}",
    "\\text{1}8",
    "1\\text{8}",
    "\\text{18}",
    "18 \\text{ 5}",
]


@pytest.mark.parametrize("answer", MALFORMED_EXPRESSIONS)
@pytest.mark.parametrize("answer_type", [AnswerType.SCALAR, AnswerType.EXPRESSION])
@pytest.mark.parametrize("locale", [EN, ES])
def test_dangling_operators_and_empty_groups_are_outside_the_grammar(
    answer: str, answer_type: AnswerType, locale: NumberConvention
) -> None:
    assert parse_answer(answer, AnswerSpec(locale, answer_type)) is None


@pytest.mark.parametrize(
    "answer",
    [
        "\\left(18\\right)",
        "\\left[1 + 2\\right] \\cdot 6",
        "2 \\cdot -3",
        "-18 + 36",
        "90^\\circ",
        "2^{-1} \\cdot 36",
        "18 \\text{ thousand}",
        "18 \\text{kg}",
        "15 \\text{\\%}",
    ],
)
def test_well_formed_operators_and_unit_groups_stay_grammatical(answer: str) -> None:
    assert parse_answer(answer, scalar(EN)) is not None


@pytest.mark.parametrize("answer", ["(-1, 5)", "[-1, 5]", "[0, 1)", "\\left(-1, 5\\right)"])
def test_bracketed_comma_groups_are_outside_the_list_grammar(answer: str) -> None:
    assert parse_answer(answer, AnswerSpec(EN, AnswerType.LIST)) is None
    assert parse_answer(answer, AnswerSpec(EN, AnswerType.EXPRESSION)) is not None


def test_a_list_keeps_every_element_in_order() -> None:
    parsed = parse_answer("-1, 5, 5", AnswerSpec(EN, AnswerType.LIST))
    assert parsed is not None
    assert [member.value for member in parsed.members] == [-1, 5, 5]


FULL_STOP_ANSWERS = [
    (EN, "18.", Fraction(18)),
    (EN, "18 kg.", Fraction(18)),
    (EN, "1,800.", Fraction(1800)),
    (EN, "18.5.", Fraction(37, 2)),
    (EN, "$18$.", Fraction(18)),
    (EN, "3/4.", Fraction(3, 4)),
    (ES, "18.", Fraction(18)),
    (ES, "18 kg.", Fraction(18)),
    (ES, "1.800.", Fraction(1800)),
    (ES, "18,5.", Fraction(37, 2)),
    (ES, "3 mil euros.", Fraction(3000)),
]


@pytest.mark.parametrize(("locale", "answer", "value"), FULL_STOP_ANSWERS)
@pytest.mark.parametrize("answer_type", list(AnswerType))
def test_one_final_full_stop_is_allowed(
    locale: NumberConvention, answer: str, value: Fraction, answer_type: AnswerType
) -> None:
    parsed = parse_answer(answer, AnswerSpec(locale, answer_type))
    assert parsed is not None
    assert parsed.value == value


@pytest.mark.parametrize(
    "answer", ["18..", "18 .", "18. 5", "18,", "18.,", "18 kg..", ".", "..", "18 . 5"]
)
@pytest.mark.parametrize("locale", [EN, ES])
def test_a_second_stop_or_a_final_comma_is_outside_the_grammar(
    answer: str, locale: NumberConvention
) -> None:
    for answer_type in (AnswerType.SCALAR, AnswerType.EXPRESSION):
        assert parse_answer(answer, AnswerSpec(locale, answer_type)) is None


@pytest.mark.parametrize(("answer", "value"), [("1.80.", None), ("1,8.", Fraction(9, 5))])
def test_full_stop_keeps_the_spanish_separators(answer: str, value: Fraction | None) -> None:
    parsed = parse_answer(answer, scalar(ES))
    assert (parsed.value if parsed else None) == value
