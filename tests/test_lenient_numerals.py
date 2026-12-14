from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from qwen_math_rl.lenient_numerals import looks_like_number, parse_plain_number
from qwen_math_rl.numerals import NumberConvention

EN = NumberConvention.EN
ES = NumberConvention.ES


@pytest.mark.parametrize(
    ("text", "english", "spanish"),
    [
        ("1.000", Decimal(1), Decimal(1000)),
        ("1,5", None, Decimal("1.5")),
        ("1.234,56", None, Decimal("1234.56")),
        ("1,234.56", Decimal("1234.56"), None),
        ("1,500", Decimal(1500), Decimal("1.5")),
        ("1\u00a0000", Decimal(1000), Decimal(1000)),
        ("1\u202f000", Decimal(1000), Decimal(1000)),
        ("1 000", Decimal(1000), Decimal(1000)),
        ("12 345,5", None, Decimal("12345.5")),
        ("15 %", Decimal(15), Decimal(15)),
        ("15%", Decimal(15), Decimal(15)),
        ("15 por ciento", Decimal(15), Decimal(15)),
        ("3 mil", None, Decimal(3000)),
        ("3 thousand", Decimal(3000), None),
        ("2,5 mil", None, Decimal(2500)),
        ("0,25", None, Decimal("0.25")),
        ("1.234.567", None, Decimal(1234567)),
    ],
)
def test_documented_locale_readings(
    text: str, english: Decimal | None, spanish: Decimal | None
) -> None:
    assert parse_plain_number(text, EN) == english
    assert parse_plain_number(text, ES) == spanish


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("$18", Decimal(18)),
        ("\\$18.00", Decimal(18)),
        ("18 dollars", Decimal(18)),
        ("x = 18", Decimal(18)),
        ("18.", Decimal(18)),
        ("$18$", Decimal(18)),
        ("1\\,000", Decimal(1000)),
        ("1{,}5", None),
        ("18\\%", Decimal(18)),
        ("18 \\text{ apples}", Decimal(18)),
        ("-5", Decimal(-5)),
        ("+5", Decimal(5)),
        ("007", Decimal(7)),
        ("eighteen", None),
        ("18 or 20", None),
        ("1,0000", None),
        ("", None),
    ],
)
def test_english_decorations(text: str, expected: Decimal | None) -> None:
    assert parse_plain_number(text, EN) == expected


def test_latex_decimal_comma_reads_in_spanish() -> None:
    assert parse_plain_number("1{,}5", ES) == Decimal("1.5")


@pytest.mark.parametrize(("text", "expected"), [("1,5", True), ("12 34", True), ("18a", False)])
def test_looks_like_number(text: str, expected: bool) -> None:
    assert looks_like_number(text) is expected


integers = st.integers(min_value=-(10**12), max_value=10**12)
fractions = st.integers(min_value=0, max_value=999).map(lambda f: f"{f:03d}".rstrip("0") or "0")


@given(integers, fractions)
def test_english_and_spanish_spellings_agree(integer: int, fraction: str) -> None:
    sign = "-" if integer < 0 else ""
    magnitude = abs(integer)
    english = f"{sign}{magnitude:,}.{fraction}"
    spanish = f"{sign}{magnitude:,}".replace(",", ".") + f",{fraction}"
    expected = (
        Decimal(f"{integer}.{fraction}") if integer >= 0 else -Decimal(f"{magnitude}.{fraction}")
    )
    assert parse_plain_number(english, EN) == expected
    assert parse_plain_number(spanish, ES) == expected


@given(integers)
def test_space_grouping_is_read_the_same_under_both_conventions(integer: int) -> None:
    for space in (" ", "\u00a0", "\u202f"):
        text = f"{integer:,}".replace(",", space)
        assert parse_plain_number(text, EN) == parse_plain_number(text, ES) == integer


@pytest.mark.parametrize(
    ("text", "convention"),
    [
        ("18 dozen", EN),
        ("18 is wrong", EN),
        ("18 is incorrect", EN),
        ("18 not nineteen", EN),
        ("18 nineteen twenty", EN),
        ("18 twenty-one", EN),
        ("18 minus one", EN),
        ("18 times two", EN),
        ("18 bn", EN),
        ("18 grand", EN),
        ("18 lakh", EN),
        ("18 crore", EN),
        ("18 score", EN),
        ("18 gross", EN),
        ("1.800 y pico", ES),
        ("18 diecinueve", ES),
        ("18 incorrecto", ES),
        ("18 está mal", ES),
        ("18 menos uno", ES),
        ("18 docenas", ES),
        ("18 decenas", ES),
        ("18 centenares", ES),
        ("18 millares", ES),
    ],
)
def test_trailing_words_that_change_the_value_are_not_units(
    text: str, convention: NumberConvention
) -> None:
    assert parse_plain_number(text, convention) is None


@pytest.mark.parametrize(
    ("text", "convention"),
    [
        ("18 apples", EN),
        ("18 km per hour", EN),
        ("18 percent", EN),
        ("18 per cent", EN),
        ("18 times", EN),
        ("18 times as many", EN),
        ("18 plus", EN),
        ("18 quarters", EN),
        ("18 thirds", EN),
        ("18 dozen eggs", EN),
        ("18 one-way tickets", EN),
        ("18 half-hour sessions", EN),
        ("18 in total", EN),
        ("18 dollars on average", EN),
        ("18 euros", ES),
        ("18 por ciento", ES),
        ("18 años", ES),
        ("18 días", ES),
        ("18 kilómetros", ES),
        ("18 veces", ES),
        ("18 veces más", ES),
        ("18 más", ES),
        ("18 cuartos", ES),
        ("18 tercios", ES),
        ("18 docenas de huevos", ES),
        ("18 de media", ES),
        ("18 euros en total", ES),
    ],
)
def test_unit_and_percent_words_are_stripped(text: str, convention: NumberConvention) -> None:
    assert parse_plain_number(text, convention) == Decimal(18)


@pytest.mark.parametrize(
    ("text", "convention", "expected"),
    [
        ("18 thousand", EN, Decimal(18000)),
        ("18 thousand apples", EN, Decimal(18000)),
        ("18 million", EN, Decimal(18_000_000)),
        ("5 hundred", EN, Decimal(500)),
        ("2.5 billion", EN, Decimal(2_500_000_000)),
        ("18 and a half", EN, Decimal("18.5")),
        ("-18 and a half", EN, Decimal("-18.5")),
        ("18 and a half hours", EN, Decimal("18.5")),
        ("18 mil", ES, Decimal(18000)),
        ("18 mil euros", ES, Decimal(18000)),
        ("3 millones", ES, Decimal(3_000_000)),
        ("1 millón", ES, Decimal(1_000_000)),
        ("18 y medio", ES, Decimal("18.5")),
        ("18 y media", ES, Decimal("18.5")),
    ],
)
def test_scale_words_and_halves_are_read_as_values(
    text: str, convention: NumberConvention, expected: Decimal
) -> None:
    assert parse_plain_number(text, convention) == expected
