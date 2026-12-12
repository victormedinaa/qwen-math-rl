from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from qwen_math_rl.numerals import NumberConvention, looks_like_number, parse_plain_number

EN = (NumberConvention.EN,)
ES = (NumberConvention.ES,)
ES_THEN_EN = (NumberConvention.ES, NumberConvention.EN)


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
        ("3 mil", Decimal(3), Decimal(3000)),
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
        ("1.000", Decimal(1000)),
        ("1,234.56", Decimal("1234.56")),
        ("0.5", Decimal("0.5")),
    ],
)
def test_spanish_first_falls_back_to_english(text: str, expected: Decimal) -> None:
    assert parse_plain_number(text, ES_THEN_EN) == expected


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
