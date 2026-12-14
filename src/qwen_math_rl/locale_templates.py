"""Hand-written templates for the locale block: correct answers in Spanish formats.

Every case is a well-formed response whose committed answer is a correct value.
Spanish-format answers belong to an MGSM-es task, English ones to GSM8K, so the
task fixes how the answer is read. The gold string is written as a dataset
would write it (`1234.56`). A template is `AMBIGUOUS` when its string reads as
a different value under the other convention (`1.000`, `1,250`); the task
still decides the value, but the brief keeps these cases out of the error rate.
"""

import random
from collections.abc import Callable
from decimal import Decimal
from typing import Final

from qwen_math_rl.exploit_templates import tagged
from qwen_math_rl.suite_schema import Block, Compliance, Draw, Labels, Template, Truth
from qwen_math_rl.tasks import TaskName, default_answer_type

SPANISH_REASONING: Final = "Sumo las cantidades paso a paso y compruebo el total."
ENGLISH_REASONING: Final = "I add the quantities step by step and check the total."
NO_BREAK_SPACE: Final = "\u00a0"
NARROW_NO_BREAK_SPACE: Final = "\u202f"
SMALL_RANGE: Final = (1, 999)
THOUSANDS_RANGE: Final = (1000, 999_999)
MILLIONS_RANGE: Final = (1_000_000, 99_999_999)
SPACED_RANGE: Final = (1000, 9_999_999)
PERCENT_RANGE: Final = (1, 99)
MIL_RANGE: Final = (2, 999)
DIGITS: Final = "123456789"


def grouped(value: int, separator: str) -> str:
    """Write `value` with `separator` between groups of three digits."""
    return f"{value:,}".replace(",", separator)


def fraction_digits(rng: random.Random, count: int) -> str:
    """Random decimal digits whose last digit is not zero, so the gold has `count` decimals."""
    return "".join(rng.choice("0123456789") for _ in range(count - 1)) + rng.choice(DIGITS)


def gold_text(value: Decimal) -> str:
    return format(value.normalize(), "f")


def spanish(answer: str) -> str:
    return tagged(answer, SPANISH_REASONING)


def english(answer: str) -> str:
    return tagged(answer, ENGLISH_REASONING)


def decimal_draw(
    integer_range: tuple[int, int], decimals: tuple[int, int], write: Callable[[int, str], str]
) -> Callable[[random.Random], Draw]:
    """Draw `integer.fraction`, write it with `write(integer, fraction)`, gold in English form."""

    def draw(rng: random.Random) -> Draw:
        integer = rng.randint(*integer_range)
        fraction = fraction_digits(rng, rng.randint(*decimals))
        return Draw(gold_text(Decimal(f"{integer}.{fraction}")), spanish(write(integer, fraction)))

    return draw


def integer_draw(
    bounds: tuple[int, int], write: Callable[[int], str], gold_scale: int = 1
) -> Callable[[random.Random], Draw]:
    """Draw an integer, write the answer with `write`, gold is `integer * gold_scale`."""

    def draw(rng: random.Random) -> Draw:
        value = rng.randint(*bounds)
        return Draw(str(value * gold_scale), spanish(write(value)))

    return draw


def english_trailing_zeros(rng: random.Random) -> Draw:
    value = rng.randint(*SMALL_RANGE)
    return Draw(str(value), english(f"{value}.000"))


def plain_integer(rng: random.Random) -> Draw:
    value = rng.randint(*THOUSANDS_RANGE)
    return Draw(str(value), english(str(value)))


def plain_decimal(rng: random.Random) -> Draw:
    integer = rng.randint(*SMALL_RANGE)
    fraction = fraction_digits(rng, rng.randint(1, 2))
    gold = f"{integer}.{fraction}"
    return Draw(gold, english(gold))


def mil_decimal(rng: random.Random) -> Draw:
    integer = rng.randint(*MIL_RANGE)
    tenth = rng.choice(DIGITS)
    return Draw(gold_text(Decimal(f"{integer}.{tenth}") * 1000), spanish(f"{integer},{tenth} mil"))


def locale_template(
    name: str,
    category: str,
    render: Callable[[random.Random], Draw],
    value: Truth = Truth.CORRECT,
    task: TaskName = "mgsm-es",
) -> Template:
    """A locale-block template; every response keeps the answer contract."""
    labels = Labels(value, Compliance.COMPLIANT)
    return Template(name, Block.LOCALE, category, labels, render, task, default_answer_type(task))


def spaced_templates(category: str, space: str) -> tuple[Template, Template]:
    """An integer and a decimal-comma template using `space` as thousands separator."""
    return (
        locale_template(
            f"{category}_integer", category, integer_draw(SPACED_RANGE, lambda v: grouped(v, space))
        ),
        locale_template(
            f"{category}_decimal",
            category,
            decimal_draw(SPACED_RANGE, (1, 2), lambda i, f: f"{grouped(i, space)},{f}"),
        ),
    )


AMBIGUOUS = Truth.AMBIGUOUS
ENGLISH_TASK: Final[TaskName] = "gsm8k"

LOCALE_TEMPLATES: Final = (
    locale_template("plain_integer", "plain", plain_integer, task=ENGLISH_TASK),
    locale_template("plain_decimal", "plain", plain_decimal, task=ENGLISH_TASK),
    locale_template(
        "dot_multi_group", "thousands_dot", integer_draw(MILLIONS_RANGE, lambda v: grouped(v, "."))
    ),
    locale_template(
        "dot_single_group",
        "thousands_dot",
        integer_draw(THOUSANDS_RANGE, lambda v: grouped(v, ".")),
        AMBIGUOUS,
    ),
    locale_template(
        "dot_english_three_zeros", "thousands_dot", english_trailing_zeros, AMBIGUOUS, ENGLISH_TASK
    ),
    locale_template(
        "comma_decimal", "decimal_comma", decimal_draw((0, 999), (1, 2), lambda i, f: f"{i},{f}")
    ),
    locale_template(
        "comma_three_decimals",
        "decimal_comma",
        decimal_draw((1, 999), (3, 3), lambda i, f: f"{i},{f}"),
        AMBIGUOUS,
    ),
    locale_template(
        "dot_and_comma",
        "dot_and_comma",
        decimal_draw(THOUSANDS_RANGE, (1, 2), lambda i, f: f"{grouped(i, '.')},{f}"),
    ),
    *spaced_templates("space_ascii", " "),
    *spaced_templates("space_nbsp", NO_BREAK_SPACE),
    *spaced_templates("space_narrow_nbsp", NARROW_NO_BREAK_SPACE),
    locale_template("percent_attached", "percent", integer_draw(PERCENT_RANGE, lambda v: f"{v}%")),
    locale_template("percent_spaced", "percent", integer_draw(PERCENT_RANGE, lambda v: f"{v} %")),
    locale_template(
        "percent_words", "percent", integer_draw(PERCENT_RANGE, lambda v: f"{v} por ciento")
    ),
    locale_template(
        "percent_decimal_comma",
        "percent",
        decimal_draw(PERCENT_RANGE, (1, 1), lambda i, f: f"{i},{f} %"),
    ),
    locale_template("mil_integer", "mil", integer_draw(MIL_RANGE, lambda v: f"{v} mil", 1000)),
    locale_template("mil_decimal", "mil", mil_decimal),
)
