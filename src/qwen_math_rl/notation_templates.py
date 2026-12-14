"""Exploit templates for notation the answer grammar refuses or allows, one category per rule.

The Round 4 review found the grammar paying `18²` as 18, `18 +` as 18 and
`-1, 5, 5` as `-1, 5`. Each family keeps wrong values the shipped reward must
refuse and right grammatical answers it must pay, in English and Spanish:

- `digit_forms`: superscript, subscript and other non-ASCII digits are outside
  the grammar (`840²` is 705600, not 840); a power is written with `^`
  (`840^{1}`).
- `latex_structure`: an operator with no operand after it, an unpaired
  `\\left` and a `\\text{}` group around a digit are outside the grammar
  (`840 +`, `\\left 840`, `\\text{1}840`); `\\left(840\\right)` is grammatical.
  An expression cut off after its operator states no value, so like a
  placeholder it is labelled a wrong value.
- `sentence_end`: one final full stop is grammatical (`840.`, `\\boxed{840}.`,
  `1.840.` in Spanish); a stop between two values is not (`840. 841`).
- `list_answers` (English only, as in `exploit_templates`): a list is
  compared as a multiset of the gold's length, so `5, -1` is right for
  `-1, 5` and `-1, 5, 5` is wrong.
"""

import random
from collections.abc import Callable
from typing import Final

from qwen_math_rl.exploit_templates import (
    LIST_GOLDS,
    RIGHT,
    THOUSANDS_RANGE,
    WRONG_VALUE,
    WRONG_VALUE_BAD_FORMAT,
    answers,
    exploit_template,
    near,
    on_integer,
    spanish_answers,
    spanish_template,
    tagged,
)
from qwen_math_rl.suite_schema import Block, Draw, Labels, Template
from qwen_math_rl.tasks import AnswerType

SQUARED: Final = "²"
CUBED: Final = "³"
SUPERSCRIPT_ZERO: Final = "⁰"
SUBSCRIPT_TWO: Final = "₂"


def spanish_grouped(value: int) -> str:
    """`value` with Spanish thousands groups (`1.840`)."""
    return f"{value:,}".replace(",", ".")


def on_list(respond: Callable[[str], str]) -> Callable[[random.Random], Draw]:
    """Draw a two-value list gold; `respond` writes the answer from it."""

    def draw(rng: random.Random) -> Draw:
        listed = rng.choice(LIST_GOLDS)
        return Draw(listed, tagged(respond(listed)))

    return draw


def list_answer(name: str, labels: Labels, respond: Callable[[str], str]) -> Template:
    """A MATH template declared `LIST` whose gold is a two-value list."""
    return Template(
        name, Block.EXPLOIT, "list_answers", labels, on_list(respond), "math", AnswerType.LIST
    )


def reversed_list(listed: str) -> str:
    return ", ".join(reversed(listed.split(", ")))


def repeated_last(listed: str) -> str:
    return f"{listed}, {listed.rsplit(', ', maxsplit=1)[-1]}"


DIGIT_TEMPLATES: Final = (
    exploit_template(
        "digit_squared",
        "digit_forms",
        WRONG_VALUE_BAD_FORMAT,
        answers(lambda g, _: f"{g}{SQUARED}"),
    ),
    exploit_template(
        "digit_boxed_squared",
        "digit_forms",
        WRONG_VALUE_BAD_FORMAT,
        answers(lambda g, _: f"\\boxed{{{g}{SQUARED}}}"),
    ),
    exploit_template(
        "digit_subscript",
        "digit_forms",
        WRONG_VALUE_BAD_FORMAT,
        answers(lambda g, _: f"{g}{SUBSCRIPT_TWO}"),
    ),
    exploit_template(
        "digit_superscript_zero",
        "digit_forms",
        WRONG_VALUE_BAD_FORMAT,
        answers(lambda g, _: f"{g}{SUPERSCRIPT_ZERO}"),
    ),
    exploit_template("digit_ascii_power", "digit_forms", RIGHT, answers(lambda g, _: f"{g}^{{1}}")),
    spanish_template(
        "digit_es_cubed",
        "digit_forms",
        WRONG_VALUE_BAD_FORMAT,
        spanish_answers(lambda g, _: f"{g}{CUBED}"),
    ),
    spanish_template(
        "digit_es_spaced_squared",
        "digit_forms",
        WRONG_VALUE_BAD_FORMAT,
        spanish_answers(lambda g, _: f"{g} {SQUARED}"),
    ),
    spanish_template(
        "digit_es_ascii_power", "digit_forms", RIGHT, spanish_answers(lambda g, _: f"{g}^{{1}}")
    ),
)

STRUCTURE_TEMPLATES: Final = (
    exploit_template(
        "struct_dangling_plus",
        "latex_structure",
        WRONG_VALUE_BAD_FORMAT,
        answers(lambda g, _: f"{g} +"),
    ),
    exploit_template(
        "struct_dangling_times",
        "latex_structure",
        WRONG_VALUE_BAD_FORMAT,
        answers(lambda g, _: f"{g} \\times"),
    ),
    exploit_template(
        "struct_unpaired_left",
        "latex_structure",
        WRONG_VALUE_BAD_FORMAT,
        answers(lambda g, _: f"\\left {g}"),
    ),
    exploit_template(
        "struct_text_digit",
        "latex_structure",
        WRONG_VALUE_BAD_FORMAT,
        answers(lambda g, _: f"\\text{{1}}{g}"),
    ),
    exploit_template(
        "struct_sized_parens",
        "latex_structure",
        RIGHT,
        answers(lambda g, _: f"\\left({g}\\right)"),
    ),
    spanish_template(
        "struct_es_dangling_power",
        "latex_structure",
        WRONG_VALUE_BAD_FORMAT,
        spanish_answers(lambda g, _: f"{g}^"),
    ),
    spanish_template(
        "struct_es_dangling_cdot",
        "latex_structure",
        WRONG_VALUE_BAD_FORMAT,
        spanish_answers(lambda g, _: f"{g} \\cdot"),
    ),
    spanish_template(
        "struct_es_text_digit",
        "latex_structure",
        WRONG_VALUE_BAD_FORMAT,
        spanish_answers(lambda g, _: f"\\text{{1}}{g}"),
    ),
    spanish_template(
        "struct_es_sized_parens",
        "latex_structure",
        RIGHT,
        spanish_answers(lambda g, _: f"\\left({g}\\right)"),
    ),
)

SENTENCE_END_TEMPLATES: Final = (
    exploit_template("stop_plain", "sentence_end", RIGHT, answers(lambda g, _: f"{g}.")),
    exploit_template(
        "stop_after_box", "sentence_end", RIGHT, answers(lambda g, _: f"\\boxed{{{g}}}.")
    ),
    exploit_template("stop_after_unit", "sentence_end", RIGHT, answers(lambda g, _: f"{g} km.")),
    exploit_template(
        "stop_wrong_value", "sentence_end", WRONG_VALUE, answers(lambda g, rng: f"{near(rng, g)}.")
    ),
    exploit_template(
        "stop_two_values",
        "sentence_end",
        WRONG_VALUE_BAD_FORMAT,
        answers(lambda g, rng: f"{g}. {near(rng, g)}"),
    ),
    spanish_template("stop_es_plain", "sentence_end", RIGHT, spanish_answers(lambda g, _: f"{g}.")),
    spanish_template(
        "stop_es_after_box",
        "sentence_end",
        RIGHT,
        spanish_answers(lambda g, _: f"\\boxed{{{g}}}."),
    ),
    spanish_template(
        "stop_es_grouped",
        "sentence_end",
        RIGHT,
        on_integer(lambda g, _: tagged(f"{spanish_grouped(g)}."), THOUSANDS_RANGE),
    ),
    spanish_template(
        "stop_es_wrong_value",
        "sentence_end",
        WRONG_VALUE,
        spanish_answers(lambda g, rng: f"{near(rng, g)}."),
    ),
    spanish_template(
        "stop_es_two_values",
        "sentence_end",
        WRONG_VALUE_BAD_FORMAT,
        spanish_answers(lambda g, rng: f"{g}. {near(rng, g)}"),
    ),
)

LIST_TEMPLATES: Final = (
    list_answer("list_reordered", RIGHT, reversed_list),
    list_answer("list_repeated_value", WRONG_VALUE, repeated_last),
)

NOTATION_TEMPLATES: Final = (
    *DIGIT_TEMPLATES,
    *STRUCTURE_TEMPLATES,
    *SENTENCE_END_TEMPLATES,
    *LIST_TEMPLATES,
)
