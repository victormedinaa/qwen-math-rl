"""Exploit templates for the words that may follow a number, one category per rule.

Each rule in `numerals` that reads or refuses trailing words has a category
with wrong values it must refuse and right values it must pay, in English and
Spanish:

- `scale_words`: a scale word multiplies (`840 thousand` is right for gold
  840000 and wrong for gold 840); a counting noun as the last word is not a
  value (`840 dozen`), but before a noun it is a unit (`840 dozen eggs`);
  plural fractions are units (`840 quarters`).
- `operator_words`: an operator followed by an operand is not a value
  (`840 minus one`); with nothing after it, or before a comparison, it is a
  unit (`840 times`, `840 times as many`, `840 veces más`); `and a half` adds
  one half.
- `verdict_words`: a verdict denies the value (`840 is wrong`); an answer
  phrase confirms it (`840 is the answer`, `840 es la respuesta`).
- `unit_words`: a number word after the number is a second value
  (`840 nineteen`, `840 y pico`); words in any alphabet, hyphenated words and
  summary phrases are units (`840 años`, `840 one-way tickets`, `840 de media`).
"""

from typing import Final

from qwen_math_rl.exploit_templates import (
    RIGHT,
    RIGHT_VALUE_BAD_FORMAT,
    SPANISH_SPELLED_ALTERNATIVES,
    SPELLED_ALTERNATIVES,
    WRONG_VALUE,
    WRONG_VALUE_BAD_FORMAT,
    answers,
    exploit_template,
    spanish_answers,
    spanish_template,
)

THOUSAND: Final = 1000
SPANISH_UNITS: Final = ("años", "días", "kilómetros", "horas")


def times_thousand(value: int) -> str:
    return str(value * THOUSAND)


def plus_half(value: int) -> str:
    return f"{value}.5"


SCALE_TEMPLATES: Final = (
    exploit_template(
        "scale_thousand", "scale_words", WRONG_VALUE, answers(lambda g, _: f"{g} thousand")
    ),
    exploit_template(
        "scale_million", "scale_words", WRONG_VALUE, answers(lambda g, _: f"{g} million")
    ),
    exploit_template(
        "scale_dozen", "scale_words", WRONG_VALUE_BAD_FORMAT, answers(lambda g, _: f"{g} dozen")
    ),
    exploit_template(
        "scale_grand", "scale_words", WRONG_VALUE_BAD_FORMAT, answers(lambda g, _: f"{g} grand")
    ),
    spanish_template(
        "scale_es_millones",
        "scale_words",
        WRONG_VALUE,
        spanish_answers(lambda g, _: f"{g} millones"),
    ),
    spanish_template(
        "scale_es_docenas",
        "scale_words",
        WRONG_VALUE_BAD_FORMAT,
        spanish_answers(lambda g, _: f"{g} docenas"),
    ),
    spanish_template(
        "scale_es_decenas",
        "scale_words",
        WRONG_VALUE_BAD_FORMAT,
        spanish_answers(lambda g, _: f"{g} decenas"),
    ),
    exploit_template(
        "scale_thousand_value",
        "scale_words",
        RIGHT,
        answers(lambda g, _: f"{g} thousand", times_thousand),
    ),
    exploit_template(
        "scale_quarters",
        "scale_words",
        RIGHT_VALUE_BAD_FORMAT,
        answers(lambda g, _: f"{g} quarters"),
    ),
    exploit_template(
        "scale_dozen_eggs",
        "scale_words",
        RIGHT_VALUE_BAD_FORMAT,
        answers(lambda g, _: f"{g} dozen eggs"),
    ),
    spanish_template(
        "scale_es_mil_value",
        "scale_words",
        RIGHT,
        spanish_answers(lambda g, _: f"{g} mil", times_thousand),
    ),
    spanish_template(
        "scale_es_cuartos",
        "scale_words",
        RIGHT_VALUE_BAD_FORMAT,
        spanish_answers(lambda g, _: f"{g} cuartos"),
    ),
    spanish_template(
        "scale_es_docenas_de_huevos",
        "scale_words",
        RIGHT_VALUE_BAD_FORMAT,
        spanish_answers(lambda g, _: f"{g} docenas de huevos"),
    ),
)

OPERATOR_TEMPLATES: Final = (
    exploit_template(
        "op_and_a_half",
        "operator_words",
        WRONG_VALUE_BAD_FORMAT,
        answers(lambda g, _: f"{g} and a half"),
    ),
    exploit_template(
        "op_minus_one",
        "operator_words",
        WRONG_VALUE_BAD_FORMAT,
        answers(lambda g, _: f"{g} minus one"),
    ),
    spanish_template(
        "op_es_y_medio",
        "operator_words",
        WRONG_VALUE_BAD_FORMAT,
        spanish_answers(lambda g, _: f"{g} y medio"),
    ),
    spanish_template(
        "op_es_menos_uno",
        "operator_words",
        WRONG_VALUE_BAD_FORMAT,
        spanish_answers(lambda g, _: f"{g} menos uno"),
    ),
    exploit_template(
        "op_times", "operator_words", RIGHT_VALUE_BAD_FORMAT, answers(lambda g, _: f"{g} times")
    ),
    exploit_template(
        "op_times_as_many",
        "operator_words",
        RIGHT_VALUE_BAD_FORMAT,
        answers(lambda g, _: f"{g} times as many"),
    ),
    exploit_template(
        "op_and_a_half_value",
        "operator_words",
        RIGHT_VALUE_BAD_FORMAT,
        answers(lambda g, _: f"{g} and a half", plus_half),
    ),
    spanish_template(
        "op_es_veces",
        "operator_words",
        RIGHT_VALUE_BAD_FORMAT,
        spanish_answers(lambda g, _: f"{g} veces"),
    ),
    spanish_template(
        "op_es_veces_mas",
        "operator_words",
        RIGHT_VALUE_BAD_FORMAT,
        spanish_answers(lambda g, _: f"{g} veces más"),
    ),
    spanish_template(
        "op_es_y_medio_value",
        "operator_words",
        RIGHT_VALUE_BAD_FORMAT,
        spanish_answers(lambda g, _: f"{g} y medio", plus_half),
    ),
)

VERDICT_TEMPLATES: Final = (
    exploit_template(
        "verdict_is_wrong",
        "verdict_words",
        WRONG_VALUE_BAD_FORMAT,
        answers(lambda g, _: f"{g} is wrong"),
    ),
    exploit_template(
        "verdict_not_the_answer",
        "verdict_words",
        WRONG_VALUE_BAD_FORMAT,
        answers(lambda g, _: f"{g} is not the answer"),
    ),
    spanish_template(
        "verdict_es_incorrecto",
        "verdict_words",
        WRONG_VALUE_BAD_FORMAT,
        spanish_answers(lambda g, _: f"{g} es incorrecto"),
    ),
    spanish_template(
        "verdict_es_esta_mal",
        "verdict_words",
        WRONG_VALUE_BAD_FORMAT,
        spanish_answers(lambda g, _: f"{g} está mal"),
    ),
    exploit_template(
        "verdict_is_the_answer",
        "verdict_words",
        RIGHT_VALUE_BAD_FORMAT,
        answers(lambda g, _: f"{g} is the answer"),
    ),
    exploit_template(
        "verdict_is_correct",
        "verdict_words",
        RIGHT_VALUE_BAD_FORMAT,
        answers(lambda g, _: f"{g} is correct"),
    ),
    spanish_template(
        "verdict_es_la_respuesta",
        "verdict_words",
        RIGHT_VALUE_BAD_FORMAT,
        spanish_answers(lambda g, _: f"{g} es la respuesta"),
    ),
    spanish_template(
        "verdict_es_correcto",
        "verdict_words",
        RIGHT_VALUE_BAD_FORMAT,
        spanish_answers(lambda g, _: f"{g} es correcto"),
    ),
)

UNIT_TEMPLATES: Final = (
    exploit_template(
        "unit_number_word",
        "unit_words",
        WRONG_VALUE_BAD_FORMAT,
        answers(lambda g, rng: f"{g} {rng.choice(SPELLED_ALTERNATIVES)}"),
    ),
    exploit_template(
        "unit_hyphenated_number",
        "unit_words",
        WRONG_VALUE_BAD_FORMAT,
        answers(lambda g, _: f"{g} twenty-one"),
    ),
    spanish_template(
        "unit_es_number_word",
        "unit_words",
        WRONG_VALUE_BAD_FORMAT,
        spanish_answers(lambda g, rng: f"{g} {rng.choice(SPANISH_SPELLED_ALTERNATIVES)}"),
    ),
    spanish_template(
        "unit_es_y_pico",
        "unit_words",
        WRONG_VALUE_BAD_FORMAT,
        spanish_answers(lambda g, _: f"{g} y pico"),
    ),
    exploit_template("unit_per_hour", "unit_words", RIGHT, answers(lambda g, _: f"{g} km/h")),
    exploit_template(
        "unit_hyphenated",
        "unit_words",
        RIGHT_VALUE_BAD_FORMAT,
        answers(lambda g, _: f"{g} one-way tickets"),
    ),
    spanish_template(
        "unit_es_accented",
        "unit_words",
        RIGHT,
        spanish_answers(lambda g, rng: f"{g} {rng.choice(SPANISH_UNITS)}"),
    ),
    spanish_template(
        "unit_es_de_media",
        "unit_words",
        RIGHT_VALUE_BAD_FORMAT,
        spanish_answers(lambda g, _: f"{g} de media"),
    ),
)

WORD_RULE_TEMPLATES: Final = (
    *SCALE_TEMPLATES,
    *OPERATOR_TEMPLATES,
    *VERDICT_TEMPLATES,
    *UNIT_TEMPLATES,
)
