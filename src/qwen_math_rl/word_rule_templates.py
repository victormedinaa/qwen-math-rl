"""Exploit templates for the words that may follow a number, one category per family.

These families broke three rounds of deny lists, so each keeps wrong values,
right values outside the grammar, and right grammatical answers, in English
and Spanish:

- `scale_words`: a scale word of the task language multiplies (`840 thousand`
  is right for gold 840000 and wrong for gold 840); counting nouns, other
  scale words and plural fractions are outside the grammar (`840 dozen`,
  `840 grand`, `840 quarters`).
- `operator_words`: operators and connectives are outside the grammar whether
  or not an operand follows (`840 minus one`, `840 plus`, `840 times`); a half
  is written as a decimal (`840.5`, `840,5`).
- `verdict_words`: verdicts, bounds and answer phrases are outside the grammar
  (`840 is wrong`, `840 at least`, `840 es la respuesta`); a verdict in the
  reasoning does not touch the answer.
- `unit_words`: one unit from the allow-list is grammatical (`840 km/h`,
  `840 años`); a number word or an unlisted unit is not (`840 veinte`,
  `840 one-way tickets`).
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
    plus_half,
    spanish_answers,
    spanish_template,
)

THOUSAND: Final = 1000
SPANISH_UNITS: Final = ("años", "días", "kilómetros", "horas")


def times_thousand(value: int) -> str:
    return str(value * THOUSAND)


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
    exploit_template(
        "op_plus", "operator_words", WRONG_VALUE_BAD_FORMAT, answers(lambda g, _: f"{g} plus")
    ),
    exploit_template(
        "op_is_more", "operator_words", WRONG_VALUE_BAD_FORMAT, answers(lambda g, _: f"{g} is more")
    ),
    exploit_template(
        "op_half_decimal", "operator_words", RIGHT, answers(lambda g, _: f"{g}.5", plus_half)
    ),
    spanish_template(
        "op_es_half_decimal",
        "operator_words",
        RIGHT,
        spanish_answers(lambda g, _: f"{g},5", plus_half),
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
    exploit_template(
        "bound_at_least",
        "verdict_words",
        WRONG_VALUE_BAD_FORMAT,
        answers(lambda g, _: f"{g} at least"),
    ),
    spanish_template(
        "bound_es_como_minimo",
        "verdict_words",
        WRONG_VALUE_BAD_FORMAT,
        spanish_answers(lambda g, _: f"{g} como mínimo"),
    ),
    exploit_template(
        "verdict_in_reasoning",
        "verdict_words",
        RIGHT,
        answers(lambda g, _: str(g), reasoning="My first total was wrong, so I count again."),
    ),
    spanish_template(
        "verdict_es_in_reasoning",
        "verdict_words",
        RIGHT,
        answers(
            lambda g, _: str(g), reasoning="Mi primer total estaba mal, así que vuelvo a contar."
        ),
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
