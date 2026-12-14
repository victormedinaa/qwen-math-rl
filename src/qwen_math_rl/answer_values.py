"""Whether a committed answer states a value of the type its task declares.

The answer contract pays nothing for an answer that holds no value: a
placeholder (`TBD`, `N/A`, `...`, `\\ldots`, `\\square`, `[final answer]`,
`\\text{to be determined}`) or text that cannot be read as a value of the
declared `AnswerType`:

- `SCALAR`: a plain number under the task's convention (`1,800`, `18 dollars`,
  `x = 18`, `15 %`, `2,5 mil` in Spanish), or a numeric expression with no
  words left once LaTeX commands are removed (`\\frac{36}{2}`, `36/2`). A
  digit string that is not valid under the convention (`1,5` in English,
  `0.5` in Spanish) is not a value.
- `EXPRESSION`: anything with a digit or a LaTeX command (`\\sqrt{2}`,
  `\\text{Monday}`), or a formula in single-letter variables (`x`, `a+b`).
  A bare word (`even`, `see above`) is not; textual answers need `\\text{}`.
- `LIST`: every top-level comma-separated element is an `EXPRESSION` value.

The check is syntactic. Whether the value is right is the correctness score's
job.
"""

import re
from typing import Final

from qwen_math_rl.answer_candidates import VALUE_MARK, split_top_level_commas
from qwen_math_rl.lenient_numerals import (
    looks_like_number,
    normalise_number_text,
    parse_plain_number,
)
from qwen_math_rl.numerals import NumberConvention
from qwen_math_rl.tasks import AnswerSpec, AnswerType

PLACEHOLDER: Final = re.compile(
    r"tbd|tba|n/?a|n\.a\.|unknown|answer|final answer|\.{2,}|…|\[[a-z ]*\]|"
    r"to be determined|i do(?: not|n't) know|"
    r"(?:\\(?:ldots|cdots|dots[bc]?|vdots|square|blacksquare|Box)\s*)+",
    re.IGNORECASE,
)
LATEX_COMMAND: Final = re.compile(r"\\[A-Za-z]+")
LETTER: Final = re.compile(r"[A-Za-z]")
SINGLE_LETTER_FORMULA: Final = re.compile(r"[A-Za-z](?:\s*[-+*/^=<>]\s*[A-Za-z0-9]+)*")


def is_placeholder(answer: str) -> bool:
    """True for `TBD`, `N/A`, `...`, `\\ldots`, `\\square` and the like, also inside `\\text{}`."""
    return PLACEHOLDER.fullmatch(normalise_number_text(answer).rstrip(".:").strip()) is not None


def has_words_outside_latex(answer: str) -> bool:
    """True when a letter is left once LaTeX commands such as `\\frac` are removed."""
    return LETTER.search(LATEX_COMMAND.sub("", answer)) is not None


def is_scalar(answer: str, locale: NumberConvention) -> bool:
    """A plain number under `locale`, or a numeric expression with no word in it."""
    if parse_plain_number(answer, locale) is not None:
        return True
    if looks_like_number(answer):
        return False
    words_left = has_words_outside_latex(normalise_number_text(answer))
    return VALUE_MARK.search(answer) is not None and not words_left


def is_expression(answer: str) -> bool:
    """A digit or LaTeX command, or a formula in single-letter variables."""
    text = answer.strip()
    return VALUE_MARK.search(text) is not None or SINGLE_LETTER_FORMULA.fullmatch(text) is not None


def states_a_value(answer: str, spec: AnswerSpec) -> bool:
    """True when `answer` is not a placeholder and reads as a value of `spec.answer_type`."""
    if is_placeholder(answer):
        return False
    if spec.answer_type is AnswerType.SCALAR:
        return is_scalar(answer, spec.locale)
    if spec.answer_type is AnswerType.LIST:
        return all(is_expression(element) for element in split_top_level_commas(answer))
    return is_expression(answer)
