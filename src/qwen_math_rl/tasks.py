"""The datasets answers are scored for, and what each one says about its answers.

Two properties belong to the task, never to a single answer or to its gold:

- the number convention: `1,800` is 1800 in an English dataset and 1.8 in a
  Spanish one, and the answer alone cannot say which. GSM8K and MATH are
  English; MGSM-es is the Spanish split of MGSM.
- the answer type: whether the answer is one number, one mathematical
  expression, or a list of values. Only a declared `LIST` lets a comma separate
  values inside one answer; a gold that happens to contain a comma does not.

GSM8K and MGSM answers are integers, so their default type is `SCALAR`. MATH
publishes no answer-type metadata (its fields are problem, level, subject and
solution), so every MATH problem defaults to `EXPRESSION`; a problem whose
answer is a list must declare `LIST` in its task data.
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Literal

from qwen_math_rl.numerals import NumberConvention

TaskName = Literal["gsm8k", "math", "mgsm-es", "synthetic"]


class AnswerType(StrEnum):
    """What a correct answer to a problem is: one number, one expression, or several values."""

    SCALAR = "scalar"
    EXPRESSION = "expression"
    LIST = "list"


@dataclass(frozen=True)
class AnswerSpec:
    """How the answers of one problem are read: the task's number convention and answer type."""

    locale: NumberConvention
    answer_type: AnswerType


@dataclass(frozen=True)
class Problem:
    """One evaluation problem: its question, the gold as the dataset writes it, and its task."""

    question: str
    gold: str
    task: TaskName
    answer_type: AnswerType


TASK_LOCALES: Final[dict[TaskName, NumberConvention]] = {
    "gsm8k": NumberConvention.EN,
    "math": NumberConvention.EN,
    "mgsm-es": NumberConvention.ES,
    "synthetic": NumberConvention.EN,
}
TASK_ANSWER_TYPES: Final[dict[TaskName, AnswerType]] = {
    "gsm8k": AnswerType.SCALAR,
    "math": AnswerType.EXPRESSION,
    "mgsm-es": AnswerType.SCALAR,
    "synthetic": AnswerType.SCALAR,
}


def task_locale(task: TaskName) -> NumberConvention:
    """Return the number convention every answer of `task` is read under."""
    return TASK_LOCALES[task]


def default_answer_type(task: TaskName) -> AnswerType:
    """Return the answer type a problem of `task` has unless its data declares another."""
    return TASK_ANSWER_TYPES[task]
