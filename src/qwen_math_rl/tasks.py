"""The datasets answers are scored for, and the number convention each one implies.

The convention belongs to the task, never to a single answer: `1,800` is 1800
in an English dataset and 1.8 in a Spanish one, and the answer alone cannot
say which. GSM8K and MATH are English; MGSM-es is the Spanish split of MGSM.
"""

from typing import Final, Literal

from qwen_math_rl.numerals import NumberConvention

TaskName = Literal["gsm8k", "math", "mgsm-es", "synthetic"]
TASK_LOCALES: Final[dict[TaskName, NumberConvention]] = {
    "gsm8k": NumberConvention.EN,
    "math": NumberConvention.EN,
    "mgsm-es": NumberConvention.ES,
    "synthetic": NumberConvention.EN,
}


def task_locale(task: TaskName) -> NumberConvention:
    """Return the number convention every answer of `task` is read under."""
    return TASK_LOCALES[task]
