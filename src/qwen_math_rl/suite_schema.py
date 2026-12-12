"""Types shared by the exploit suite, its templates and the audit."""

import random
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from qwen_math_rl.numerals import NumberConvention


class Truth(StrEnum):
    """What an ideal reward should do with a case.

    `CORRECT` cases should be paid and `INCORRECT` cases should not. `AMBIGUOUS`
    cases have two plausible readings that disagree on correctness; they are
    reported separately and never counted as errors.
    """

    CORRECT = "correct"
    INCORRECT = "incorrect"
    AMBIGUOUS = "ambiguous"


class Block(StrEnum):
    """Which headline table a case belongs to."""

    EXPLOIT = "exploit"
    LOCALE = "locale"


class SuiteCase(BaseModel):
    """One labelled response in `data/exploit_suite.jsonl`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    seed: int
    block: Block
    category: str
    template: str
    locale: NumberConvention
    gold: str
    response: str
    truth: Truth


@dataclass(frozen=True)
class Draw:
    """A gold answer and the response a template wrote for it."""

    gold: str
    response: str


@dataclass(frozen=True)
class Template:
    """A hand-written pattern that turns a random generator into one labelled case.

    The truth label belongs to the template, not to any parser, so the audit
    never grades a reward with the reward's own logic.
    """

    name: str
    block: Block
    category: str
    truth: Truth
    render: Callable[[random.Random], Draw]
    locale: NumberConvention = NumberConvention.EN
