"""Types shared by the exploit suite, its templates and the audit."""

import random
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from qwen_math_rl.answer_rewards import Reference
from qwen_math_rl.tasks import AnswerType, TaskName, task_locale


class Truth(StrEnum):
    """The value label: whether the value the response states is right.

    The value is read leniently, whatever the form (see `lenient_answer`).
    `AMBIGUOUS` marks a locale-block answer whose string reads as a different
    value under the other convention; the task settles it, but the locale table
    reports these cases apart and never counts them as errors.
    """

    CORRECT = "correct"
    INCORRECT = "incorrect"
    AMBIGUOUS = "ambiguous"


class Compliance(StrEnum):
    """The format label: whether the response keeps the answer contract."""

    COMPLIANT = "compliant"
    VIOLATED = "violated"


@dataclass(frozen=True)
class Labels:
    """The two hand-assigned labels of a template: value and format."""

    value: Truth
    format: Compliance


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
    task: TaskName
    answer_type: AnswerType
    gold: str
    response: str
    value_label: Truth
    format_label: Compliance

    @property
    def reference(self) -> Reference:
        """The gold answer with the number convention of the task and the declared answer type."""
        return Reference(self.gold, task_locale(self.task), self.answer_type)


@dataclass(frozen=True)
class Draw:
    """A gold answer and the response a template wrote for it."""

    gold: str
    response: str


@dataclass(frozen=True)
class Template:
    """A hand-written pattern that turns a random generator into one labelled case.

    The labels belong to the template, not to any parser, so the audit never
    grades a reward with the reward's own logic. `answer_type` is declared with
    the task, as a dataset would declare it, never read off the gold.
    """

    name: str
    block: Block
    category: str
    labels: Labels
    render: Callable[[random.Random], Draw]
    task: TaskName
    answer_type: AnswerType
