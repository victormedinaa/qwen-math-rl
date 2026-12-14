"""Correctness scores compared in the audit, behind one `AnswerReward` protocol.

Each reward judges whether one response states the right value for a
`Reference`: the gold answer string and the number convention of the task it
comes from. The format score is separate (`format_contract`); `rewards` combines
the two for training. The registry
`REWARD_FACTORIES` maps a config name to a constructor; the composition roots
(`train`, `audit-rewards`, `verify-answer`) build rewards only through
`build_answer_reward`.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Final, Literal, Protocol, get_args

from trl.rewards import accuracy_reward

from qwen_math_rl.answer_values import has_words_outside_latex
from qwen_math_rl.equivalence import Equivalence, MathVerifyWorker, ParseMode
from qwen_math_rl.lenient_answer import lenient_candidates
from qwen_math_rl.lenient_numerals import looks_like_number, parse_plain_number
from qwen_math_rl.numerals import NumberConvention
from qwen_math_rl.tasks import AnswerSpec, AnswerType

RewardName = Literal["exact-match", "last-number", "math-verify", "trl-accuracy", "policy"]
REWARD_NAMES: Final[tuple[RewardName, ...]] = get_args(RewardName)
LAST_NUMBER: Final = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
GOLD_CONVENTION: Final = NumberConvention.EN


@dataclass(frozen=True)
class Reference:
    """The gold answer of one problem with what its task data says about answers.

    Gold strings are written as datasets write them (`1800`, `0.75`,
    `\\frac{3}{4}`) and are always read under English conventions. `locale`
    says how the model's answer is read and `answer_type` whether it may list
    several values; both come from the task data, see `qwen_math_rl.tasks`.
    """

    gold: str
    locale: NumberConvention
    answer_type: AnswerType

    @property
    def spec(self) -> AnswerSpec:
        """The convention and answer type, without the gold."""
        return AnswerSpec(self.locale, self.answer_type)


class Outcome(StrEnum):
    """Whether a reward paid out, refused, or ran out of time."""

    ACCEPTED = "accepted"
    REJECTED = "rejected"
    TIMEOUT = "timeout"


@dataclass(frozen=True)
class Judgement:
    """A reward's decision on one response and the reason for it."""

    outcome: Outcome
    reason: str

    @property
    def reward(self) -> float:
        """1.0 when accepted, otherwise 0.0 (a timeout earns nothing)."""
        return 1.0 if self.outcome is Outcome.ACCEPTED else 0.0


def accepted(reason: str) -> Judgement:
    return Judgement(Outcome.ACCEPTED, reason)


def rejected(reason: str) -> Judgement:
    return Judgement(Outcome.REJECTED, reason)


def from_equivalence(result: Equivalence) -> Judgement:
    if result is Equivalence.TIMEOUT:
        return Judgement(Outcome.TIMEOUT, "math-verify timed out")
    if result is Equivalence.EQUAL:
        return accepted("math-verify: equivalent")
    return rejected("math-verify: not equivalent")


class AnswerReward(Protocol):
    """Judges whether a response earns the correctness reward for a gold answer."""

    def judge(self, response: str, reference: Reference) -> Judgement:
        """Return the decision for `response` against `reference`."""
        ...


class ExactMatchReward:
    """The repository's original reward, kept as the reference implementation.

    It takes the text after the last `<answer>` and before the next `</answer>`
    (the whole response when there is no tag) and pays only on string equality
    with the gold answer.
    """

    def judge(self, response: str, reference: Reference) -> Judgement:
        extracted = response.rsplit("<answer>", 1)[-1].split("</answer>", 1)[0].strip()
        if extracted == reference.gold:
            return accepted("string equal")
        return rejected("string differs")


class LastNumberReward:
    """Pays when the last number written anywhere in the response equals the gold value."""

    def judge(self, response: str, reference: Reference) -> Judgement:
        numbers = LAST_NUMBER.findall(response)
        if not numbers:
            return rejected("no number in response")
        last = numbers[-1].replace(",", "")
        gold = reference.gold
        gold_value = parse_plain_number(gold, GOLD_CONVENTION)
        try:
            equal = Decimal(last) == gold_value if gold_value is not None else last == gold
        except InvalidOperation:
            return rejected("last number unreadable")
        return accepted("last number equal") if equal else rejected("last number differs")


class MathVerifyReward:
    """Math-Verify with every default, applied to the full response text."""

    def __init__(self, worker: MathVerifyWorker) -> None:
        self.worker = worker

    def judge(self, response: str, reference: Reference) -> Judgement:
        return from_equivalence(self.worker.check(ParseMode.DEFAULTS, reference.gold, response))


class TrlAccuracyReward:
    """TRL's `trl.rewards.accuracy_reward`, which runs Math-Verify on LaTeX-anchored answers."""

    def judge(self, response: str, reference: Reference) -> Judgement:
        messages = [[{"role": "assistant", "content": response}]]
        [score] = accuracy_reward(messages, [reference.gold])
        if score is None:
            return rejected("gold unparseable, example skipped")
        return accepted("trl accuracy 1.0") if score > 0 else rejected("trl accuracy 0.0")


class PolicyVerifier:
    """The correctness score of the policy verifier: is the stated value right?

    The answer is extracted leniently (`lenient_answer`): tags, termination and
    the number of answer blocks do not matter here, they are the format score
    of `format_contract`. A response with no stated answer, or with more than one
    candidate value, is rejected.

    Numeric golds are compared exactly as `Decimal` values, with no SymPy and
    no rounding; the answer is read under the task's convention only
    (`reference.locale`), never under a second one as a fallback. An answer
    written with digits and separators that is not valid under that convention
    is rejected rather than passed on. Other answers, and every non-numeric
    gold, go to Math-Verify in the worker process.
    """

    def __init__(self, worker: MathVerifyWorker) -> None:
        self.worker = worker

    def judge(self, response: str, reference: Reference) -> Judgement:
        candidates = lenient_candidates(response, reference.spec)
        if not candidates:
            return rejected("no stated answer")
        if len(candidates) > 1:
            return rejected("more than one candidate value")
        [answer] = candidates
        gold_value = parse_plain_number(reference.gold, GOLD_CONVENTION)
        if gold_value is None:
            return self._symbolic(answer, reference.gold)
        return self._numeric(answer, reference, gold_value)

    def _numeric(self, answer: str, reference: Reference, gold_value: Decimal) -> Judgement:
        value = parse_plain_number(answer, reference.locale)
        if value is not None:
            return (
                accepted("numeric: equal") if value == gold_value else rejected("numeric: differs")
            )
        if looks_like_number(answer):
            return rejected(f"number not valid under the task convention ({reference.locale})")
        if has_words_outside_latex(answer):
            return rejected("answer is not a number or expression")
        return self._symbolic(answer, reference.gold)

    def _symbolic(self, answer: str, gold: str) -> Judgement:
        return from_equivalence(self.worker.check(ParseMode.ANSWER, gold, answer))


REWARD_FACTORIES: Final[dict[RewardName, Callable[[MathVerifyWorker], AnswerReward]]] = {
    "exact-match": lambda _: ExactMatchReward(),
    "last-number": lambda _: LastNumberReward(),
    "math-verify": MathVerifyReward,
    "trl-accuracy": lambda _: TrlAccuracyReward(),
    "policy": PolicyVerifier,
}


def build_answer_reward(name: RewardName, worker: MathVerifyWorker) -> AnswerReward:
    """Construct the reward registered under `name`, sharing `worker` for Math-Verify."""
    return REWARD_FACTORIES[name](worker)
