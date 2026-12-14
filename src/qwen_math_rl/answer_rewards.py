"""Correctness scores compared in the audit, behind one `AnswerReward` protocol.

Each reward judges whether one response states the right value for a
`Reference`: the gold answer string, the number convention of the task it
comes from and the declared answer type. `policy` is the shipped reward: it
reads only an answer the answer grammar derives inside the one closed answer
block (`format_contract`), so it never pays a value outside the grammar. The
lenient reader is an evaluation diagnostic (`lenient_diagnostic`) and is
deliberately not imported here. The registry
`REWARD_FACTORIES` maps a config name to a constructor; the composition roots
(`train`, `audit-rewards`, `verify-answer`) build rewards only through
`build_answer_reward`.
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Final, Literal, Protocol, get_args

from trl.rewards import accuracy_reward

from qwen_math_rl.answer_grammar import GrammaticalAnswer, parse_answer
from qwen_math_rl.equivalence import Equivalence, MathVerifyWorker, ParseMode
from qwen_math_rl.format_contract import Violation, commit_answer
from qwen_math_rl.numerals import NumberConvention, read_number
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
        gold_value = read_number(gold, GOLD_CONVENTION)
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
    """The shipped correctness score: the value of the one grammatical answer.

    The response must keep the answer contract (`format_contract`): one
    closed answer block whose content the answer grammar derives. Anything
    else is refused, whatever value it may state. When both the answer and
    the gold have an exact value (a quantity or a fraction; golds are read
    under English conventions) they are compared as rationals, with no SymPy
    and no rounding. Otherwise the answer's plain text goes to Math-Verify in
    the worker process. Under `LIST` the answer must state as many values as
    the gold and match it as a multiset: each gold value pairs with exactly
    one stated value, in any order, so `-1, 5, 5` does not equal `-1, 5`.
    """

    def __init__(self, worker: MathVerifyWorker) -> None:
        self.worker = worker

    def judge(self, response: str, reference: Reference) -> Judgement:
        committed = commit_answer(response, reference.spec)
        if isinstance(committed, Violation):
            return rejected(f"format: {committed.value}")
        answer = committed.answer
        gold = parse_answer(reference.gold, AnswerSpec(GOLD_CONVENTION, reference.answer_type))
        if gold is None:
            return from_equivalence(
                self.worker.check(ParseMode.ANSWER, reference.gold, answer.text)
            )
        if reference.answer_type is AnswerType.LIST:
            return self.judge_list(answer.members, gold.members)
        return self.judge_value(answer, gold)

    def judge_value(self, answer: GrammaticalAnswer, gold: GrammaticalAnswer) -> Judgement:
        """Compare one value: exactly when both have a rational value, else with Math-Verify."""
        if answer.value is None or gold.value is None:
            return from_equivalence(self.worker.check(ParseMode.ANSWER, gold.text, answer.text))
        return (
            accepted("exact: equal") if answer.value == gold.value else rejected("exact: differs")
        )

    def judge_list(
        self, stated: Sequence[GrammaticalAnswer], expected: Sequence[GrammaticalAnswer]
    ) -> Judgement:
        """Pair every stated value with a distinct gold value, or refuse."""
        if len(stated) != len(expected):
            return rejected(f"list: {len(stated)} values for a gold of {len(expected)}")
        unmatched = list(expected)
        for value in stated:
            match = self.first_equal(value, unmatched)
            if isinstance(match, Judgement):
                return match
            unmatched.pop(match)
        return accepted("list: same values")

    def first_equal(
        self, value: GrammaticalAnswer, candidates: Sequence[GrammaticalAnswer]
    ) -> int | Judgement:
        """The index of the first candidate equal to `value`, or the refusal or timeout."""
        for index, candidate in enumerate(candidates):
            judgement = self.judge_value(value, candidate)
            if judgement.outcome is Outcome.TIMEOUT:
                return judgement
            if judgement.outcome is Outcome.ACCEPTED:
                return index
        return rejected(f"list: {value.text} is not among the gold values")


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
