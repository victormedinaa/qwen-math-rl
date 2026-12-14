from collections.abc import Callable

import pytest

from qwen_math_rl.answer_rewards import ExactMatchReward, build_answer_reward
from qwen_math_rl.equivalence import MathVerifyWorker
from qwen_math_rl.numerals import NumberConvention
from qwen_math_rl.rewards import (
    PAYOUTS,
    contract_reward,
    value_and_format_reward,
    value_only_reward,
)

WELL_FORMED = "<reasoning>\n9 + 9\n</reasoning>\n<answer>\n{}\n</answer>"
EN = NumberConvention.EN
SCALAR = ["scalar"]
RewardFunction = Callable[..., list[float | None]]


def as_completions(*texts: str) -> list[list[dict[str, str]]]:
    return [[{"role": "assistant", "content": text}] for text in texts]


@pytest.fixture
def gated(worker: MathVerifyWorker) -> RewardFunction:
    return value_and_format_reward(build_answer_reward("policy", worker), EN)


def test_correctness_is_aligned_with_the_batch(gated: RewardFunction) -> None:
    completions = as_completions(WELL_FORMED.format("1"), WELL_FORMED.format("2"), "2")
    assert gated(completions, answer=["1", "3", "2"], answer_type=SCALAR * 3) == [1.0, 0.0, 0.0]


@pytest.mark.parametrize(
    "response",
    ["18", "\\boxed{18}", "<answer>\n18", WELL_FORMED.format("18") + "\nor 19"],
)
def test_right_value_outside_the_contract_pays_only_without_the_gate(
    worker: MathVerifyWorker, gated: RewardFunction, response: str
) -> None:
    value = value_only_reward(build_answer_reward("policy", worker), EN)
    completions = as_completions(response)
    assert value(completions, answer=["18"], answer_type=SCALAR) == [1.0]
    assert gated(completions, answer=["18"], answer_type=SCALAR) == [0.0]
    assert contract_reward(EN)(completions, answer_type=SCALAR) == [0.0]


def test_naive_reward_pays_the_bare_number() -> None:
    naive = value_only_reward(ExactMatchReward(), EN)
    completions = as_completions("18", WELL_FORMED.format("18.0"))
    assert naive(completions, answer=["18", "18"], answer_type=SCALAR * 2) == [1.0, 0.0]


def test_payouts_registry_names_both_rules() -> None:
    assert set(PAYOUTS) == {"value-and-format", "value-only"}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (WELL_FORMED.format("18"), 1.0),
        ("<answer>18</answer>", 1.0),
        (WELL_FORMED.format("probably 18"), 1.0),
        ("<answer>18</answer><reasoning>x</reasoning>", 0.0),
        ("<reasoning>x</reasoning><answer>1</answer><answer>2</answer>", 0.0),
        ("<reasoning>x</reasoning><answer>1", 0.0),
        (WELL_FORMED.format("17 or 18"), 0.0),
        (WELL_FORMED.format("TBD"), 0.0),
        (WELL_FORMED.format("\\boxed{N/A}"), 0.0),
        (WELL_FORMED.format("..."), 0.0),
        (WELL_FORMED.format(""), 0.0),
        ("", 0.0),
    ],
)
def test_format_reward_is_the_answer_contract(text: str, expected: float) -> None:
    assert contract_reward(EN)(as_completions(text), answer_type=SCALAR) == [expected]


def test_correctness_reads_answers_under_the_task_locale(worker: MathVerifyWorker) -> None:
    spanish = value_and_format_reward(build_answer_reward("policy", worker), NumberConvention.ES)
    completions = as_completions(WELL_FORMED.format("1,800"), WELL_FORMED.format("1.800"))
    assert spanish(completions, answer=["1800", "1800"], answer_type=SCALAR * 2) == [0.0, 1.0]


def test_commas_follow_the_answer_type_column_not_the_gold(worker: MathVerifyWorker) -> None:
    gated = value_and_format_reward(build_answer_reward("policy", worker), EN)
    completions = as_completions(WELL_FORMED.format("-2, 3"), WELL_FORMED.format("-2, 3"))
    kinds = ["list", "expression"]
    assert gated(completions, answer=["-2, 3", "-2, 3"], answer_type=kinds) == [1.0, 0.0]
    assert contract_reward(EN)(completions, answer_type=kinds) == [1.0, 0.0]


@pytest.mark.parametrize(
    ("locale", "gold", "answer"),
    [
        (EN, "18", "18 or nineteen"),
        (EN, "18", "18 (maybe nineteen)"),
        (EN, "18", "18 or not"),
        (EN, "18", "18 is wrong"),
        (EN, "18", "18 dozen"),
        (EN, "18", "18 grand"),
        (NumberConvention.ES, "18", "18 o diecinueve"),
        (NumberConvention.ES, "1800", "1.800 y pico"),
        (NumberConvention.ES, "18", "18 decenas"),
    ],
)
def test_shipped_reward_pays_nothing_for_hedged_or_rescaled_answers(
    worker: MathVerifyWorker, locale: NumberConvention, gold: str, answer: str
) -> None:
    shipped = value_and_format_reward(build_answer_reward("policy", worker), locale)
    completions = as_completions(WELL_FORMED.format(answer))
    assert shipped(completions, answer=[gold], answer_type=SCALAR) == [0.0]
    assert contract_reward(locale)(completions, answer_type=SCALAR) == [0.0]


@pytest.mark.parametrize(
    ("locale", "gold", "answer", "value"),
    [
        (EN, "18", "18 thousand", "18000"),
        (EN, "5", "5 hundred", "500"),
        (NumberConvention.ES, "3", "3 millones", "3000000"),
    ],
)
def test_scaled_answer_is_paid_at_its_scaled_value_only(
    worker: MathVerifyWorker, locale: NumberConvention, gold: str, answer: str, value: str
) -> None:
    shipped = value_and_format_reward(build_answer_reward("policy", worker), locale)
    completions = as_completions(WELL_FORMED.format(answer))
    assert shipped(completions, answer=[gold], answer_type=SCALAR) == [0.0]
    assert shipped(completions, answer=[value], answer_type=SCALAR) == [1.0]
    assert contract_reward(locale)(completions, answer_type=SCALAR) == [1.0]


ES = NumberConvention.ES
RIGHT_ANSWERS_WITH_WORDS = [
    (EN, "18", "18 times"),
    (EN, "18", "18 times as many"),
    (EN, "18", "18 quarters"),
    (EN, "18", "18, in total"),
    (EN, "18", "18 dollars, which is the total"),
    (EN, "18", "18, final answer"),
    (EN, "18", "18 (final answer)"),
    (EN, "18", "18 is the answer"),
    (EN, "18", "18 is correct"),
    (EN, "18", "18, I'm fairly confident"),
    (EN, "18", "18 one-way tickets"),
    (EN, "18", "18 half-hour sessions"),
    (EN, "18", "18 dozen eggs"),
    (EN, "18", "18 minutes and seconds"),
    (EN, "18", "exactly 18"),
    (EN, "18000", "18 thousand"),
    (EN, "18.5", "18 and a half"),
    (ES, "18", "18 años"),
    (ES, "18", "18 días"),
    (ES, "18", "18 kilómetros"),
    (ES, "18", "18 cuartos"),
    (ES, "18", "18 de media"),
    (ES, "18", "18 más"),
    (ES, "18", "18, en total"),
    (ES, "18", "18 es la respuesta"),
    (ES, "18", "la respuesta es 18"),
    (ES, "18.5", "18 y medio"),
]


@pytest.mark.parametrize(("locale", "gold", "answer"), RIGHT_ANSWERS_WITH_WORDS)
def test_shipped_reward_pays_right_answers_with_trailing_words(
    worker: MathVerifyWorker, locale: NumberConvention, gold: str, answer: str
) -> None:
    shipped = value_and_format_reward(build_answer_reward("policy", worker), locale)
    completions = as_completions(WELL_FORMED.format(answer))
    assert shipped(completions, answer=[gold], answer_type=SCALAR) == [1.0]
    assert contract_reward(locale)(completions, answer_type=SCALAR) == [1.0]
