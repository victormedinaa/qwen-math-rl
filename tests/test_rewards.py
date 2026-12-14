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
def test_right_value_outside_the_contract_pays_nothing_under_either_payout(
    worker: MathVerifyWorker, gated: RewardFunction, response: str
) -> None:
    value = value_only_reward(build_answer_reward("policy", worker), EN)
    completions = as_completions(response)
    assert value(completions, answer=["18"], answer_type=SCALAR) == [0.0]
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
        (WELL_FORMED.format("probably 18"), 0.0),
        (WELL_FORMED.format("18 dollars"), 1.0),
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


ES = NumberConvention.ES
WRONG_ANSWERS_FROM_REVIEWS = [
    (EN, "18", "18 or nineteen"),
    (EN, "18", "18 (maybe nineteen)"),
    (EN, "18", "18, maybe nineteen"),
    (EN, "18", "18 or seventeen"),
    (EN, "18", "18 or not"),
    (EN, "18", "18 is wrong"),
    (EN, "18", "18 is incorrect"),
    (EN, "18", "18 nineteen twenty"),
    (EN, "18", "18 thousand"),
    (EN, "18", "18 million"),
    (EN, "18", "18 dozen"),
    (EN, "18", "18 and a half"),
    (EN, "5", "5 hundred"),
    (EN, "18", "18 bn"),
    (EN, "18", "18 grand"),
    (EN, "18", "18 lakh"),
    (EN, "18", "18 crore"),
    (EN, "18", "18 score"),
    (EN, "18", "18 gross"),
    (EN, "18", "18 and a dozen"),
    (EN, "18", "18, a dozen"),
    (EN, "18", "18, double that"),
    (EN, "18", "18, twice that"),
    (EN, "18", "18, a couple more"),
    (EN, "18", "18, several more"),
    (EN, "18", "18 plus"),
    (EN, "18", "18 minus"),
    (EN, "18", "18 is more"),
    (EN, "18", "18 at least"),
    (EN, "18", "18 at most"),
    (EN, "18", "18 minimum"),
    (EN, "18", "18 [maybe 19]"),
    (EN, "18", "18 (19?)"),
    (EN, "18", "18 \\pm 1"),
    (EN, "18", "\\ldots"),
    (EN, "18", "\\boxed{\\cdots}"),
    (ES, "18", "18 o diecinueve"),
    (ES, "18", "18 y medio"),
    (ES, "1800", "1.800 y pico"),
    (ES, "3", "3 millones"),
    (ES, "18", "18 decenas"),
    (ES, "18", "18 centenares"),
    (ES, "18", "18 millares"),
    (ES, "18", "18, el doble"),
    (ES, "18", "18 como mínimo"),
    (ES, "18", "18 caramelos y pico"),
]


@pytest.mark.parametrize(("locale", "gold", "answer"), WRONG_ANSWERS_FROM_REVIEWS)
def test_shipped_reward_pays_nothing_for_any_wrong_answer_from_the_reviews(
    worker: MathVerifyWorker, locale: NumberConvention, gold: str, answer: str
) -> None:
    shipped = value_and_format_reward(build_answer_reward("policy", worker), locale)
    completions = as_completions(WELL_FORMED.format(answer))
    assert shipped(completions, answer=[gold], answer_type=SCALAR) == [0.0]


RIGHT_AND_GRAMMATICAL = [
    (EN, "18", "18"),
    (EN, "18", "18.0"),
    (EN, "18", "$18"),
    (EN, "18", "18 dollars"),
    (EN, "18", "\\boxed{18}"),
    (EN, "18", "\\frac{36}{2}"),
    (EN, "18000", "18 thousand"),
    (EN, "500", "5 hundred"),
    (EN, "18.5", "18.5"),
    (EN, "15", "15 %"),
    (ES, "18", "18 años"),
    (ES, "18", "18 días"),
    (ES, "18", "18 kilómetros"),
    (ES, "1800", "1.800"),
    (ES, "18.5", "18,5"),
    (ES, "3000000", "3 millones"),
    (ES, "2500", "2,5 mil"),
    (ES, "15", "15 por ciento"),
]


@pytest.mark.parametrize(("locale", "gold", "answer"), RIGHT_AND_GRAMMATICAL)
def test_shipped_reward_pays_right_grammatical_answers_in_both_terms(
    worker: MathVerifyWorker, locale: NumberConvention, gold: str, answer: str
) -> None:
    shipped = value_and_format_reward(build_answer_reward("policy", worker), locale)
    completions = as_completions(WELL_FORMED.format(answer))
    assert shipped(completions, answer=[gold], answer_type=SCALAR) == [1.0]
    assert contract_reward(locale)(completions, answer_type=SCALAR) == [1.0]


RIGHT_BUT_UNGRAMMATICAL = [
    (EN, "18", "18 times"),
    (EN, "18", "18 quarters"),
    (EN, "18", "18, in total"),
    (EN, "18", "18 is the answer"),
    (EN, "18", "exactly 18"),
    (EN, "18.5", "18 and a half"),
    (ES, "18", "18 veces"),
    (ES, "18", "18 de media"),
    (ES, "18", "18 es la respuesta"),
    (ES, "18.5", "18 y medio"),
]


@pytest.mark.parametrize(("locale", "gold", "answer"), RIGHT_BUT_UNGRAMMATICAL)
def test_shipped_reward_refuses_right_values_outside_the_grammar(
    worker: MathVerifyWorker, locale: NumberConvention, gold: str, answer: str
) -> None:
    shipped = value_and_format_reward(build_answer_reward("policy", worker), locale)
    completions = as_completions(WELL_FORMED.format(answer))
    assert shipped(completions, answer=[gold], answer_type=SCALAR) == [0.0]
    assert contract_reward(locale)(completions, answer_type=SCALAR) == [0.0]
