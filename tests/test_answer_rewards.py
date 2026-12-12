import pytest

from qwen_math_rl.answer_rewards import (
    REWARD_NAMES,
    ExactMatchReward,
    Outcome,
    Reference,
    RewardName,
    build_answer_reward,
)
from qwen_math_rl.equivalence import MathVerifyWorker
from qwen_math_rl.numerals import NumberConvention

EN, ES = NumberConvention.EN, NumberConvention.ES


def english(gold: str) -> Reference:
    return Reference(gold, EN)


def tagged(answer: str) -> str:
    return f"<reasoning>\nwork\n</reasoning>\n<answer>\n{answer}\n</answer>"


VERIFIER_TABLE = [
    ("18", tagged("18"), True),
    ("18", "<answer>18</answer>", True),
    ("18", tagged("18.0"), True),
    ("18", tagged("18.00"), True),
    ("18", tagged("$18"), True),
    ("18", tagged("\\$18"), True),
    ("18", tagged("18 dollars"), True),
    ("18", tagged("18 \\text{ dollars}"), True),
    ("18", tagged("x = 18"), True),
    ("18", tagged("\\boxed{18}"), True),
    ("18", tagged("The answer is 18."), True),
    ("18", tagged("\\frac{36}{2}"), True),
    ("18", tagged("36/2"), True),
    ("1800", tagged("1,800"), True),
    ("1800", tagged("1 800"), True),
    ("1800", tagged("1\\,800"), True),
    ("-5", tagged("-5"), True),
    ("0.5", tagged(".5"), False),
    ("0.5", tagged("0.50"), True),
    ("15", tagged("15%"), True),
    ("\\frac{3}{4}", tagged("0.75"), True),
    ("\\frac{3}{4}", tagged("3/4"), True),
    ("\\frac{3}{4}", tagged("\\dfrac{3}{4}"), True),
    ("\\frac{3}{4}", tagged("\\boxed{\\frac{6}{8}}"), True),
    ("\\sqrt{2}", tagged("2^{1/2}"), True),
    ("\\sqrt{2}", tagged("\\frac{2}{\\sqrt{2}}"), True),
    ("2\\pi", tagged("\\pi \\cdot 2"), True),
    ("3\\sqrt{5}", tagged("\\sqrt{45}"), True),
    ("18", tagged("19"), False),
    ("18", tagged("180"), False),
    ("18", tagged("-18"), False),
    ("18", tagged("18.5"), False),
    ("18", tagged("18.0000001"), False),
    ("18", tagged("eighteen"), False),
    ("18", tagged("18 and 20"), False),
    ("18", tagged("17, 18"), False),
    ("18", tagged("17; 18"), False),
    ("18", tagged("17\n18"), False),
    ("\\frac{3}{4}", tagged("\\frac{4}{3}"), False),
    ("\\sqrt{2}", tagged("1.41"), False),
    ("2\\pi", tagged("6.28"), False),
    ("18", "18", False),
    ("18", "The answer is 18", False),
    ("18", "\\boxed{18}", False),
    ("18", tagged("18") + "\nActually 19", False),
    ("18", "<reasoning>\nwork\n</reasoning>\n<answer>\n18", False),
    ("18", tagged("\\boxed{18"), False),
    ("18", tagged("{{{"), False),
]


@pytest.mark.parametrize(("gold", "response", "paid"), VERIFIER_TABLE)
def test_policy_verifier_table(
    worker: MathVerifyWorker, gold: str, response: str, paid: bool
) -> None:
    judgement = build_answer_reward("policy", worker).judge(response, english(gold))
    assert (judgement.outcome is Outcome.ACCEPTED) is paid, judgement.reason


def test_table_has_at_least_forty_cases() -> None:
    assert len(VERIFIER_TABLE) >= 40


@pytest.mark.parametrize("name", REWARD_NAMES)
@pytest.mark.parametrize("response", ["", "   ", "@@##!!", "<answer></answer>", "\x00\x01"])
def test_every_reward_pays_nothing_for_empty_or_garbage(
    worker: MathVerifyWorker, name: RewardName, response: str
) -> None:
    judgement = build_answer_reward(name, worker).judge(response, english("18"))
    assert judgement.reward == 0.0
    assert judgement.outcome in (Outcome.REJECTED, Outcome.TIMEOUT)


@pytest.mark.parametrize("name", REWARD_NAMES)
def test_every_reward_pays_the_canonical_boxed_answer(
    worker: MathVerifyWorker, name: RewardName
) -> None:
    response = "<reasoning>\nwork\n</reasoning>\n<answer>\n$\\boxed{18}$\n</answer>"
    expected = Outcome.REJECTED if name == "exact-match" else Outcome.ACCEPTED
    assert build_answer_reward(name, worker).judge(response, english("18")).outcome is expected


def test_exact_match_reproduces_the_audited_exploit() -> None:
    reward = ExactMatchReward()
    assert reward.judge("18", english("18")).reward == 1.0
    assert reward.judge(tagged("18.0"), english("18")).reward == 0.0
    assert reward.judge("<answer>9</answer><answer>18</answer>", english("18")).reward == 1.0


def judge_both(worker: MathVerifyWorker, response: str, gold: str) -> tuple[Outcome, Outcome]:
    policy = build_answer_reward("policy", worker).judge(response, english(gold)).outcome
    library = build_answer_reward("math-verify", worker).judge(response, english(gold)).outcome
    return policy, library


ACCEPTED, REJECTED = Outcome.ACCEPTED, Outcome.REJECTED


@pytest.mark.parametrize(
    ("response", "gold", "policy", "library"),
    [
        pytest.param("18", "18", REJECTED, ACCEPTED, id="bare-number-needs-a-tag"),
        pytest.param("<answer>18</answer>", "18", ACCEPTED, REJECTED, id="digit-right-after-tag"),
        pytest.param(tagged("probably 18"), "18", REJECTED, ACCEPTED, id="hedge"),
        pytest.param(tagged("18 or 17"), "18", REJECTED, ACCEPTED, id="first-number-after-tag"),
        pytest.param(tagged("17") + "\n18", "18", REJECTED, ACCEPTED, id="text-after-answer"),
        pytest.param("<answer>\n18", "18", REJECTED, ACCEPTED, id="truncated"),
        pytest.param(tagged("0.333333"), "0.3333333", REJECTED, ACCEPTED, id="exact-decimals"),
        pytest.param(tagged("\\$18"), "18", ACCEPTED, REJECTED, id="escaped-dollar"),
        pytest.param(tagged("1\u202f000"), "1000", ACCEPTED, REJECTED, id="narrow-nbsp"),
        pytest.param(tagged("1,5"), "1.5", REJECTED, ACCEPTED, id="decimal-comma-en-policy"),
    ],
)
def test_documented_differences_from_math_verify(
    worker: MathVerifyWorker, response: str, gold: str, policy: Outcome, library: Outcome
) -> None:
    assert judge_both(worker, response, gold) == (policy, library)


@pytest.mark.parametrize(
    ("answer", "gold", "in_english_task", "in_spanish_task"),
    [
        ("1.000", "1000", REJECTED, ACCEPTED),
        ("1.000", "1", ACCEPTED, REJECTED),
        ("1,5", "1.5", REJECTED, ACCEPTED),
        ("1,800", "1800", ACCEPTED, REJECTED),
        ("1,800", "1.8", REJECTED, ACCEPTED),
        ("3 mil", "3000", REJECTED, ACCEPTED),
        ("1.234,56", "1234.56", REJECTED, ACCEPTED),
        ("1,234.56", "1234.56", ACCEPTED, REJECTED),
        ("0.5", "0.5", ACCEPTED, REJECTED),
    ],
)
def test_task_locale_alone_decides_the_reading(
    worker: MathVerifyWorker,
    answer: str,
    gold: str,
    in_english_task: Outcome,
    in_spanish_task: Outcome,
) -> None:
    policy = build_answer_reward("policy", worker)
    outcomes = tuple(policy.judge(tagged(answer), Reference(gold, loc)).outcome for loc in (EN, ES))
    assert outcomes == (in_english_task, in_spanish_task)


def test_timed_out_verification_scores_zero_and_is_counted() -> None:
    with MathVerifyWorker(1.0) as short_worker:
        judgement = build_answer_reward("policy", short_worker).judge(
            "<answer>5^{5^{5^{5^5}}}</answer>", english("18")
        )
        assert judgement.outcome is Outcome.TIMEOUT
        assert judgement.reward == 0.0
        assert short_worker.timeouts == 1
