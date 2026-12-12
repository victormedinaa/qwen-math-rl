import pytest

from qwen_math_rl.equivalence import Equivalence, MathVerifyWorker, ParseMode

SHORT_TIMEOUT_SECONDS = 1.0
TOWER = "5^{5^{5^{5^5}}}"


def test_slow_check_is_killed_counted_and_the_worker_restarts() -> None:
    with MathVerifyWorker(SHORT_TIMEOUT_SECONDS) as worker:
        assert worker.check(ParseMode.ANSWER, "18", TOWER) is Equivalence.TIMEOUT
        assert worker.timeouts == 1
        assert worker.check(ParseMode.ANSWER, "18", "\\frac{36}{2}") is Equivalence.EQUAL


@pytest.mark.parametrize(
    ("mode", "gold", "target", "expected"),
    [
        (ParseMode.ANSWER, "\\frac{1}{2}", "0.5", Equivalence.EQUAL),
        (ParseMode.ANSWER, "\\frac{1}{2}", "0.6", Equivalence.DIFFERENT),
        (ParseMode.DEFAULTS, "18", "so the answer is 18", Equivalence.EQUAL),
    ],
)
def test_worker_compares(
    worker: MathVerifyWorker, mode: ParseMode, gold: str, target: str, expected: Equivalence
) -> None:
    assert worker.check(mode, gold, target) is expected


def test_timeout_must_be_positive() -> None:
    with pytest.raises(ValueError, match="positive"):
        MathVerifyWorker(0)
