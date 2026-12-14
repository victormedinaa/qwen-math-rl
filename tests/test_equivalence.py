import signal

import pytest

from qwen_math_rl.equivalence import Equivalence, MathVerifyWorker, ParseMode

SHORT_TIMEOUT_SECONDS = 2.0
NEVER_FINISHES = "5^{5^{5^{5^5}}}"


def test_slow_check_is_killed_counted_and_the_worker_restarts() -> None:
    """The tower's exponent alone has about 10^2184 digits, so the check can only end by a kill."""
    with MathVerifyWorker(SHORT_TIMEOUT_SECONDS) as worker:
        assert worker.check(ParseMode.ANSWER, "18", "18") is Equivalence.EQUAL
        first_process = worker._process
        assert first_process is not None
        assert worker.check(ParseMode.ANSWER, "18", NEVER_FINISHES) is Equivalence.TIMEOUT
        assert first_process.returncode == -signal.SIGKILL
        assert worker.check(ParseMode.ANSWER, "18", "\\frac{36}{2}") is Equivalence.EQUAL
        assert worker.check(ParseMode.ANSWER, "18", "\\frac{37}{2}") is Equivalence.DIFFERENT
        assert worker._process is not first_process
        assert worker.timeouts == 1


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
