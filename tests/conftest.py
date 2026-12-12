from collections.abc import Iterator

import pytest

from qwen_math_rl.equivalence import MathVerifyWorker

TEST_TIMEOUT_SECONDS = 5.0


@pytest.fixture(scope="session")
def worker() -> Iterator[MathVerifyWorker]:
    with MathVerifyWorker(TEST_TIMEOUT_SECONDS) as shared:
        yield shared
