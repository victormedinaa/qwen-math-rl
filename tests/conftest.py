from collections.abc import Iterator

import datasets.config
import huggingface_hub.constants
import pytest
from hypothesis import settings

from qwen_math_rl.equivalence import MathVerifyWorker

TEST_TIMEOUT_SECONDS = 5.0

settings.register_profile("untimed", deadline=None)
settings.load_profile("untimed")


@pytest.fixture(scope="session", autouse=True)
def hub_offline() -> Iterator[None]:
    """Run every test with the Hugging Face Hub in offline mode.

    `huggingface_hub` and `datasets` read `HF_HUB_OFFLINE` once at import, which
    happens during collection, so the fixture sets the variable for child
    processes and patches the constants both libraries already hold.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HF_HUB_OFFLINE", "1")
        patch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
        patch.setattr(datasets.config, "HF_HUB_OFFLINE", True)
        yield


@pytest.fixture(scope="session")
def worker() -> Iterator[MathVerifyWorker]:
    with MathVerifyWorker(TEST_TIMEOUT_SECONDS) as shared:
        yield shared
