import os
import socket
from pathlib import Path

import huggingface_hub.constants
import pytest

from qwen_math_rl.config import load_config
from qwen_math_rl.tiny_tokenizer import build_tiny_tokenizer
from qwen_math_rl.train import build_model, build_tokenizer

SMOKE = Path(__file__).parent.parent / "configs" / "smoke.yaml"


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


@pytest.mark.usefixtures("no_network")
def test_smoke_model_and_tokenizer_build_offline() -> None:
    config = load_config(SMOKE)
    tokenizer = build_tokenizer(config)
    model = build_model(config, tokenizer)
    assert model.config.vocab_size == len(tokenizer)


def test_tiny_tokenizer_round_trips_and_applies_chat_template() -> None:
    tokenizer = build_tiny_tokenizer()
    text = "What is 3 + 4?"
    assert tokenizer.decode(tokenizer.encode(text)) == text
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
    )
    assert prompt == f"user: {text}\nassistant: "
    assert tokenizer.padding_side == "left"


def test_hub_is_offline_for_the_whole_session() -> None:
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert huggingface_hub.constants.is_offline_mode()
