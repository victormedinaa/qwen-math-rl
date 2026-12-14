import pytest

from qwen_math_rl.answer_grammar import parse_answer
from qwen_math_rl.config import DataConfig
from qwen_math_rl.numerals import NumberConvention
from qwen_math_rl.prompts import (
    ANSWER_EXAMPLES,
    SYSTEM_PROMPT,
    build_dataset,
    build_messages,
    gsm8k_final_answer,
)
from qwen_math_rl.tasks import AnswerSpec, AnswerType


def test_messages_are_deterministic() -> None:
    assert build_messages("2+2?") == build_messages("2+2?")
    assert build_messages("2+2?")[1] == {"role": "user", "content": "2+2?"}


@pytest.mark.parametrize(
    ("solution", "expected"),
    [("work\n#### 18", "18"), ("work\n#### 1,234", "1234"), ("a #### 3\nb #### 4", "4")],
)
def test_gsm8k_final_answer(solution: str, expected: str) -> None:
    assert gsm8k_final_answer(solution) == expected


def test_gsm8k_final_answer_requires_marker() -> None:
    with pytest.raises(ValueError, match="marker"):
        gsm8k_final_answer("no marker here")


def test_synthetic_dataset_is_reproducible_and_truncated() -> None:
    config = DataConfig(source="synthetic", max_examples=5)
    first, second = build_dataset(config), build_dataset(config)
    assert first.to_dict() == second.to_dict()
    assert len(first) == 5
    assert first["answer"][2] == "5"


@pytest.mark.parametrize("example", ANSWER_EXAMPLES)
def test_prompt_examples_are_grammatical(example: str) -> None:
    assert example in SYSTEM_PROMPT
    assert parse_answer(example, AnswerSpec(NumberConvention.EN, AnswerType.SCALAR)) is not None
