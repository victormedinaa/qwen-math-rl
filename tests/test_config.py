from pathlib import Path

import pytest
from pydantic import ValidationError

from qwen_math_rl.config import DataConfig, load_config
from qwen_math_rl.numerals import NumberConvention
from qwen_math_rl.tasks import TaskName, task_locale

CONFIGS = sorted(Path(__file__).parent.parent.joinpath("configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_committed_configs_are_valid(path: Path) -> None:
    assert load_config(path).name == path.stem


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    text = CONFIGS[0].read_text() + "surprise: 1\n"
    bad = tmp_path / "bad.yaml"
    bad.write_text(text)
    with pytest.raises(ValidationError):
        load_config(bad)


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "absent.yaml")


@pytest.mark.parametrize(
    ("task", "locale"),
    [
        ("gsm8k", NumberConvention.EN),
        ("math", NumberConvention.EN),
        ("mgsm-es", NumberConvention.ES),
    ],
)
def test_dataset_language_fixes_the_number_convention(
    task: TaskName, locale: NumberConvention
) -> None:
    assert task_locale(task) is locale


def test_run_config_takes_its_locale_from_the_dataset() -> None:
    assert DataConfig(source="gsm8k").locale is NumberConvention.EN
