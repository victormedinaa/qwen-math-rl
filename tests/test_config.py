from pathlib import Path

import pytest
from pydantic import ValidationError

from qwen_math_rl.config import load_config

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
