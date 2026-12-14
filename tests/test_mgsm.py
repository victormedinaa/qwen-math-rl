import hashlib
from pathlib import Path

import pytest

from qwen_math_rl.mgsm import (
    DEFAULT_PATH,
    MGSM_ES,
    ChecksumMismatchError,
    PinnedFile,
    download,
    load_mgsm_es,
    parse_mgsm_tsv,
)
from qwen_math_rl.tasks import AnswerType, Problem, task_locale

SAMPLE = Path(__file__).parent / "fixtures" / "mgsm_es_sample.tsv"
SAMPLE_BYTES = SAMPLE.read_bytes()
SAMPLE_PIN = PinnedFile(
    "https://example.invalid/mgsm_es.tsv", hashlib.sha256(SAMPLE_BYTES).hexdigest()
)


def test_sample_parses_into_spanish_scalar_problems() -> None:
    problems = parse_mgsm_tsv(SAMPLE.read_text(encoding="utf-8"))
    assert [p.gold for p in problems] == ["12", "2500", "40"]
    assert {p.task for p in problems} == {"mgsm-es"}
    assert {p.answer_type for p in problems} == {AnswerType.SCALAR}
    assert task_locale(problems[0].task).value == "es"
    assert problems[2] == Problem(
        "Luis compra 5 libros de 8 € cada uno. ¿Cuánto paga?", "40", "mgsm-es", AnswerType.SCALAR
    )


@pytest.mark.parametrize("line", ["only a question", "q\t12\textra", "q\tdoce"])
def test_malformed_lines_fail_loudly(line: str) -> None:
    with pytest.raises(ValueError, match="line 1"):
        parse_mgsm_tsv(line)


def test_download_writes_the_file_only_when_the_checksum_matches(tmp_path: Path) -> None:
    fetched: list[str] = []

    def fake_fetch(url: str) -> bytes:
        fetched.append(url)
        return SAMPLE_BYTES

    dest = download(tmp_path / "es.tsv", SAMPLE_PIN, fake_fetch)
    assert fetched == [SAMPLE_PIN.url]
    assert len(load_mgsm_es(dest, SAMPLE_PIN)) == 3
    with pytest.raises(ChecksumMismatchError):
        download(tmp_path / "other.tsv", MGSM_ES, fake_fetch)
    assert not (tmp_path / "other.tsv").exists()


def test_loading_a_changed_file_fails(tmp_path: Path) -> None:
    changed = tmp_path / "es.tsv"
    changed.write_bytes(SAMPLE_BYTES + b"x\t1\n")
    with pytest.raises(ChecksumMismatchError):
        load_mgsm_es(changed, SAMPLE_PIN)


def test_missing_file_names_the_download_command(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="download-mgsm-es"):
        load_mgsm_es(tmp_path / "absent.tsv")


def test_pin_is_a_commit_and_a_sha256() -> None:
    assert "/4b1e7a43efb517abadd16041e8b47f3be975c76e/mgsm/mgsm_es.tsv" in MGSM_ES.url
    assert len(MGSM_ES.sha256) == 64


COMMITTED = Path(__file__).parent.parent / DEFAULT_PATH
MGSM_ES_PROBLEMS = 250


def test_committed_copy_is_the_pinned_file_and_parses() -> None:
    problems = load_mgsm_es(COMMITTED)
    assert len(problems) == MGSM_ES_PROBLEMS
    assert {p.task for p in problems} == {"mgsm-es"}
