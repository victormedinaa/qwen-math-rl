"""The Spanish split of MGSM: the committed, checksummed copy and its parser.

MGSM (Shi et al., 2022, arXiv:2210.03057) is the 250 GSM8K test problems
translated by human annotators into ten languages. The authoritative copy is
`mgsm/mgsm_es.tsv` in the `google-research/url-nlp` repository, released under
CC BY 4.0. The file is pinned to the last commit that changed it and checked
against its SHA-256, so a changed upstream file fails loudly instead of
changing results. The file has no header; each line is `question<TAB>answer`,
and four answers group thousands with an English comma (`2,125`), which is
removed as the GSM8K loader does. Every problem gets the MGSM-es task, so its
answers are read with Spanish conventions, and the task's answer type, `scalar`.

The file is committed unchanged as `data/mgsm_es.tsv`, with its attribution
in `data/ATTRIBUTION.md`, and `load_mgsm_es` reads it by default. The
downloader `download-mgsm-es` is an optional refresh from the pinned commit.
"""

import argparse
import hashlib
import logging
import sys
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from qwen_math_rl.numerals import NumberConvention, read_number
from qwen_math_rl.tasks import Problem, TaskName, default_answer_type

LOGGER = logging.getLogger(__name__)
TASK: Final[TaskName] = "mgsm-es"
DOWNLOAD_TIMEOUT_SECONDS: Final = 30.0
DEFAULT_PATH: Final = Path("data/mgsm_es.tsv")
FIELDS_PER_LINE: Final = 2

Fetch = Callable[[str], bytes]


class ChecksumMismatchError(ValueError):
    """The downloaded or cached file is not the pinned one."""


@dataclass(frozen=True)
class PinnedFile:
    """A file at a fixed URL with the SHA-256 its bytes must have."""

    url: str
    sha256: str


MGSM_ES_COMMIT: Final = "4b1e7a43efb517abadd16041e8b47f3be975c76e"
MGSM_ES: Final = PinnedFile(
    url=f"https://raw.githubusercontent.com/google-research/url-nlp/{MGSM_ES_COMMIT}/mgsm/mgsm_es.tsv",
    sha256="5bd27ebdf00140cec845c5298dc17715f5cd57d8edda6df1976db40bf3f0750a",
)


def verify_checksum(data: bytes, pinned: PinnedFile) -> None:
    """Raise `ChecksumMismatchError` unless `data` hashes to `pinned.sha256`."""
    digest = hashlib.sha256(data).hexdigest()
    if digest != pinned.sha256:
        raise ChecksumMismatchError(f"{pinned.url}: sha256 {digest}, expected {pinned.sha256}")


def fetch_url(url: str) -> bytes:
    """Download `url` over HTTPS."""
    with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
        body: bytes = response.read()
    return body


def download(dest: Path, pinned: PinnedFile = MGSM_ES, fetch: Fetch = fetch_url) -> Path:
    """Fetch `pinned`, check its SHA-256 and write it to `dest`.

    Raises
    ------
    ChecksumMismatchError
        If the fetched bytes are not the pinned file; nothing is written.
    """
    data = fetch(pinned.url)
    verify_checksum(data, pinned)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return dest


def parse_line(line: str, number: int) -> Problem:
    """One `question<TAB>answer` line as a problem; the answer must be an English number."""
    fields = line.split("\t")
    if len(fields) != FIELDS_PER_LINE:
        raise ValueError(f"line {number}: expected {FIELDS_PER_LINE} tab-separated fields")
    question, answer = (field.strip() for field in fields)
    gold = answer.replace(",", "")
    if read_number(gold, NumberConvention.EN) is None:
        raise ValueError(f"line {number}: answer {answer!r} is not a number")
    return Problem(question, gold, TASK, default_answer_type(TASK))


def parse_mgsm_tsv(text: str) -> list[Problem]:
    """Parse the MGSM TSV format; blank lines are skipped.

    Raises
    ------
    ValueError
        If a line does not have two fields or its answer is not a number.
    """
    return [parse_line(line, n) for n, line in enumerate(text.splitlines(), 1) if line.strip()]


def load_mgsm_es(path: Path = DEFAULT_PATH, pinned: PinnedFile = MGSM_ES) -> list[Problem]:
    """Read the Spanish split, the committed copy by default, after checking its SHA-256.

    Raises
    ------
    FileNotFoundError
        If `path` does not exist; `download-mgsm-es` restores it.
    ChecksumMismatchError
        If the file is not the pinned one.
    """
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run `uv run download-mgsm-es --out {path}`")
    data = path.read_bytes()
    verify_checksum(data, pinned)
    return parse_mgsm_tsv(data.decode("utf-8"))


def main(argv: list[str] | None = None) -> None:
    """CLI `download-mgsm-es`: fetch the pinned MGSM Spanish split and check it."""
    parser = argparse.ArgumentParser(
        description="Refresh the committed MGSM-es copy (CC BY 4.0, Shi et al. 2022) from its "
        "pinned commit; the SHA-256 must match."
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_PATH, help="Destination TSV path.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        path = download(args.out)
    except ChecksumMismatchError as error:
        sys.exit(str(error))
    LOGGER.info("wrote %d problems to %s", len(load_mgsm_es(path)), path)
