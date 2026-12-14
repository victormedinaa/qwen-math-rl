"""Lexical tests on an answer that the lenient diagnostic uses; no reward uses them."""

import re
from typing import Final

LATEX_COMMAND: Final = re.compile(r"\\[A-Za-z]+")
LETTER: Final = re.compile(r"[A-Za-z]")


def has_words_outside_latex(answer: str) -> bool:
    """True when a letter is left once LaTeX commands such as `\\frac` are removed."""
    return LETTER.search(LATEX_COMMAND.sub("", answer)) is not None
