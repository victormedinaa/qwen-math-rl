"""Lenient value reading, an evaluation diagnostic that no reward uses.

The shipped reward pays only answers the answer grammar derives
(`answer_grammar`). This diagnostic asks a looser question: would a reader who
ignores the format find the right value? It reads the answer from any
`<answer>` block, closed or cut off, else a `\\boxed{}`, else a bare answer
(`lenient_answer`), ignores hedge words and commentary, reads words after a
number by the rules of `lenient_numerals`, and refuses an answer with more than
one candidate value. The audit reports it as its own column so that a right
value refused for its form can be told apart from a wrong value. It must never
become a reward: `rewards` and `answer_rewards` do not import it, and a test
checks that.
"""

import re
from decimal import Decimal
from typing import Final

from qwen_math_rl.answer_rewards import (
    Judgement,
    Reference,
    accepted,
    from_equivalence,
    rejected,
)
from qwen_math_rl.equivalence import MathVerifyWorker, ParseMode
from qwen_math_rl.lenient_answer import lenient_candidates
from qwen_math_rl.lenient_numerals import looks_like_number, parse_plain_number
from qwen_math_rl.numerals import NumberConvention

DIAGNOSTIC_COLUMN: Final = "lenient (diagnostic)"
LATEX_COMMAND: Final = re.compile(r"\\[A-Za-z]+")
LETTER: Final = re.compile(r"[A-Za-z]")


def has_words_outside_latex(answer: str) -> bool:
    """True when a letter is left once LaTeX commands such as `\\frac` are removed."""
    return LETTER.search(LATEX_COMMAND.sub("", answer)) is not None


class LenientValueDiagnostic:
    """Is the value a response states right, whatever its form?

    Numeric golds are compared exactly as `Decimal` values under the task's
    convention only; other answers, and every non-numeric gold, go to
    Math-Verify in the worker process.
    """

    def __init__(self, worker: MathVerifyWorker) -> None:
        self.worker = worker

    def judge(self, response: str, reference: Reference) -> Judgement:
        """Return the lenient decision for `response` against `reference`."""
        candidates = lenient_candidates(response, reference.spec)
        if not candidates:
            return rejected("no stated answer")
        if len(candidates) > 1:
            return rejected("more than one candidate value")
        [answer] = candidates
        gold_value = parse_plain_number(reference.gold, NumberConvention.EN)
        if gold_value is None:
            return self._symbolic(answer, reference.gold)
        return self._numeric(answer, reference, gold_value)

    def _numeric(self, answer: str, reference: Reference, gold_value: Decimal) -> Judgement:
        value = parse_plain_number(answer, reference.locale)
        if value is not None:
            return (
                accepted("numeric: equal") if value == gold_value else rejected("numeric: differs")
            )
        if looks_like_number(answer):
            return rejected(f"number not valid under the task convention ({reference.locale})")
        if has_words_outside_latex(answer):
            return rejected("answer is not a number or expression")
        return self._symbolic(answer, reference.gold)

    def _symbolic(self, answer: str, gold: str) -> Judgement:
        return from_equivalence(self.worker.check(ParseMode.ANSWER, gold, answer))
