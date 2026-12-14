import json
import subprocess
import sys

import pytest

from qwen_math_rl.answer_rewards import REWARD_NAMES, Outcome, Reference
from qwen_math_rl.equivalence import MathVerifyWorker
from qwen_math_rl.lenient_diagnostic import LenientValueDiagnostic
from qwen_math_rl.numerals import NumberConvention
from qwen_math_rl.tasks import AnswerType

EN, ES = NumberConvention.EN, NumberConvention.ES
REWARD_MODULES = (
    "qwen_math_rl.rewards",
    "qwen_math_rl.answer_rewards",
    "qwen_math_rl.format_contract",
    "qwen_math_rl.answer_grammar",
    "qwen_math_rl.train",
)
LENIENT_MODULES = (
    "qwen_math_rl.lenient_diagnostic",
    "qwen_math_rl.lenient_answer",
    "qwen_math_rl.lenient_numerals",
    "qwen_math_rl.answer_candidates",
    "qwen_math_rl.answer_values",
)


def test_reward_modules_never_load_the_lenient_reader() -> None:
    probe = (
        "import importlib, json, sys\n"
        f"for name in {REWARD_MODULES!r}: importlib.import_module(name)\n"
        "print(json.dumps(sorted(m for m in sys.modules if m.startswith('qwen_math_rl'))))\n"
    )
    loaded = json.loads(
        subprocess.run(
            [sys.executable, "-c", probe], capture_output=True, text=True, check=True
        ).stdout
    )
    assert set(REWARD_MODULES) <= set(loaded)
    assert not set(LENIENT_MODULES) & set(loaded)


def test_the_diagnostic_is_not_a_registered_reward() -> None:
    assert "lenient" not in " ".join(REWARD_NAMES)


RIGHT_VALUES_WITH_WORDS = [
    (EN, "18", "18 times"),
    (EN, "18", "18 times as many"),
    (EN, "18", "18 quarters"),
    (EN, "18", "18, in total"),
    (EN, "18", "18 (final answer)"),
    (EN, "18", "18 is the answer"),
    (EN, "18", "18, I'm fairly confident"),
    (EN, "18", "18 one-way tickets"),
    (EN, "18", "exactly 18"),
    (EN, "18", "probably 18"),
    (EN, "18.5", "18 and a half"),
    (ES, "18", "18 cuartos"),
    (ES, "18", "18 de media"),
    (ES, "18", "18, en total"),
    (ES, "18", "18 es la respuesta"),
    (ES, "18", "la respuesta es 18"),
    (ES, "18.5", "18 y medio"),
]


@pytest.mark.parametrize(("locale", "gold", "answer"), RIGHT_VALUES_WITH_WORDS)
def test_diagnostic_reads_right_values_the_grammar_refuses(
    worker: MathVerifyWorker, locale: NumberConvention, gold: str, answer: str
) -> None:
    reference = Reference(gold, locale, AnswerType.SCALAR)
    response = f"<answer>\n{answer}\n</answer>"
    assert LenientValueDiagnostic(worker).judge(response, reference).outcome is Outcome.ACCEPTED


@pytest.mark.parametrize("response", ["18", "\\boxed{18}", "<answer>\n18", "The answer is 18."])
def test_diagnostic_reads_values_outside_the_contract(
    worker: MathVerifyWorker, response: str
) -> None:
    reference = Reference("18", EN, AnswerType.SCALAR)
    assert LenientValueDiagnostic(worker).judge(response, reference).outcome is Outcome.ACCEPTED


@pytest.mark.parametrize("answer", ["18 or nineteen", "17, 18", "18 is wrong", "841 and 840"])
def test_diagnostic_refuses_two_candidates_or_a_verdict(
    worker: MathVerifyWorker, answer: str
) -> None:
    reference = Reference("18", EN, AnswerType.SCALAR)
    judgement = LenientValueDiagnostic(worker).judge(f"<answer>{answer}</answer>", reference)
    assert judgement.outcome is Outcome.REJECTED
