"""CLI `verify-answer`: print the format score, every reward's score and the lenient diagnostic."""

import argparse
import sys

from qwen_math_rl.answer_rewards import REWARD_NAMES, Reference, build_answer_reward
from qwen_math_rl.audit import DEFAULT_TIMEOUT_SECONDS
from qwen_math_rl.equivalence import MathVerifyWorker
from qwen_math_rl.format_contract import Violation, commit_answer
from qwen_math_rl.lenient_diagnostic import LenientValueDiagnostic
from qwen_math_rl.tasks import (
    TASK_LOCALES,
    AnswerSpec,
    AnswerType,
    default_answer_type,
    task_locale,
)


def format_line(response: str, spec: AnswerSpec) -> str:
    """One output line with the format score and the contract rule broken, if any."""
    contract = commit_answer(response, spec)
    if isinstance(contract, Violation):
        return f"{'format':<13} {'violated':<9} {contract.value}\n"
    return f"{'format':<13} {'compliant':<9} answer contract kept\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Judge one response against a gold answer.")
    parser.add_argument("--gold", required=True, help="Gold answer as a dataset writes it.")
    parser.add_argument(
        "--response",
        required=True,
        help="Full model response text (use $'...' in bash for newlines).",
    )
    parser.add_argument(
        "--task",
        choices=list(TASK_LOCALES),
        default="gsm8k",
        help="Dataset the problem comes from; it fixes the number convention (mgsm-es: Spanish).",
    )
    parser.add_argument(
        "--answer-type",
        choices=[kind.value for kind in AnswerType],
        default=None,
        help="Declared answer type; only list allows commas (default: the task's, scalar or "
        "expression for math).",
    )
    parser.add_argument(
        "--rewards", nargs="+", choices=REWARD_NAMES, default=list(REWARD_NAMES), help="Rewards."
    )
    parser.add_argument(
        "--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS, help="Math-Verify seconds."
    )
    args = parser.parse_args(argv)
    answer_type = AnswerType(args.answer_type or default_answer_type(args.task))
    reference = Reference(args.gold, task_locale(args.task), answer_type)
    sys.stdout.write(format_line(args.response, reference.spec))
    with MathVerifyWorker(args.timeout) as worker:
        for name in args.rewards:
            judgement = build_answer_reward(name, worker).judge(args.response, reference)
            sys.stdout.write(f"{name:<13} {judgement.outcome:<9} {judgement.reason}\n")
        diagnostic = LenientValueDiagnostic(worker).judge(args.response, reference)
        sys.stdout.write(
            f"{'lenient':<13} {diagnostic.outcome:<9} {diagnostic.reason} (diagnostic)\n"
        )
