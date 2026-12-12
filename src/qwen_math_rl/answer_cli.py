"""CLI `verify-answer`: judge one response with every reward and print the reasons."""

import argparse
import sys

from qwen_math_rl.answer_rewards import REWARD_NAMES, build_answer_reward
from qwen_math_rl.audit import DEFAULT_TIMEOUT_SECONDS
from qwen_math_rl.equivalence import MathVerifyWorker


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Judge one response against a gold answer.")
    parser.add_argument("--gold", required=True, help="Gold answer as a dataset writes it.")
    parser.add_argument(
        "--response",
        required=True,
        help="Full model response text (use $'...' in bash for newlines).",
    )
    parser.add_argument(
        "--rewards", nargs="+", choices=REWARD_NAMES, default=list(REWARD_NAMES), help="Rewards."
    )
    parser.add_argument(
        "--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS, help="Math-Verify seconds."
    )
    args = parser.parse_args(argv)
    with MathVerifyWorker(args.timeout) as worker:
        for name in args.rewards:
            judgement = build_answer_reward(name, worker).judge(args.response, args.gold)
            sys.stdout.write(f"{name:<13} {judgement.outcome:<9} {judgement.reason}\n")
