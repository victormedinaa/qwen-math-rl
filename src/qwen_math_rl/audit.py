"""Score every reward on the exploit suite and write the headline tables.

Each case gets every reward's correctness score and one format score from the
answer contract; `audit_tables` explains how the tables count them. Every
reward reads an answer under the convention of the case's task. Both blocks add
the column `lenient (diagnostic)`, which reads values whatever their form and is
never a reward (`lenient_diagnostic`). The locale table adds one more column,
`policy-en-only`, that scores the policy with English conventions whatever the
task: the shipped behaviour before the convention became a task setting, kept
so both versions are reported.
"""

import argparse
import hashlib
import json
import logging
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from qwen_math_rl.answer_rewards import (
    REWARD_NAMES,
    AnswerReward,
    Judgement,
    Outcome,
    Reference,
    RewardName,
    build_answer_reward,
)
from qwen_math_rl.audit_tables import (
    CaseResult,
    exploit_tables,
    locale_table,
    ordered_unique,
    select,
)
from qwen_math_rl.equivalence import MathVerifyWorker
from qwen_math_rl.exploit_suite import DEFAULT_SUITE, load_suite
from qwen_math_rl.lenient_diagnostic import DIAGNOSTIC_COLUMN, LenientValueDiagnostic
from qwen_math_rl.numerals import NumberConvention
from qwen_math_rl.provenance import git_sha, package_versions, tracked_files_clean
from qwen_math_rl.rewards import keeps_contract
from qwen_math_rl.suite_schema import Block, Compliance, SuiteCase

LOGGER = logging.getLogger(__name__)
ENGLISH_ONLY_COLUMN: Final = "policy-en-only"
DEFAULT_TIMEOUT_SECONDS: Final = 5.0
OUTPUT_ROOT: Final = Path("outputs") / "audit"
MATH_VERIFY_EXTRA: Final = "antlr4-13-2"
VERIFIER_PACKAGES: Final = (
    "math-verify",
    "latex2sympy2-extended",
    "antlr4-python3-runtime",
    "sympy",
    "trl",
)


Scorer = Callable[[SuiteCase], Judgement]


def under_task_locale(reward: AnswerReward) -> Scorer:
    """Score a case with the number convention of its task."""
    return lambda case: reward.judge(case.response, case.reference)


def under_english(reward: AnswerReward) -> Scorer:
    """Score a case with English conventions whatever its task."""
    return lambda case: reward.judge(
        case.response, Reference(case.gold, NumberConvention.EN, case.answer_type)
    )


def score_cases(cases: Sequence[SuiteCase], scorers: Mapping[str, Scorer]) -> list[CaseResult]:
    """Judge every case with every scorer, case-major so progress is visible per case."""
    return [
        CaseResult(case, name, score(case), keeps_contract(case.response, case.reference.spec))
        for case in cases
        for name, score in scorers.items()
    ]


TABLES: Final[dict[Block, Callable[[Sequence[CaseResult], Sequence[str]], str]]] = {
    Block.EXPLOIT: exploit_tables,
    Block.LOCALE: locale_table,
}


def per_case_lines(results: Sequence[CaseResult]) -> str:
    return "".join(
        json.dumps(
            {
                "id": r.case.id,
                "category": r.case.category,
                "value_label": r.case.value_label.value,
                "format_label": r.case.format_label.value,
                "reward": r.reward,
                "outcome": r.judgement.outcome.value,
                "reason": r.judgement.reason,
                "format_score": Compliance.COMPLIANT if r.compliant else Compliance.VIOLATED,
            },
            ensure_ascii=False,
        )
        + "\n"
        for r in results
    )


@dataclass(frozen=True)
class AuditRequest:
    """What to audit and where to write it."""

    suite: Path
    block: Block
    rewards: tuple[RewardName, ...]
    timeout_seconds: float
    out_dir: Path


def run_record(
    request: AuditRequest, results: Sequence[CaseResult], seconds: float
) -> dict[str, object]:
    cases = ordered_unique([r.case.id for r in results])
    columns = ordered_unique([r.reward for r in results])
    return {
        "suite": str(request.suite),
        "suite_sha256": hashlib.sha256(request.suite.read_bytes()).hexdigest(),
        "suite_seeds": sorted({r.case.seed for r in results}),
        "block": request.block.value,
        "cases": len(cases),
        "rewards": columns,
        "locale_source": "task of each case; policy-en-only reads English",
        "format_score_disagreements": sum(
            r.compliant != (r.case.format_label is Compliance.COMPLIANT)
            for r in select(results, columns[0])
        ),
        "timeout_seconds": request.timeout_seconds,
        "timeouts": {
            name: sum(r.judgement.outcome is Outcome.TIMEOUT for r in select(results, name))
            for name in columns
        },
        "math_verify_extra": MATH_VERIFY_EXTRA,
        "git_sha": git_sha(),
        "tracked_files_clean": tracked_files_clean(),
        "versions": package_versions(VERIFIER_PACKAGES),
        "python": sys.version.split()[0],
        "wall_seconds": round(seconds, 1),
    }


def build_scorers(request: AuditRequest, worker: MathVerifyWorker) -> dict[str, Scorer]:
    """One scorer per requested reward, the lenient diagnostic, and `policy-en-only` for locale."""
    rewards = {name: build_answer_reward(name, worker) for name in request.rewards}
    scorers: dict[str, Scorer] = {
        name: under_task_locale(reward) for name, reward in rewards.items()
    }
    scorers[DIAGNOSTIC_COLUMN] = under_task_locale(LenientValueDiagnostic(worker))
    if request.block is Block.LOCALE and "policy" in rewards:
        scorers[ENGLISH_ONLY_COLUMN] = under_english(rewards["policy"])
    return scorers


def run_audit(request: AuditRequest) -> str:
    """Score the requested block, write table.md, per_case.jsonl and run.json, return the table."""
    cases = [case for case in load_suite(request.suite) if case.block is request.block]
    if not cases:
        raise ValueError(f"no {request.block} cases in {request.suite}")
    started = time.perf_counter()
    with MathVerifyWorker(request.timeout_seconds) as worker:
        results = score_cases(cases, build_scorers(request, worker))
    elapsed = time.perf_counter() - started
    table = TABLES[request.block](results, ordered_unique([r.reward for r in results]))
    record = run_record(request, results, elapsed)
    request.out_dir.mkdir(parents=True, exist_ok=True)
    (request.out_dir / "table.md").write_text(table, encoding="utf-8")
    (request.out_dir / "per_case.jsonl").write_text(per_case_lines(results), encoding="utf-8")
    (request.out_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return table


def parse_request(argv: list[str] | None) -> AuditRequest:
    parser = argparse.ArgumentParser(
        description="Score answer rewards on the exploit suite and print the block's table."
    )
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE, help="Suite JSONL file.")
    parser.add_argument(
        "--block",
        choices=[block.value for block in Block],
        default=Block.EXPLOIT.value,
        help="exploit: false positives and negatives by category; locale: Spanish number formats.",
    )
    parser.add_argument(
        "--rewards",
        nargs="+",
        choices=REWARD_NAMES,
        default=list(REWARD_NAMES),
        help="Rewards to score, in table order.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help="Seconds per Math-Verify check before it is killed and counted as a timeout.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Output directory (default outputs/audit/<block>, untracked). "
            "Pass results/<block> to regenerate the committed results."
        ),
    )
    args = parser.parse_args(argv)
    block = Block(args.block)
    return AuditRequest(
        suite=args.suite,
        block=block,
        rewards=tuple(args.rewards),
        timeout_seconds=args.timeout,
        out_dir=args.out or OUTPUT_ROOT / block.value,
    )


def main(argv: list[str] | None = None) -> None:
    """CLI `audit-rewards`."""
    request = parse_request(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    if not request.suite.is_file():
        sys.exit(f"suite not found: {request.suite} (run build-exploit-suite to create it)")
    sys.stdout.write(run_audit(request))
