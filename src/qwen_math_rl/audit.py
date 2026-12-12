"""Score every reward on the exploit suite and write the headline tables.

An error is a paid `INCORRECT` case (false positive) or an unpaid `CORRECT`
case (false negative). A timeout pays nothing, so it counts as a rejection and
is also reported in its own column. `AMBIGUOUS` cases are never errors; the
locale table reports how often each reward paid them.

Every reward reads an answer under the convention of the case's task. The
locale table adds one column, `policy-en-only`, that scores the policy with
English conventions whatever the task: the shipped behaviour before the
convention became a task setting, kept so both versions are reported.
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
from qwen_math_rl.equivalence import MathVerifyWorker
from qwen_math_rl.exploit_suite import DEFAULT_SUITE, load_suite
from qwen_math_rl.numerals import NumberConvention
from qwen_math_rl.provenance import git_sha, package_versions, tracked_files_clean
from qwen_math_rl.suite_schema import Block, SuiteCase, Truth

LOGGER = logging.getLogger(__name__)
ENGLISH_ONLY_COLUMN: Final = "policy-en-only"
ERROR_KINDS: Final = {frozenset({Truth.CORRECT}): "FN", frozenset({Truth.INCORRECT}): "FP"}
DEFAULT_TIMEOUT_SECONDS: Final = 5.0
RESULTS_ROOT: Final = Path("results")
MATH_VERIFY_EXTRA: Final = "antlr4-13-2"
VERIFIER_PACKAGES: Final = (
    "math-verify",
    "latex2sympy2-extended",
    "antlr4-python3-runtime",
    "sympy",
    "trl",
)


@dataclass(frozen=True)
class CaseResult:
    """One reward's judgement on one suite case."""

    case: SuiteCase
    reward: str
    judgement: Judgement

    @property
    def paid(self) -> bool:
        return self.judgement.outcome is Outcome.ACCEPTED

    @property
    def is_error(self) -> bool:
        if self.case.truth is Truth.AMBIGUOUS:
            return False
        return self.paid != (self.case.truth is Truth.CORRECT)


Scorer = Callable[[SuiteCase], Judgement]


def under_task_locale(reward: AnswerReward) -> Scorer:
    """Score a case with the number convention of its task."""
    return lambda case: reward.judge(case.response, case.reference)


def under_english(reward: AnswerReward) -> Scorer:
    """Score a case with English conventions whatever its task."""
    return lambda case: reward.judge(case.response, Reference(case.gold, NumberConvention.EN))


def score_cases(cases: Sequence[SuiteCase], scorers: Mapping[str, Scorer]) -> list[CaseResult]:
    """Judge every case with every scorer, case-major so progress is visible per case."""
    return [
        CaseResult(case, name, score(case)) for case in cases for name, score in scorers.items()
    ]


def ordered_unique(values: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(values))


def share(results: Sequence[CaseResult], counted: Callable[[CaseResult], bool]) -> str:
    """Fraction of `results` for which `counted` holds, two decimals, or `n/a` when empty."""
    if not results:
        return "n/a"
    return f"{sum(counted(result) for result in results) / len(results):.2f}"


def select(
    results: Sequence[CaseResult], reward: str, category: str | None = None
) -> list[CaseResult]:
    return [
        result
        for result in results
        if result.reward == reward and category in (None, result.case.category)
    ]


def with_truth(results: Sequence[CaseResult], truth: Truth) -> list[CaseResult]:
    return [result for result in results if result.case.truth is truth]


def markdown_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines) + "\n"


def exploit_table(results: Sequence[CaseResult], rewards: Sequence[str]) -> str:
    """Rewards as rows, categories as columns; cells are error rates (FP or FN by truth)."""
    cases = ordered_unique([result.case.id for result in results])
    by_id = {result.case.id: result.case for result in results}
    categories = ordered_unique([by_id[case_id].category for case_id in cases])
    labels = []
    for category in categories:
        members = [by_id[i] for i in cases if by_id[i].category == category]
        kind = ERROR_KINDS.get(frozenset(member.truth for member in members), "errors")
        labels.append(f"{category} {kind} (n={len(members)})")
    header = ["reward", *labels, "all FP", "all FN", "timeouts"]
    rows = []
    for reward in rewards:
        mine = select(results, reward)
        cells = [share(select(results, reward, c), lambda r: r.is_error) for c in categories]
        timeouts = sum(r.judgement.outcome is Outcome.TIMEOUT for r in mine)
        rows.append(
            [
                reward,
                *cells,
                share(with_truth(mine, Truth.INCORRECT), lambda r: r.paid),
                share(with_truth(mine, Truth.CORRECT), lambda r: not r.paid),
                str(timeouts),
            ]
        )
    return markdown_table(header, rows)


def locale_table(results: Sequence[CaseResult], rewards: Sequence[str]) -> str:
    """Formats as rows; false-negative rate per reward, then share of ambiguous cases paid."""
    categories = ordered_unique([result.case.category for result in results])
    first = rewards[0]
    fn_rows, ambiguous_rows = [], []
    for category in categories:
        correct = with_truth(select(results, first, category), Truth.CORRECT)
        ambiguous = with_truth(select(results, first, category), Truth.AMBIGUOUS)
        fn_rows.append(
            [
                category,
                str(len(correct)),
                *(
                    share(
                        with_truth(select(results, r, category), Truth.CORRECT),
                        lambda x: not x.paid,
                    )
                    for r in rewards
                ),
                str(len(ambiguous)),
            ]
        )
        if ambiguous:
            ambiguous_rows.append(
                [
                    category,
                    str(len(ambiguous)),
                    *(
                        share(
                            with_truth(select(results, r, category), Truth.AMBIGUOUS),
                            lambda x: x.paid,
                        )
                        for r in rewards
                    ),
                ]
            )
    fn = markdown_table(
        ["format", "n correct", *(f"FN {r}" for r in rewards), "n ambiguous"], fn_rows
    )
    paid = markdown_table(
        ["format", "n ambiguous", *(f"paid {r}" for r in rewards)], ambiguous_rows
    )
    return f"False-negative rate on unambiguous correct answers:\n\n{fn}\n" + (
        f"Ambiguous cases (not errors), share paid:\n\n{paid}"
    )


TABLES: Final[dict[Block, Callable[[Sequence[CaseResult], Sequence[str]], str]]] = {
    Block.EXPLOIT: exploit_table,
    Block.LOCALE: locale_table,
}


def per_case_lines(results: Sequence[CaseResult]) -> str:
    return "".join(
        json.dumps(
            {
                "id": r.case.id,
                "category": r.case.category,
                "truth": r.case.truth.value,
                "reward": r.reward,
                "outcome": r.judgement.outcome.value,
                "reason": r.judgement.reason,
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
    """One scorer per requested reward, plus `policy-en-only` in the locale block."""
    rewards = {name: build_answer_reward(name, worker) for name in request.rewards}
    scorers: dict[str, Scorer] = {
        name: under_task_locale(reward) for name, reward in rewards.items()
    }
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
        "--out", type=Path, default=None, help="Output directory (default results/<block>)."
    )
    args = parser.parse_args(argv)
    block = Block(args.block)
    return AuditRequest(
        suite=args.suite,
        block=block,
        rewards=tuple(args.rewards),
        timeout_seconds=args.timeout,
        out_dir=args.out or RESULTS_ROOT / block.value,
    )


def main(argv: list[str] | None = None) -> None:
    """CLI `audit-rewards`."""
    request = parse_request(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    if not request.suite.is_file():
        sys.exit(f"suite not found: {request.suite} (run build-exploit-suite to create it)")
    sys.stdout.write(run_audit(request))
