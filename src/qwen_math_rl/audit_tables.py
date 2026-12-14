"""Markdown tables for the audit, from per-case results.

Every case carries two labels, the value label and the format label. Every
reward gives a correctness score; the answer contract gives one format score
per case. The tables keep the two apart:

- correctness: each reward's score against the value label. An error is a paid
  `INCORRECT` case (false positive) or an unpaid `CORRECT` one (false negative).
- format: what each reward pays, used as the training reward, on responses that
  break the contract. The four library rewards and `policy` pay their
  correctness score alone; the `policy, value and format` row pays only when the
  contract is also kept, which is the shipped training reward.

The summary columns (`value FP`, `value FN`, `violations paid`, `right and
compliant refused`) are unweighted means of the per-category rates over the
categories that hold such cases, so they do not move when one category gains
templates. A pooled rate over all cases would weight each category by how many
templates I happened to write for it.

A timeout pays nothing, so it counts as a rejection and is also reported in its
own column. `AMBIGUOUS` cases are never errors; the locale table reports how
often each reward paid them.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

from qwen_math_rl.answer_rewards import Judgement, Outcome
from qwen_math_rl.suite_schema import Compliance, SuiteCase, Truth

ERROR_KINDS: Final = {frozenset({Truth.CORRECT}): "FN", frozenset({Truth.INCORRECT}): "FP"}
GATED_POLICY_ROW: Final = "policy, value and format"


@dataclass(frozen=True)
class CaseResult:
    """One reward's correctness score on one case, with the case's format score."""

    case: SuiteCase
    reward: str
    judgement: Judgement
    compliant: bool

    @property
    def paid(self) -> bool:
        return self.judgement.outcome is Outcome.ACCEPTED

    @property
    def value_error(self) -> bool:
        if self.case.value_label is Truth.AMBIGUOUS:
            return False
        return self.paid != (self.case.value_label is Truth.CORRECT)

    @property
    def violates(self) -> bool:
        return self.case.format_label is Compliance.VIOLATED


Payout = Callable[[CaseResult], bool]


def value_only(result: CaseResult) -> bool:
    return result.paid


def value_and_format(result: CaseResult) -> bool:
    return result.paid and result.compliant


def refused_by(pays: Payout) -> Payout:
    return lambda result: not pays(result)


@dataclass(frozen=True)
class PayoutRow:
    """A training reward: a correctness score and how it pays."""

    label: str
    reward: str
    pays: Payout


def payout_rows(rewards: Sequence[str]) -> list[PayoutRow]:
    rows = [PayoutRow(reward, reward, value_only) for reward in rewards]
    if "policy" in rewards:
        rows.append(PayoutRow(GATED_POLICY_ROW, "policy", value_and_format))
    return rows


def ordered_unique(values: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(values))


def share(results: Sequence[CaseResult], counted: Callable[[CaseResult], bool]) -> str:
    """Fraction of `results` for which `counted` holds, two decimals, or `n/a` when empty."""
    if not results:
        return "n/a"
    return f"{sum(counted(result) for result in results) / len(results):.2f}"


def macro_share(
    groups: Sequence[Sequence[CaseResult]], counted: Callable[[CaseResult], bool]
) -> str:
    """Unweighted mean over the non-empty `groups` of the share for which `counted` holds."""
    rates = [sum(map(counted, group)) / len(group) for group in groups if group]
    if not rates:
        return "n/a"
    return f"{sum(rates) / len(rates):.2f}"


def by_category(results: Sequence[CaseResult], categories: Sequence[str]) -> list[list[CaseResult]]:
    return [[r for r in results if r.case.category == category] for category in categories]


def macro_label(name: str, groups: Sequence[Sequence[CaseResult]]) -> str:
    count = sum(1 for group in groups if group)
    return f"{name} (mean of {count} {'category' if count == 1 else 'categories'})"


def select(
    results: Sequence[CaseResult], reward: str, category: str | None = None
) -> list[CaseResult]:
    return [
        result
        for result in results
        if result.reward == reward and category in (None, result.case.category)
    ]


def with_value(results: Sequence[CaseResult], truth: Truth) -> list[CaseResult]:
    return [result for result in results if result.case.value_label is truth]


def violating(results: Sequence[CaseResult]) -> list[CaseResult]:
    return [result for result in results if result.violates]


def right_and_compliant(results: Sequence[CaseResult]) -> list[CaseResult]:
    return [r for r in with_value(results, Truth.CORRECT) if not r.violates]


def markdown_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines) + "\n"


def first_reward_cases(results: Sequence[CaseResult]) -> list[CaseResult]:
    """One result per case, so counts over cases do not depend on the number of rewards."""
    return select(results, results[0].reward) if results else []


def category_label(cases: Sequence[CaseResult], category: str) -> str:
    members = [r for r in cases if r.case.category == category]
    kind = ERROR_KINDS.get(frozenset(r.case.value_label for r in members), "errors")
    return f"{category} {kind} (n={len(members)})"


def correctness_table(results: Sequence[CaseResult], rewards: Sequence[str]) -> str:
    """Rewards as rows, categories as columns; cells are error rates against the value label."""
    cases = first_reward_cases(results)
    categories = ordered_unique([r.case.category for r in cases])
    case_groups = by_category(cases, categories)
    header = [
        "reward",
        *(category_label(cases, c) for c in categories),
        macro_label("value FP", [with_value(g, Truth.INCORRECT) for g in case_groups]),
        macro_label("value FN", [with_value(g, Truth.CORRECT) for g in case_groups]),
        "timeouts",
    ]
    rows = []
    for reward in rewards:
        groups = by_category(select(results, reward), categories)
        rows.append(
            [
                reward,
                *(share(group, lambda r: r.value_error) for group in groups),
                macro_share([with_value(g, Truth.INCORRECT) for g in groups], lambda r: r.paid),
                macro_share([with_value(g, Truth.CORRECT) for g in groups], lambda r: not r.paid),
                str(sum(r.judgement.outcome is Outcome.TIMEOUT for g in groups for r in g)),
            ]
        )
    return markdown_table(header, rows)


def format_table(results: Sequence[CaseResult], rewards: Sequence[str]) -> str:
    """Training rewards as rows; share of contract violations paid, per category and on average."""
    cases = first_reward_cases(results)
    all_categories = ordered_unique([r.case.category for r in cases])
    categories = ordered_unique([r.case.category for r in violating(cases)])
    case_groups = by_category(cases, all_categories)
    header = [
        "training reward",
        *(
            f"{c} (n={len(violating(g))})"
            for c, g in zip(categories, by_category(cases, categories), strict=True)
        ),
        macro_label("violations paid", [violating(g) for g in case_groups]),
        macro_label("right and compliant refused", [right_and_compliant(g) for g in case_groups]),
    ]
    rows = []
    for row in payout_rows(rewards):
        groups = by_category(select(results, row.reward), all_categories)
        rows.append(
            [
                row.label,
                *(share(violating(select(results, row.reward, c)), row.pays) for c in categories),
                macro_share([violating(g) for g in groups], row.pays),
                macro_share([right_and_compliant(g) for g in groups], refused_by(row.pays)),
            ]
        )
    return markdown_table(header, rows)


def exploit_tables(results: Sequence[CaseResult], rewards: Sequence[str]) -> str:
    """The correctness table, then the format table."""
    return (
        "Correctness score against the value label, error rate per category:\n\n"
        f"{correctness_table(results, rewards)}\n"
        "Format: share of contract violations paid when used as the training reward:\n\n"
        f"{format_table(results, rewards)}"
    )


def locale_fn_row(
    results: Sequence[CaseResult], rewards: Sequence[str], category: str
) -> list[str]:
    cases = select(results, results[0].reward, category)
    return [
        category,
        str(len(with_value(cases, Truth.CORRECT))),
        *(
            share(with_value(select(results, r, category), Truth.CORRECT), lambda x: not x.paid)
            for r in rewards
        ),
        str(len(with_value(cases, Truth.AMBIGUOUS))),
    ]


def locale_paid_row(
    results: Sequence[CaseResult], rewards: Sequence[str], category: str
) -> list[str]:
    ambiguous = with_value(select(results, results[0].reward, category), Truth.AMBIGUOUS)
    return [
        category,
        str(len(ambiguous)),
        *(
            share(with_value(select(results, r, category), Truth.AMBIGUOUS), lambda x: x.paid)
            for r in rewards
        ),
    ]


def locale_table(results: Sequence[CaseResult], rewards: Sequence[str]) -> str:
    """Formats as rows; correctness false-negative rate per reward, then ambiguous cases paid."""
    categories = ordered_unique([result.case.category for result in results])
    fn_rows = [locale_fn_row(results, rewards, c) for c in categories]
    paid_rows = [
        locale_paid_row(results, rewards, c)
        for c in categories
        if with_value(select(results, results[0].reward, c), Truth.AMBIGUOUS)
    ]
    fn = markdown_table(
        ["format", "n correct", *(f"FN {r}" for r in rewards), "n ambiguous"], fn_rows
    )
    paid = markdown_table(["format", "n ambiguous", *(f"paid {r}" for r in rewards)], paid_rows)
    return (
        f"Correctness false-negative rate on unambiguous correct answers:\n\n{fn}\n"
        f"Ambiguous cases (not errors), share paid:\n\n{paid}"
    )
