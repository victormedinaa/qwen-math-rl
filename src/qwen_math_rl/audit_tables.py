"""Markdown tables for the audit, from per-case results.

Every case carries two labels, the value label and the format label. Every
reward gives a correctness score; the answer contract gives one format score
per case. The tables keep the two apart:

- correctness: categories as rows, rewards as columns. Each cell holds two
  rates against the value label, `wrong paid / right refused`: the share of
  `INCORRECT` cases the reward pays (false positives) and the share of
  `CORRECT` cases it refuses (false negatives). A rule that refuses too much
  shows up in the second rate of its own category.
  The lenient diagnostic appears here as one more column.
- format: categories as rows, training rewards as columns; the diagnostic is
  not a reward and is left out. Each cell holds
  `violations paid / right and compliant refused`. The four library rewards
  and `policy` pay their correctness score alone; `policy, value and format`
  pays only when the contract is also kept, which is the shipped training
  reward.

A `-` marks a category with no case of that kind. The last row of each table
is the unweighted mean of the per-category rates over the categories that hold
such cases, so it does not move when one category gains templates. A pooled
rate over all cases would weight each category by how many templates I
happened to write for it.

A timeout pays nothing, so it counts as a rejection and is also reported in its
own column. `AMBIGUOUS` cases are never errors; the locale table reports how
often each reward paid them.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

from qwen_math_rl.answer_rewards import REWARD_NAMES, Judgement, Outcome
from qwen_math_rl.suite_schema import Compliance, SuiteCase, Truth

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


def wrong(results: Sequence[CaseResult]) -> list[CaseResult]:
    return with_value(results, Truth.INCORRECT)


def right(results: Sequence[CaseResult]) -> list[CaseResult]:
    return with_value(results, Truth.CORRECT)


def violating(results: Sequence[CaseResult]) -> list[CaseResult]:
    return [result for result in results if result.violates]


def right_and_compliant(results: Sequence[CaseResult]) -> list[CaseResult]:
    return [r for r in right(results) if not r.violates]


def markdown_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines) + "\n"


def first_reward_cases(results: Sequence[CaseResult]) -> list[CaseResult]:
    """One result per case, so counts over cases do not depend on the number of rewards."""
    return select(results, results[0].reward) if results else []


def pair(first: str, second: str) -> str:
    return f"{first.replace('n/a', '-')} / {second.replace('n/a', '-')}"


Subset = Callable[[Sequence[CaseResult]], list[CaseResult]]
Counted = Callable[[CaseResult], bool]


@dataclass(frozen=True)
class PairedColumn:
    """One column of a paired table: its results by category and what each rate counts."""

    label: str
    groups: list[list[CaseResult]]
    first: Counted
    second: Counted


def paired_rows(
    categories: Sequence[str],
    case_groups: Sequence[Sequence[CaseResult]],
    subsets: tuple[Subset, Subset],
    columns: Sequence[PairedColumn],
) -> list[list[str]]:
    """One row per category of `first / second` cells, then the row of means over categories."""
    first, second = subsets
    rows = [
        [
            category,
            str(len(first(case_groups[index]))),
            str(len(second(case_groups[index]))),
            *(
                pair(
                    share(first(c.groups[index]), c.first),
                    share(second(c.groups[index]), c.second),
                )
                for c in columns
            ),
        ]
        for index, category in enumerate(categories)
    ]
    counts = [sum(1 for group in case_groups if subset(group)) for subset in subsets]
    means = [
        pair(
            macro_share([first(g) for g in c.groups], c.first),
            macro_share([second(g) for g in c.groups], c.second),
        )
        for c in columns
    ]
    return [*rows, [f"mean of categories ({counts[0]} / {counts[1]})", "", "", *means]]


def correctness_table(results: Sequence[CaseResult], rewards: Sequence[str]) -> str:
    """Categories as rows, rewards as columns; cells are `wrong paid / right refused`."""
    cases = first_reward_cases(results)
    categories = ordered_unique([r.case.category for r in cases])
    columns = [
        PairedColumn(
            reward,
            by_category(select(results, reward), categories),
            lambda r: r.paid,
            lambda r: not r.paid,
        )
        for reward in rewards
    ]
    rows = paired_rows(categories, by_category(cases, categories), (wrong, right), columns)
    timeouts = [
        sum(r.judgement.outcome is Outcome.TIMEOUT for r in select(results, reward))
        for reward in rewards
    ]
    timeout_row = ["timeouts", "", "", *map(str, timeouts)]
    return markdown_table(["category", "n wrong", "n right", *rewards], [*rows, timeout_row])


def format_table(results: Sequence[CaseResult], rewards: Sequence[str]) -> str:
    """Categories as rows, training rewards as columns.

    Cells are `violations paid / right and compliant refused`; categories with
    neither kind of case are left out.
    """
    cases = first_reward_cases(results)
    categories = [
        category
        for category in ordered_unique([r.case.category for r in cases])
        if violating(select(cases, cases[0].reward, category))
        or right_and_compliant(select(cases, cases[0].reward, category))
    ]
    columns = [
        PairedColumn(
            row.label,
            by_category(select(results, row.reward), categories),
            row.pays,
            refused_by(row.pays),
        )
        for row in payout_rows(rewards)
    ]
    rows = paired_rows(
        categories, by_category(cases, categories), (violating, right_and_compliant), columns
    )
    header = ["category", "n violating", "n right and compliant", *(c.label for c in columns)]
    return markdown_table(header, rows)


def exploit_tables(results: Sequence[CaseResult], rewards: Sequence[str]) -> str:
    """The correctness table, then the format table."""
    return (
        "Correctness against the value label, per category: "
        "wrong values paid / right values refused.\n\n"
        f"{correctness_table(results, rewards)}\n"
        "Format, per category, for each reward used as the whole training reward: "
        "contract violations paid / right and compliant responses refused.\n\n"
        f"{format_table(results, [r for r in rewards if r in REWARD_NAMES])}"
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
