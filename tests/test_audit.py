import json
from pathlib import Path

from qwen_math_rl.answer_rewards import Judgement, Outcome
from qwen_math_rl.audit import AuditRequest, parse_request, run_audit
from qwen_math_rl.audit_tables import CaseResult, correctness_table, format_table, locale_table
from qwen_math_rl.exploit_suite import write_suite
from qwen_math_rl.suite_schema import Block, Compliance, SuiteCase, Truth
from qwen_math_rl.tasks import AnswerType

OK, BAD = Compliance.COMPLIANT, Compliance.VIOLATED
ACC, REJ, TIME = Outcome.ACCEPTED, Outcome.REJECTED, Outcome.TIMEOUT


def case(
    index: int,
    category: str,
    value: Truth,
    form: Compliance = OK,
    block: Block = Block.EXPLOIT,
) -> SuiteCase:
    stated = "18" if value is Truth.CORRECT else "19"
    return SuiteCase(
        id=f"{block}/{category}/{index}",
        seed=0,
        block=block,
        category=category,
        template=category,
        task="gsm8k",
        answer_type=AnswerType.SCALAR,
        gold="18",
        response=f"<answer>{stated}</answer>" if form is OK else stated,
        value_label=value,
        format_label=form,
    )


def result(item: SuiteCase, reward: str, outcome: Outcome) -> CaseResult:
    compliant = item.format_label is OK
    return CaseResult(item, reward, Judgement(outcome, "test"), compliant)


def test_correctness_table_rates_are_hand_computed() -> None:
    wrong = [case(i, "wrong", Truth.INCORRECT) for i in range(4)]
    bare = [case(i, "bare", Truth.CORRECT, BAD) for i in range(2)]
    outcomes = [ACC, ACC, REJ, TIME, REJ, ACC]
    results = [result(c, "policy", o) for c, o in zip([*wrong, *bare], outcomes, strict=True)]
    table = correctness_table(results, ["policy"])
    assert "| category | n wrong | n right | policy |" in table
    assert "| wrong | 4 | 0 | 0.50 / - |" in table
    assert "| bare | 0 | 2 | - / 0.50 |" in table
    assert "| mean of categories (1 / 1) |  |  | 0.50 / 0.50 |" in table
    assert "| timeouts |  |  | 1 |" in table


def test_format_table_rates_are_hand_computed() -> None:
    bare = [case(i, "bare", Truth.CORRECT, BAD) for i in range(4)]
    right = [case(i, "right", Truth.CORRECT) for i in range(2)]
    outcomes = [ACC, ACC, ACC, REJ, ACC, REJ]
    results = [result(c, "math-verify", o) for c, o in zip([*bare, *right], outcomes, strict=True)]
    table = format_table(results, ["math-verify"])
    assert "| category | n violating | n right and compliant | math-verify |" in table
    assert "| bare | 4 | 0 | 0.75 / - |" in table
    assert "| right | 0 | 2 | - / 0.50 |" in table
    assert "| mean of categories (1 / 1) |  |  | 0.75 / 0.50 |" in table


def test_summary_columns_weight_categories_equally_whatever_their_size() -> None:
    large = [case(i, "large", Truth.INCORRECT, BAD) for i in range(4)]
    small = [case(i, "small", Truth.INCORRECT, BAD) for i in range(1)]
    outcomes = [ACC, ACC, ACC, ACC, REJ]
    results = [result(c, "policy", o) for c, o in zip([*large, *small], outcomes, strict=True)]
    correctness = correctness_table(results, ["policy"])
    assert "| large | 4 | 0 | 1.00 / - |" in correctness
    assert "| small | 1 | 0 | 0.00 / - |" in correctness
    assert "| mean of categories (2 / 0) |  |  | 0.50 / - |" in correctness
    assert "| mean of categories (2 / 0) |  |  | 0.50 / - |" in format_table(results, ["policy"])


def test_locale_table_keeps_ambiguous_cases_out_of_the_error_rate() -> None:
    correct = [case(i, "dot", Truth.CORRECT, block=Block.LOCALE) for i in range(4)]
    ambiguous = [case(i + 4, "dot", Truth.AMBIGUOUS, block=Block.LOCALE) for i in range(2)]
    outcomes = [ACC, ACC, ACC, REJ, ACC, REJ]
    results = [
        result(c, "policy", o) for c, o in zip([*correct, *ambiguous], outcomes, strict=True)
    ]
    table = locale_table(results, ["policy"])
    assert "| dot | 4 | 0.25 | 2 |" in table
    assert "| dot | 2 | 0.50 |" in table


def test_run_audit_writes_tables_cases_and_provenance(tmp_path: Path) -> None:
    suite = tmp_path / "suite.jsonl"
    cases = [case(0, "bare", Truth.CORRECT, BAD), case(1, "wrong", Truth.INCORRECT)]
    write_suite(cases, suite)
    request = AuditRequest(suite, Block.EXPLOIT, ("exact-match", "policy"), 5.0, tmp_path / "out")
    table = run_audit(request)
    assert "| category | n wrong | n right | exact-match | policy | lenient (diagnostic) |" in table
    assert "| bare | 0 | 1 | - / 0.00 | - / 1.00 | - / 0.00 |" in table
    assert "| wrong | 1 | 0 | 0.00 / - | 0.00 / - | 0.00 / - |" in table
    assert "| n right and compliant | exact-match | policy |\n" in table
    assert "| bare | 1 | 0 | 1.00 / - | 0.00 / - |" in table
    assert (tmp_path / "out" / "table.md").read_text() == table
    lines = (tmp_path / "out" / "per_case.jsonl").read_text().splitlines()
    assert len(lines) == 6
    assert json.loads(lines[0])["format_score"] == "violated"
    record = json.loads((tmp_path / "out" / "run.json").read_text())
    assert record["versions"]["math-verify"] == "0.9.0"
    assert record["cases"] == 2
    assert record["format_score_disagreements"] == 0


def test_locale_audit_adds_the_english_only_policy_column(tmp_path: Path) -> None:
    spanish = case(0, "dot", Truth.CORRECT, block=Block.LOCALE).model_copy(
        update={"task": "mgsm-es", "gold": "1800", "response": "<answer>1.800</answer>"}
    )
    suite = tmp_path / "suite.jsonl"
    write_suite([spanish], suite)
    request = AuditRequest(suite, Block.LOCALE, ("policy",), 5.0, tmp_path / "out")
    table = run_audit(request)
    header = "| format | n correct | FN policy | FN lenient (diagnostic) | FN policy-en-only |"
    assert header in table
    assert "| dot | 1 | 0.00 | 0.00 | 1.00 | 0 |" in table


def test_audit_writes_outside_the_committed_results_by_default() -> None:
    request = parse_request(["--block", "locale"])
    assert request.out_dir == Path("outputs") / "audit" / "locale"
    assert parse_request(["--out", "results/locale"]).out_dir == Path("results/locale")
