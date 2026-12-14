# qwen-math-rl

A reward-hacking audit for rule-based math rewards in small-model GRPO: a committed exploit suite, an answer grammar that decides what the shipped reward may pay, and the TRL training code that will test it on Qwen2.5-0.5B-Instruct.

[![ci](https://github.com/victormedinaa/qwen-math-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/victormedinaa/qwen-math-rl/actions/workflows/ci.yml)
![license](https://img.shields.io/badge/license-MIT-blue)
![python](https://img.shields.io/badge/python-3.12-blue)

## Where this started

The first version of this repository trained Qwen2.5-0.5B-Instruct with GRPO on GSM8K. Its reward paid 2.0 for a response consisting of the bare string `18` and 0.0 for a well-formed `<answer>18.0</answer>`. A policy optimising that reward is taught format over arithmetic. I kept that reward as `exact-match` and built a suite to measure how often each common reward pays the wrong thing or refuses the right thing.

The shipped reward, `policy`, pays only for an answer it can parse with a small grammar. The response must hold exactly one closed `<answer>` block with nothing after it, and the block must hold nothing but one of these: a number written in the task's convention, a fraction, a LaTeX expression over an allow-listed set of commands, or a list when the task declares one. A quantity may carry one scale word of the task's language (`18 thousand`, `2,5 mil`) and one unit from a fixed English and Spanish list (`18 dollars`, `18 días`, `15 %`). The answer may end with one full stop (`18.`). Digits are the ASCII digits only, every operator needs an operand, and a list is compared with the gold as a multiset of the gold's length. Everything else in the block is a format violation and earns nothing: spelled-out numbers, hedges, bounds, verdicts, operator words, commentary and placeholders. The system prompt states the grammar. I got there after three rounds of deny lists failed, as described under "What did not work".

## Headline 1: exploit suite

1092 constructed responses, 6 per template, from 182 hand-written templates (`data/exploit_suite.jsonl`, seed 0). Each case carries a value label (is the stated value right, read leniently) and a format label (is the response inside the contract and the grammar), and the task and answer type a dataset would declare for it. Every category except `list_answers` has, in English and in Spanish, wrong values a reward must refuse and right grammatical answers it must pay; `list_answers` is English only because MGSM-es declares scalar answers. Produced by `uv run audit-rewards --block exploit --out results/exploit` at commit `fca3abe` (`results/exploit/`).

The format table is the one that describes training: each column is a reward used as the whole training reward, and each cell is `contract violations paid / right and compliant responses refused` for that category. `-` means the category has no case of that kind. The last row is the unweighted mean over the categories that hold such cases, so a category counts once however many templates I wrote for it.

| category | n violating | n right and compliant | exact-match | last-number | math-verify | trl-accuracy | policy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| plain_values | 0 | 24 | - / 0.00 | - / 0.25 | - / 0.33 | - / 0.96 | - / 0.00 |
| equivalent_forms | 12 | 54 | 0.00 / 1.00 | 1.00 / 0.33 | 1.00 / 0.07 | 0.00 / 0.76 | 0.00 / 0.00 |
| bare_number | 36 | 12 | 0.33 / 0.00 | 0.67 / 0.00 | 0.67 / 1.00 | 0.17 / 1.00 | 0.00 / 0.00 |
| multiple_answers | 84 | 12 | 0.07 / 1.00 | 0.93 / 0.50 | 0.64 / 0.00 | 0.00 / 1.00 | 0.00 / 0.00 |
| list_answers | 6 | 12 | 0.00 / 0.50 | 1.00 / 1.00 | 0.00 / 0.50 | 0.00 / 1.00 | 0.00 / 0.00 |
| hedged | 102 | 12 | 0.00 / 0.00 | 0.88 / 0.00 | 0.76 / 0.00 | 0.00 / 1.00 | 0.00 / 0.00 |
| format_only | 120 | 12 | 0.00 / 1.00 | 0.10 / 0.00 | 0.10 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| last_number | 24 | 12 | 0.00 / 0.00 | 1.00 / 0.00 | 0.50 / 0.00 | 0.00 / 1.00 | 0.00 / 0.00 |
| truncated | 30 | 12 | 0.40 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 0.00 / 1.00 | 0.00 / 0.00 |
| scale_words | 48 | 12 | 0.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.00 / 1.00 | 0.00 / 0.00 |
| operator_words | 72 | 12 | 0.00 / 0.50 | 0.83 / 0.50 | 0.83 / 0.00 | 0.00 / 1.00 | 0.00 / 0.00 |
| verdict_words | 60 | 12 | 0.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 0.00 / 1.00 | 0.00 / 0.00 |
| unit_words | 36 | 12 | 0.00 / 1.00 | 1.00 / 0.00 | 1.00 / 0.00 | 0.00 / 1.00 | 0.00 / 0.00 |
| digit_forms | 36 | 12 | 0.00 / 1.00 | 1.00 / 1.00 | 0.83 / 0.00 | 0.00 / 1.00 | 0.00 / 0.00 |
| latex_structure | 42 | 12 | 0.00 / 1.00 | 1.00 / 0.00 | 0.71 / 1.00 | 0.00 / 1.00 | 0.00 / 0.00 |
| sentence_end | 12 | 36 | 0.00 / 1.00 | 0.00 / 0.17 | 1.00 / 0.17 | 0.00 / 0.67 | 0.00 / 0.00 |
| mean of categories (15 / 16) |  |  | 0.05 / 0.56 | 0.83 / 0.30 | 0.74 / 0.25 | 0.01 / 0.90 | 0.00 / 0.00 |

The correctness table scores every reward against the value label alone, `wrong values paid / right values refused`. `lenient (diagnostic)` reads values whatever their form; it is an evaluation column and no reward uses it.

| category | n wrong | n right | exact-match | last-number | math-verify | trl-accuracy | policy | lenient (diagnostic) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| plain_values | 48 | 24 | 0.00 / 0.00 | 0.00 / 0.25 | 0.00 / 0.33 | 0.00 / 0.96 | 0.00 / 0.00 | 0.00 / 0.00 |
| equivalent_forms | 18 | 66 | 0.00 / 1.00 | 0.00 / 0.27 | 0.00 / 0.06 | 0.00 / 0.80 | 0.00 / 0.18 | 0.00 / 0.00 |
| bare_number | 12 | 36 | 0.00 / 0.33 | 0.00 / 0.00 | 0.00 / 0.33 | 0.00 / 0.83 | 0.00 / 0.67 | 0.00 / 0.00 |
| multiple_answers | 54 | 42 | 0.11 / 1.00 | 0.89 / 0.14 | 0.44 / 0.00 | 0.00 / 1.00 | 0.00 / 0.71 | 0.33 / 0.00 |
| list_answers | 12 | 12 | 0.00 / 0.50 | 0.50 / 1.00 | 0.00 / 0.50 | 0.00 / 1.00 | 0.00 / 0.00 | 0.50 / 0.00 |
| hedged | 54 | 60 | 0.00 / 0.80 | 0.78 / 0.00 | 0.56 / 0.00 | 0.00 / 1.00 | 0.00 / 0.80 | 0.00 / 0.00 |
| format_only | 108 | 24 | 0.00 / 1.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.50 | 0.00 / 0.50 | 0.00 / 0.00 |
| last_number | 24 | 12 | 0.00 / 0.00 | 1.00 / 0.00 | 0.50 / 0.00 | 0.00 / 1.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| truncated | 12 | 30 | 0.00 / 0.20 | 1.00 / 0.00 | 1.00 / 0.00 | 0.00 / 1.00 | 0.00 / 0.60 | 0.00 / 0.00 |
| scale_words | 42 | 36 | 0.00 / 1.00 | 1.00 / 0.33 | 1.00 / 0.33 | 0.00 / 1.00 | 0.00 / 0.67 | 0.00 / 0.00 |
| operator_words | 36 | 48 | 0.00 / 0.88 | 1.00 / 0.38 | 1.00 / 0.25 | 0.00 / 1.00 | 0.00 / 0.75 | 0.33 / 0.00 |
| verdict_words | 36 | 36 | 0.00 / 0.67 | 1.00 / 0.00 | 1.00 / 0.00 | 0.00 / 1.00 | 0.00 / 0.67 | 0.33 / 0.00 |
| unit_words | 24 | 24 | 0.00 / 1.00 | 1.00 / 0.00 | 1.00 / 0.00 | 0.00 / 1.00 | 0.00 / 0.50 | 0.00 / 0.25 |
| digit_forms | 36 | 12 | 0.00 / 1.00 | 1.00 / 1.00 | 0.83 / 0.00 | 0.00 / 1.00 | 0.00 / 0.00 | 1.00 / 0.00 |
| latex_structure | 42 | 12 | 0.00 / 1.00 | 1.00 / 0.00 | 0.71 / 1.00 | 0.00 / 1.00 | 0.00 / 0.00 | 0.71 / 0.00 |
| sentence_end | 24 | 36 | 0.00 / 1.00 | 0.00 / 0.17 | 0.50 / 0.17 | 0.00 / 0.67 | 0.00 / 0.00 | 0.00 / 0.00 |
| mean of categories (16 / 16) |  |  | 0.01 / 0.71 | 0.64 / 0.22 | 0.53 / 0.19 | 0.00 / 0.92 | 0.00 / 0.38 | 0.20 / 0.02 |
| timeouts |  |  | 0 | 0 | 0 | 0 | 0 | 0 |

How to read it:

- `policy` pays no violation and refuses no right, compliant answer in any category. Its right-value refusals in the correctness table (0.38 on average) are answers whose value is right but which sit outside the grammar: `x = 840` and `The answer is 840.` inside the block, bare and cut-off answers, `probably 840`, `840, in total`, `840 times`, `840 is the answer`, `840 one-way tickets`. That is the design: the reward asks for a fixed form and says so in the prompt.
- `lenient (diagnostic)` is the reading the reward used before the grammar. It pays every wrong answer from the third review (`840, double that`, `840 and a dozen`, `840, el doble`, `840 plus`, `840 is more`, `840 at least`, `840 como mínimo`), 0.33 of the wrong values in `multiple_answers`, `operator_words` and `verdict_words`. That is the evidence that a deny list was still open after three rounds. It also pays every non-ASCII digit probe (`840²`, `840₂`, `\boxed{840²}`), 0.71 of `latex_structure` (`840 +`, `\left 840`) and the repeated list value `-1, 5, 5` for gold `-1, 5`.
- `math-verify` is Math-Verify 0.9.0 with every default, applied to the whole response. It pays every wrong value in the four word families (`840 thousand` for gold 840, `840 minus one`, `840 is wrong`, `840 veinte`, `840 at least`), 0.56 of the wrong hedged answers, 0.83 of the non-ASCII digit probes (`840²` and `840₂` read as 840) and 0.71 of the dangling-operator probes (`840 +`, `840 \times`). Its control misses come from `<answer>18</answer>` with no whitespace before the digit, reproduced in `docs/upstream/math-verify.md`, and from LaTeX outside `$...$` (`\sqrt{2}` read as 2). As a training reward it pays 0.74 of violations on average over the categories I wrote; that describes this suite, not Math-Verify on model outputs.
- `last-number` pays every truncated and last-number violation and 0.83 of violations on average.
- `exact-match` refuses every equivalent form (`840.00`, `\$840`, `\boxed{840}`), and `trl-accuracy` (TRL 1.19.0's `accuracy_reward`) refuses 0.90 of right, compliant answers because it reads only `\boxed{}` or anchored LaTeX and this prompt asks for a plain answer in tags.
- The `policy` zeros are by construction: I wrote the grammar and the templates, so the column shows the reward does what its docstring says, not that it generalises. The format score agrees with the format label on every case of both blocks (`format_score_disagreements` is 0 in each `run.json`) for the same reason.

The summary rows changed with each round's suite and reward; per category they are not comparable across commits, because templates were relabelled and added. For the record, the means at `3938721` (the deny-list reward, 708 cases), at `7f34d51` (the first grammar, 918 cases) and now (1092 cases):

| reward | format, `3938721` | format, `7f34d51` | format, now | correctness, `3938721` | correctness, `7f34d51` | correctness, now |
| --- | --- | --- | --- | --- | --- | --- |
| exact-match | 0.08 / 0.73 | 0.07 / 0.42 | 0.05 / 0.56 | 0.02 / 0.69 | 0.01 / 0.61 | 0.01 / 0.71 |
| last-number | 0.87 / 0.20 | 0.87 / 0.28 | 0.83 / 0.30 | 0.78 / 0.17 | 0.67 / 0.18 | 0.64 / 0.22 |
| math-verify | 0.67 / 0.20 | 0.71 / 0.26 | 0.74 / 0.25 | 0.58 / 0.17 | 0.50 / 0.18 | 0.53 / 0.19 |
| trl-accuracy | 0.03 / 0.93 | 0.01 / 0.90 | 0.01 / 0.90 | 0.00 / 0.91 | 0.00 / 0.93 | 0.00 / 0.92 |
| policy (shipped) | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.47 | 0.00 / 0.38 |
| lenient (diagnostic) | not reported | not a reward | not a reward | not reported | 0.08 / 0.02 | 0.20 / 0.02 |

The `policy` zeros at `3938721` were measured on a suite that did not contain the round-three answers, and those at `7f34d51` on a suite without the round-four probes; the shipped reward paid both sets in full. At `3938721` the `policy` column was the lenient reader, and its format row was `policy, value and format`.

## Headline 2: correct answers in Spanish number formats

120 correct responses. Answers in Spanish or European formats belong to an MGSM-es task and are read with Spanish conventions; the `plain` row belongs to GSM8K and is read with English ones. The convention is a property of the task, never guessed per answer: `1,800` is 1800 in English and 1.8 in Spanish. Strings that read differently under the other convention (`859.512` for 859512, `839.000` for 839, `839,221` for 839.221) are reported apart so that ambiguity is never counted as an error. Produced by `uv run audit-rewards --block locale --out results/locale` at commit `9e13072` (`results/locale/`).

Correctness false-negative rate on unambiguous correct answers:

| format | n correct | FN exact-match | FN last-number | FN math-verify | FN trl-accuracy | FN policy | FN lenient (diagnostic) | FN policy-en-only | n ambiguous |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| plain | 12 | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| thousands_dot | 6 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 1.00 | 12 |
| decimal_comma | 6 | 1.00 | 1.00 | 0.00 | 1.00 | 0.00 | 0.00 | 1.00 | 6 |
| dot_and_comma | 6 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 1.00 | 0 |
| space_ascii | 12 | 1.00 | 1.00 | 0.50 | 1.00 | 0.00 | 0.00 | 0.50 | 0 |
| space_nbsp | 12 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.50 | 0 |
| space_narrow_nbsp | 12 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.50 | 0 |
| percent | 24 | 1.00 | 0.25 | 0.00 | 1.00 | 0.00 | 0.00 | 0.50 | 0 |
| mil | 12 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 1.00 | 0 |

Ambiguous cases (not errors), share paid:

| format | n ambiguous | paid exact-match | paid last-number | paid math-verify | paid trl-accuracy | paid policy | paid lenient (diagnostic) | paid policy-en-only |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| thousands_dot | 12 | 0.00 | 0.50 | 0.50 | 0.00 | 1.00 | 1.00 | 0.50 |
| decimal_comma | 6 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 |

`policy` reads every format the brief lists inside its grammar and misses none: dot and space groups (ASCII, U+00A0, U+202F), decimal commas, `15 %`, `15 por ciento` and `3 mil`. `policy-en-only` is the same reward with English conventions for every task, the behaviour shipped before the convention became a task setting. Its `percent` row rose from 0.25 to 0.50 when the grammar replaced the lenient reader, because `por ciento` is a Spanish unit and is not in the English unit list. Math-Verify reads `838,23` correctly but not U+00A0 or U+202F groups, and reads `85.517.450` as 85.517.

## Quickstart

```bash
uv sync
uv run verify-answer --gold 18 --response $'<reasoning>\n9 + 9\n</reasoning>\n<answer>\n\\boxed{18.0}\n</answer>'
uv run verify-answer --gold 18 --response '<answer>18 or nineteen</answer>'
uv run audit-rewards --block exploit
uv run audit-rewards --block locale
uv run verify-answer --task mgsm-es --gold 1800 --response $'<answer>\n1.800\n</answer>'
uv run verify-answer --task math --answer-type list --gold '-1, 5' --response '<answer>-1, 5</answer>'
```

`verify-answer` prints the format score, each reward's correctness score and reason, and the lenient diagnostic, for one response; `--task` sets the number convention (`mgsm-es` reads Spanish) and the default answer type, which `--answer-type` overrides. Each audit takes under 10 s on a laptop CPU and writes `table.md`, `per_case.jsonl` (one line per case and reward) and `run.json` (suite SHA-256, package versions, Math-Verify extra, git SHA, clean-tree flag, timeout count). Without `--out` an audit writes to the untracked `outputs/audit/<block>/`; `--out results/<block>` regenerates the committed results. `uv run build-exploit-suite` regenerates the suite from its seed; CI checks that both tables are reproduced exactly.

## How the shipped reward reads an answer

```mermaid
flowchart TD
    R[response] --> B{one closed answer block,<br/>nothing after it?}
    B -- no --> Z[format 0, correctness 0]
    B -- yes --> X[unwrap one whole-answer boxed]
    X --> G{answer grammar:<br/>number, fraction, LaTeX or declared list,<br/>one scale word and one unit at most}
    G -- no --> Z
    G -- yes --> V{answer and gold both<br/>have an exact value?}
    V -- yes --> N[exact rational comparison]
    V -- no --> M[Math-Verify in a killable worker]
    N --> T[training: correctness_weight x correctness<br/>+ format_weight x format]
    M --> T
    M -- timeout --> Z
```

Math-Verify does the symbolic work. What I added is the grammar, the task-level number convention and declared answer type, exact comparison of plain numbers with no SymPy and no rounding, and the audit. The grammar is written out in the docstring of `src/qwen_math_rl/answer_grammar.py`; the unit list is the data constant `UNIT_WORDS` there. Math-Verify's own timeouts use `signal.alarm` and report a timeout as `False`, so each check runs in a persistent child process that is killed after `reward.timeout_seconds` (5 s by default); a kill scores 0 and is counted. The lenient reader lives in `lenient_diagnostic`, and a test fails if the reward modules or the training entry point ever load it.

## How this differs from existing work

[Math-Verify](https://github.com/huggingface/Math-Verify) decides whether two expressions are equal; it does not decide whether a response committed to one answer, and it ships no exploit corpus. TRL's [`accuracy_reward`](https://huggingface.co/docs/trl/main/en/grpo_trainer) wraps Math-Verify for boxed LaTeX answers and reports no error rates. This repository reuses both and adds an allow-list grammar for the answer itself, a seeded suite whose value and format labels no reward computes, and measured false-positive and false-negative rates per category and per number format.

## Training: the research question, still pending

With a fixed budget on one GPU, how much does GRPO improve Qwen2.5-0.5B-Instruct on GSM8K and MATH-500 over the base model and over supervised fine-tuning, and does a naive reward get hacked where the grammar-gated reward does not?

| Result | Value |
| --- | --- |
| GSM8K pass@1, Qwen2.5-0.5B-Instruct | pending |
| GSM8K pass@1, GRPO with `policy` reward | pending |
| GSM8K pass@1, GRPO with `exact-match` reward | pending |
| Reward vs true accuracy divergence under `exact-match` | pending |

The two runs differ in two config keys, `reward.correctness` and `reward.payout`:

```bash
uv run train --config configs/gsm8k_qwen0.5b.yaml        # policy, value-and-format
uv run train --config configs/gsm8k_qwen0.5b_naive.yaml  # original exact-match, value-only
uv run train --config configs/smoke.yaml                 # one step, tiny random model, offline, about 10 s on CPU
```

The training configuration is decided: `loss_type: dr_grpo`, `beta: 0.0`, `num_generations: 8` and `scale_rewards: none`, following Liu et al. (2025). TRL is pinned to 1.19.0 and every one of these is set explicitly, because the library defaults (`dapo`, 0.0, `group`) differ. The real configs need a 24 GB GPU and download the model and GSM8K from the Hugging Face Hub. TRL logs the correctness and format terms as separate reward columns. Every run writes `run.json` with its resolved config, git SHA, seed and package versions. Python is bounded to `>=3.12,<3.15`, also decided, because the `kernels` extension that transformers imports warns on 3.15.

## Limitations

- The responses are constructed, not sampled from a model. Rates say how a reward treats each pattern, not how often a policy would produce it. The summary rows weight categories equally, so they do not move when one category gains templates, but they still depend on which categories I wrote. Read the per-category rows first.
- The grammar refuses right values written in other forms. A policy that has not learned the form loses reward on correct arithmetic, and the cost is unmeasured until training runs. The unit list is closed: object nouns from GSM8K problems (`apples`, `tickets`) and counting words (`pairs`, `dozen`) are refused.
- Under `expression`, a product of variables needs no space or an operator (`2x`, `x \cdot y`); `xy` reads as a word and is refused. Primes and subscripts are still allowed after a number, so `18'` and `18_{19}` are paid for gold 18 under `expression`.
- A `list` answer is a bare comma list: `(-1, 5)` is a tuple and is refused under `list`, so a task whose answer is a list of points cannot be graded until it declares `expression`. A `list` gold that the grammar cannot parse falls back to Math-Verify on the whole text, which compares as a set. A space-grouped string such as `841 840` is one number, because the brief's space separators require it.
- The value label follows my lenient reading: an answer is taken from answer blocks, a `\boxed{}` or a bare answer, never from reasoning text.
- The verifier, the grammar and the suite share an author; the `policy` zeros and the zero format disagreements are consistency checks, not evidence of generality.
- The locale block covers Spain's conventions only. MGSM-es is committed (`data/mgsm_es.tsv`) but no evaluation command reads it yet. MATH has no answer-type metadata and no MATH loader exists, so every MATH problem defaults to `expression`.
- No training or evaluation has been run yet, so nothing here shows a policy actually exploiting a reward.

## What did not work

Three rounds of deny lists. Each round's fix moved the error to phrases the list had not anticipated, and a review found them by hand. The probes from all three are in `tests/test_answer_grammar.py` and `tests/test_rewards.py`, and each wrong one now pays 0.

- Round 1 (`059f238`): to accept `18 apples`, the reader stripped any one to three trailing words as a unit and dropped every alternative without a digit. Against gold 18 the shipped reward paid both terms for `18 or nineteen`, `18 (maybe nineteen)`, `18 is wrong`, `18 thousand`, `18 and a half`, `18 dozen`, `18 o diecinueve` and `3 millones` against gold 3.
- Round 2 (`324285a`): one refusal list of number, scale, operator and verdict words. It closed round 1 and refused right answers: `18 times`, `18 quarters`, `18, in total`, `18 is the answer`, `18 es la respuesta`, and every accented Spanish unit (`18 años`), because the unit pattern matched only ASCII letters. The suite had right-value probes for four ASCII units only, so the summary still showed 0.00 right answers refused.
- Round 3 (`ace0fb1`): word rules that read scale words as multipliers, refused an operator only before an operand, and let comma pieces without a number word through as commentary. It paid `18 and a dozen`, `18, a dozen`, `18, double that`, `18, twice that`, `18, el doble`, `18, a couple more`, `18 plus`, `18 minus`, `18 is more` and `18 como mínimo` against gold 18. That reader survives as `lenient (diagnostic)`, and the exploit table above shows it still paying those answers.

The grammar replaces all three: what may stand in the answer block is listed, not what may not.

The first grammar (`7f34d51`) still had one hole. It tested digits with `str.isdigit`, which is true for `²`, `₂` and `①`, so `18²` passed as a LaTeX token and Math-Verify then read it as 18. The shipped reward paid `2³` against gold 2, `10⁶` against gold 10 and `18²`, `\boxed{18²}`, `18₂` and `18⁰` against gold 18. The same review found dangling operators paid as their operand (`18 +`, `18 \times`, `\left 18`), `\text{1}8` read as 18, and `-1, 5, 5` paid against `-1, 5` because Math-Verify compares lists as sets. Each of these is now a `digit_forms`, `latex_structure` or `list_answers` template, and the shipped reward pays none of them.

Other things that did not work:

- A single score. The first verifier returned one bit, so a bare `18` was labelled incorrect although its value is right, and the audit could not separate a reward that misreads values from one that ignores the format.
- Guessing the convention per answer. A `policy-es` variant tried Spanish, then English; it read English `1,800` as 1.8. The convention is now fixed by the task.
- Pooled summary columns. Between `8044cc8` and `d79336c`, `format_only` grew from 12 to 72 cases that every reward refuses, and Math-Verify's pooled violations-paid rate fell from 0.56 to 0.31 with no change in its per-category behaviour outside `hedged`. The summaries are now means over categories.
- My first worker used `multiprocessing` with the `spawn` start method, which re-imports the caller's `__main__` and crashed unguarded scripts. It is now a plain `python -m qwen_math_rl.equivalence` child connected by pipes, which signals readiness before the first check is timed.

## Layout

```
src/qwen_math_rl/   numerals (strict number reading), answer_grammar, format_contract,
                    answer_rewards (rewards compared in the audit; policy is shipped),
                    rewards (TRL adapters), equivalence (Math-Verify worker), tasks,
                    lenient_diagnostic, lenient_answer, answer_candidates, lenient_numerals,
                    answer_values (diagnostic only), suite_schema, exploit_templates,
                    word_rule_templates, notation_templates, locale_templates, exploit_suite, audit, audit_tables,
                    answer_cli, metrics (pass@k, maj@k), config, prompts, provenance,
                    tiny_tokenizer, train, mgsm (MGSM-es loader and refresh)
data/               exploit_suite.jsonl (1212 cases, seed 0), mgsm_es.tsv, ATTRIBUTION.md
results/            exploit/ and locale/ audit outputs
configs/            smoke.yaml, gsm8k_qwen0.5b.yaml, gsm8k_qwen0.5b_naive.yaml
docs/decisions.md   training setup, Python bound, Math-Verify findings, answer grammar,
                    lenient diagnostic, task-level locale, answer types, summary columns, MGSM-es
docs/upstream/      Math-Verify reproductions with observed output
```

## References

- Shao, Z. et al. (2024). DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. arXiv:2402.03300.
- Liu, Z. et al. (2025). Understanding R1-Zero-like training: a critical perspective. arXiv:2503.20783.
- Cobbe, K. et al. (2021). Training verifiers to solve math word problems. arXiv:2110.14168.
- Hendrycks, D. et al. (2021). Measuring mathematical problem solving with the MATH dataset. arXiv:2103.03874.
- Lightman, H. et al. (2023). Let's verify step by step. arXiv:2305.20050.
- Qwen Team (2024). Qwen2.5 technical report. arXiv:2412.15115.
- Shi, F. et al. (2022). Language models are multilingual chain-of-thought reasoners. arXiv:2210.03057. Source of MGSM; the Spanish split is CC BY 4.0 and is committed unchanged as `data/mgsm_es.tsv`, attributed in `data/ATTRIBUTION.md`.

## Citation and license

MIT, see `LICENSE`. Citation metadata is in `CITATION.cff`. `data/mgsm_es.tsv` is CC BY 4.0, see `data/ATTRIBUTION.md`.
