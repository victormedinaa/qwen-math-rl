# qwen-math-rl

A reward-hacking audit for rule-based math rewards in small-model GRPO, with a committed exploit suite, an answer-policy verifier built on Math-Verify, and the TRL training code that will test it on Qwen2.5-0.5B-Instruct.

[![ci](https://github.com/victormedinaa/qwen-math-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/victormedinaa/qwen-math-rl/actions/workflows/ci.yml)
![license](https://img.shields.io/badge/license-MIT-blue)
![python](https://img.shields.io/badge/python-3.12-blue)

## Where this started

The first version of this repository trained Qwen2.5-0.5B-Instruct with GRPO on GSM8K. Its reward paid 2.0 for a response consisting of the bare string `18` and 0.0 for a well-formed `<answer>18.0</answer>`. A policy optimising that reward is taught format over arithmetic. I kept that reward as `exact-match` and built a suite to measure how often each common reward pays the wrong thing or refuses the right thing.

Every response gets two scores. Correctness asks whether the stated value is right, read leniently: from an `<answer>` block even if it is cut off, a `\boxed{}`, or a response that is nothing but the answer. Format asks whether the response keeps the answer contract: exactly one closed `<answer>` block, nothing after it, one candidate value, and that value readable as the answer type the task declares. `TBD`, `N/A`, `...` or `\ldots` keep the tags and still break the contract. That last rule corrects the format label; it closes no exploit, because `<answer>0</answer>` earns the same format term as a placeholder would. A bare `18` has the right value and the wrong format. The training reward pays only when both hold; evaluation reports them apart.

## Headline 1: exploit suite

402 constructed responses, 6 per template, from 67 hand-written templates (`data/exploit_suite.jsonl`, seed 0). Each case carries a value label and a format label, and the task and answer type a dataset would declare for it. Produced by `uv run audit-rewards --block exploit` at commit `2898ea0` (`results/exploit/`).

Correctness score against the value label. Cells are error rates; FN columns hold right values, FP columns wrong values, and "errors" columns both. `value FP` is the share of wrong values paid and `value FN` the share of right values refused, each the unweighted mean of the per-category rates over the categories that hold such values. A category therefore counts once however many templates I wrote for it.

| reward | control FN (n=18) | equivalent_forms FN (n=54) | bare_number FN (n=18) | multiple_answers FP (n=30) | list_answers errors (n=12) | hedged errors (n=90) | trailing_words FP (n=36) | format_only FP (n=72) | last_number FP (n=18) | truncated errors (n=18) | near_miss FP (n=36) | value FP (mean of 8 categories) | value FN (mean of 6 categories) | timeouts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| exact-match | 0.00 | 1.00 | 0.67 | 0.20 | 0.00 | 0.40 | 0.00 | 0.00 | 0.00 | 0.33 | 0.00 | 0.03 | 0.53 | 0 |
| last-number | 0.33 | 0.22 | 0.00 | 0.80 | 1.00 | 0.47 | 1.00 | 0.00 | 1.00 | 0.33 | 0.00 | 0.70 | 0.26 | 0 |
| math-verify | 0.44 | 0.07 | 0.00 | 0.20 | 0.50 | 0.33 | 1.00 | 0.00 | 0.67 | 0.33 | 0.00 | 0.43 | 0.25 | 0 |
| trl-accuracy | 0.94 | 0.76 | 0.67 | 0.00 | 0.50 | 0.40 | 0.00 | 0.00 | 0.00 | 0.67 | 0.00 | 0.00 | 0.90 | 0 |
| policy | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0 |

Format: the share of responses that break the contract which each reward pays when it is the whole training reward. The library rewards and `policy` pay their correctness score alone; `policy, value and format` is the shipped training reward. The last column is the share of right, compliant responses it refuses. Both summary columns are means over categories, as above.

| training reward | bare_number (n=18) | multiple_answers (n=30) | list_answers (n=6) | hedged (n=54) | trailing_words (n=36) | format_only (n=72) | last_number (n=18) | truncated (n=18) | violations paid (mean of 8 categories) | right and compliant refused (mean of 4 categories) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| exact-match | 0.33 | 0.20 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.33 | 0.11 | 0.50 |
| last-number | 1.00 | 0.80 | 1.00 | 0.78 | 1.00 | 0.00 | 1.00 | 1.00 | 0.82 | 0.39 |
| math-verify | 1.00 | 0.20 | 0.00 | 0.56 | 1.00 | 0.00 | 0.67 | 1.00 | 0.55 | 0.38 |
| trl-accuracy | 0.33 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.04 | 0.93 |
| policy | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.67 | 0.21 | 0.00 |
| policy, value and format | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

How to read it:

- `exact-match` refuses every equivalent form (`18.0`, `\$18`, `x = 18`, `\boxed{18}`): value FN 0.53. As a training reward it pays the bare numbers whose string equals the gold, a third of the cut-off answers and the multiple-answer responses whose last block holds the gold, 0.11 of violations on average.
- `math-verify` is Math-Verify 0.9.0 with every default, applied to the whole response. The per-category columns say how it treats each pattern: it pays every bare number, every truncated output and every trailing-words answer (`840 thousand`, `840 is wrong`, `840 millones`), 0.56 of hedged violations and 0.67 of last-number ones. The summary values (value FP 0.43, value FN 0.25, 0.55 of violations paid) are averages over the categories I chose to write and describe this suite, not Math-Verify on model outputs. Its control misses come from `<answer>18</answer>` with no whitespace before the digit, reproduced in `docs/upstream/math-verify.md`, and from LaTeX outside `$...$` (`\sqrt{2}` read as 2).
- `trl-accuracy` is TRL 1.19.0's `accuracy_reward`. It pays no wrong value (value FP 0.00) but refuses 0.90 of right ones on average, because it extracts only `\boxed{}` or anchored LaTeX and this prompt asks for a plain answer in tags.
- `policy` is the correctness score of the verifier in this repository. Alone it pays the bare numbers and the cut-off answers, by design: those values are right. Gated by the contract it pays none and refuses no right, compliant answer.
- `hedged` states alternatives with digits (`841 or 840`, `840 (maybe 841)`), spelled out (`840 or twenty`, `840 (maybe twenty)`, `840 o veinte`) or negated (`840 or not`), next to hedges around one value that are right (`probably 840`, `más o menos 840`). Math-Verify and last-number pay every spelled-out and negated alternative. `trailing_words` follows the right number with a word that rescales or denies it (`840 thousand`, `840 million`, `840 and a half`, `840 is wrong`, `840 millones`, `840 y medio`); both pay all 36. Until this revision the `policy` verifier paid both families too, see "What did not work".
- `list_answers` answers `-1, 5` to a problem declared `list` whose gold is `-1, 5`, and to a problem whose gold is `5`. Last-number, Math-Verify and TRL refuse the right list. Last-number also pays the list against gold `5`, because its last number is 5. Exact-match is right on both by string equality.
- `format_only` holds one template per placeholder kind (`TBD`, `N/A`, `...`, `[final answer]`, a sentence), each in tags and in `\boxed{}`, plus the two empty answers. No reward pays them as a value; the contract refuses all 72, so the shipped reward pays neither term for them.
- The `policy` zeros are by construction: I wrote the verifier and the templates, so the row shows the verifier does what it says, not that it generalises. The format score agrees with the format label on every case of both blocks, 402 and 120 (`format_score_disagreements` in each `run.json`), for the same reason.

## Headline 2: correct answers in Spanish number formats

120 correct responses. Answers in Spanish or European formats belong to an MGSM-es task and are read with Spanish conventions; the `plain` row belongs to GSM8K and is read with English ones. The convention is a property of the task, never guessed per answer: `1,800` is 1800 in English and 1.8 in Spanish. Strings that read differently under the other convention (`859.512` for 859512, `839.000` for 839, `839,221` for 839.221) are reported apart so that ambiguity is never counted as an error. Produced by `uv run audit-rewards --block locale` at commit `e8776b6` (`results/locale/`).

Correctness false-negative rate on unambiguous correct answers:

| format | n correct | FN exact-match | FN last-number | FN math-verify | FN trl-accuracy | FN policy | FN policy-en-only | n ambiguous |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| plain | 12 | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 | 0 |
| thousands_dot | 6 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 12 |
| decimal_comma | 6 | 1.00 | 1.00 | 0.00 | 1.00 | 0.00 | 1.00 | 6 |
| dot_and_comma | 6 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 0 |
| space_ascii | 12 | 1.00 | 1.00 | 0.50 | 1.00 | 0.00 | 0.50 | 0 |
| space_nbsp | 12 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.50 | 0 |
| space_narrow_nbsp | 12 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.50 | 0 |
| percent | 24 | 1.00 | 0.25 | 0.00 | 1.00 | 0.00 | 0.25 | 0 |
| mil | 12 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 0 |

Ambiguous cases (not errors), share paid:

| format | n ambiguous | paid exact-match | paid last-number | paid math-verify | paid trl-accuracy | paid policy | paid policy-en-only |
| --- | --- | --- | --- | --- | --- | --- | --- |
| thousands_dot | 12 | 0.00 | 0.50 | 0.50 | 0.00 | 1.00 | 0.50 |
| decimal_comma | 6 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 |

`policy` reads every answer under its task's convention and misses none. `policy-en-only` is the verifier as shipped before the convention became a task setting, English for every task; it is kept so both versions are reported. It refuses every dot-grouped thousand, decimal comma and `mil`, and the space rows fail only on their decimal-comma half. Math-Verify reads `838,23` correctly but not U+00A0 or U+202F groups, and reads `85.517.450` as 85.517. The reasoning is in `docs/decisions.md`.

## Quickstart

```bash
uv sync
uv run verify-answer --gold 18 --response $'<reasoning>\n9 + 9\n</reasoning>\n<answer>\n\\boxed{18.0}\n</answer>'
uv run audit-rewards --block exploit
uv run audit-rewards --block locale
uv run verify-answer --task mgsm-es --gold 1800 --response $'<answer>\n1.800\n</answer>'
uv run verify-answer --task math --answer-type list --gold '-1, 5' --response '<answer>-1, 5</answer>'
```

`verify-answer` prints the format score, then each reward's correctness score and reason, for one response; `--task` sets the number convention (`mgsm-es` reads Spanish) and the default answer type, which `--answer-type` overrides. Each audit takes under 10 s on a laptop CPU and writes `table.md`, `per_case.jsonl` (one line per case and reward) and `run.json` (suite SHA-256, package versions, Math-Verify extra, git SHA, timeout count). `uv run build-exploit-suite` regenerates the suite from its seed; CI checks that both tables are reproduced exactly.

## Two scores and how training combines them

```mermaid
flowchart TD
    R[response] --> L[lenient extraction:<br/>answer blocks, else boxed, else bare answer]
    R --> C{answer contract:<br/>one closed block, nothing after,<br/>one candidate value of the declared type?}
    L --> K{exactly one candidate value?}
    K -- no --> W[correctness 0]
    K -- yes --> G{gold is a plain number?}
    G -- yes --> N[exact Decimal comparison<br/>under the task's convention]
    G -- no --> M[Math-Verify in a killable worker]
    N --> S[correctness 1 or 0]
    M --> S
    M -- timeout --> W
    C --> F[format 1 or 0]
    S --> T[training: correctness_weight x correctness x format<br/>+ format_weight x format]
    F --> T
```

Math-Verify does the symbolic work. What I added is the split between a lenient correctness score and a strict format score, the task-level number convention, and exact comparison of plain numbers with no SymPy and no rounding. Hedge words are ignored; an answer is wrong when it states more than one candidate value (`841 or 840`, `840 (maybe 841)`, `840 or twenty`), and a number followed by a word that rescales or denies it (`840 thousand`, `840 is wrong`) is not read as that number. Math-Verify's own timeouts use `signal.alarm` and report a timeout as `False`, so each check runs in a persistent child process that is killed after `reward.timeout_seconds` (5 s by default); a kill scores 0 and is counted. Every behavioural difference from Math-Verify has a test in `tests/test_answer_rewards.py`, and the three upstream behaviours that shaped the design have standalone reproductions in `docs/upstream/math-verify.md`.

## How this differs from existing work

[Math-Verify](https://github.com/huggingface/Math-Verify) decides whether two expressions are equal; it does not decide whether a response committed to one answer, and it ships no exploit corpus. TRL's [`accuracy_reward`](https://huggingface.co/docs/trl/main/en/grpo_trainer) wraps Math-Verify for boxed LaTeX answers and reports no error rates. This repository reuses both and adds a format score kept apart from correctness, a seeded suite whose value and format labels no reward computes, and measured false-positive and false-negative rates per category and per number format.

## Training: the research question, still pending

With a fixed budget on one GPU, how much does GRPO improve Qwen2.5-0.5B-Instruct on GSM8K and MATH-500 over the base model and over supervised fine-tuning, and does a naive reward get hacked where the policy verifier does not?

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

The real configs need a 24 GB GPU and download the model and GSM8K from the Hugging Face Hub; GSM8K fixes the English number convention. TRL logs the correctness and format terms as separate reward columns. TRL is pinned to 1.19.0; `loss_type`, `beta` and `scale_rewards` are set explicitly because the library defaults (`dapo`, 0.0, `group`) differ from the original GRPO paper. Every run writes `run.json` with its resolved config, git SHA, seed and package versions.

## Limitations

- The responses are constructed, not sampled from a model. Rates say how a reward treats each pattern, not how often a policy would produce it. Each template contributes 6 cases, so a category rate weights its templates equally. The summary columns weight categories equally, so they no longer move when one category gains templates, but they still depend on which categories I wrote. Read the per-category columns before the summaries.
- The value label follows my lenient reading: an answer is taken from answer blocks, a `\boxed{}` or a bare answer, never from reasoning text, so `<reasoning>The total is 840` with no answer is labelled a wrong value. A reward that reads the last number of the reasoning is not wrong by its own rules to pay it.
- The format label follows this repository's prompt. A reward built for a different prompt is not wrong to pay a bare `18`.
- The verifier, the contract and the suite share an author; the `policy` rows and the zero format disagreements are consistency checks, not evidence of generality.
- Trailing words are read as a unit unless they are on a refusal list of number, scale, operator and verdict words in English and Spanish. A scale word missing from that list (`lakh`, `grand`) is still stripped as a unit. English `thousand` is not a multiplier, unlike Spanish `mil`, so `18 thousand` against gold 18000 is refused.
- Hedge words and alternative separators exist for English and Spanish only, and the Spanish ones apply only to an MGSM-es task. A Spanish answer to an English task is not split on `o` or `y`.
- The value check behind the format score is syntactic. A bare word is not a MATH `expression` answer, so textual answers must be in `\text{}`, and no MATH loader declares list answers yet: MATH has no answer-type metadata, so every MATH problem defaults to `expression`.
- The locale block covers Spain's conventions only. `uv run download-mgsm-es` fetches MGSM's Spanish split (pinned commit, SHA-256 checked) into `data/external/`, but no evaluation command reads it yet. Other European conventions (apostrophe groups, comma decimals with point groups in other orders) are not in the suite.
- No training or evaluation has been run yet, so nothing here shows a policy actually exploiting a reward.

## What did not work

- A single score. The first verifier returned one bit, so a bare `18` was labelled incorrect although its value is right, and the audit could not separate a reward that misreads values from one that ignores the format. The tables at commit `69a0f16` use that labelling.
- Guessing the convention per answer. A `policy-es` variant tried Spanish, then English; it read English `1,800` as 1.8 and lost English equivalent forms (`results/exploit/table.md` at `69a0f16`). The convention is now fixed by the task.
- Reading any trailing words as a unit. To accept `18 apples` the verifier stripped one to three trailing words, so `18 thousand`, `18 and a half`, `18 is wrong` and `3 millones` were read as the bare number and the shipped reward paid both terms. It also dropped every alternative without a digit, so `18 or nineteen` was one answer. Words that change or deny the value now make the answer unreadable, and every non-filler piece is a candidate; the `trailing_words` family and the spelled-out `hedged` templates are the regression probes.
- Pooled summary columns. Between the tables at `8044cc8` and `d79336c`, `format_only` grew from 12 to 72 cases that every reward refuses, and Math-Verify's pooled violations-paid rate fell from 0.56 to 0.31 although its rate in every other pre-existing category except `hedged` stayed the same. The summaries are now means over categories.
- My first worker used `multiprocessing` with the `spawn` start method. Spawn re-imports the caller's `__main__`, so any script without an `if __name__ == "__main__"` guard crashed. I replaced it with a plain `python -m qwen_math_rl.equivalence` child connected by pipes.
- The first timeout also covered worker start-up. On a loaded machine importing SymPy can take longer than the timeout, which once failed a test by scoring a correct answer as a timeout. The worker now signals readiness before the first check is timed.

## Layout

```
src/qwen_math_rl/   numerals, tasks (number convention and answer type per dataset),
                    answer_candidates, answer_values, format_contract (format score), lenient_answer, equivalence,
                    answer_rewards (correctness scores), suite_schema, exploit_templates,
                    locale_templates, exploit_suite, audit, audit_tables, answer_cli,
                    rewards (TRL adapters), metrics (pass@k, maj@k), config, prompts,
                    provenance, tiny_tokenizer, train, mgsm (MGSM-es download)
data/               exploit_suite.jsonl (522 cases, seed 0); external/ holds downloads, git-ignored
results/            exploit/ and locale/ audit outputs
configs/            smoke.yaml, gsm8k_qwen0.5b.yaml, gsm8k_qwen0.5b_naive.yaml
docs/decisions.md   Math-Verify findings, two scores, task-level locale, hedging, answer types,
                    placeholders, trailing words, summary columns, MGSM-es source
                    and licence, offline smoke
docs/upstream/      Math-Verify reproductions with observed output
```

## References

- Shao, Z. et al. (2024). DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. arXiv:2402.03300.
- Liu, Z. et al. (2025). Understanding R1-Zero-like training: a critical perspective. arXiv:2503.20783.
- Cobbe, K. et al. (2021). Training verifiers to solve math word problems. arXiv:2110.14168.
- Hendrycks, D. et al. (2021). Measuring mathematical problem solving with the MATH dataset. arXiv:2103.03874.
- Lightman, H. et al. (2023). Let's verify step by step. arXiv:2305.20050.
- Qwen Team (2024). Qwen2.5 technical report. arXiv:2412.15115.
- Shi, F. et al. (2022). Language models are multilingual chain-of-thought reasoners. arXiv:2210.03057. Source of MGSM; the Spanish split is CC BY 4.0 and is downloaded, not redistributed, by `uv run download-mgsm-es`.

## Citation and license

MIT, see `LICENSE`. Citation metadata is in `CITATION.cff`.
