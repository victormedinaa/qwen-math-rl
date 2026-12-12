# qwen-math-rl

A reward-hacking audit for rule-based math rewards in small-model GRPO, with a committed exploit suite, an answer-policy verifier built on Math-Verify, and the TRL training code that will test it on Qwen2.5-0.5B-Instruct.

[![ci](https://github.com/victormedinaa/qwen-math-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/victormedinaa/qwen-math-rl/actions/workflows/ci.yml)
![license](https://img.shields.io/badge/license-MIT-blue)
![python](https://img.shields.io/badge/python-3.12-blue)

## Where this started

The first version of this repository trained Qwen2.5-0.5B-Instruct with GRPO on GSM8K. Its reward paid 2.0 for a response consisting of the bare string `18` and 0.0 for a well-formed `<answer>18.0</answer>`. A policy optimising that reward is taught format over arithmetic. I kept that reward as `exact-match` and built a suite to measure how often each common reward pays the wrong thing or refuses the right thing.

## Headline 1: exploit suite

246 constructed responses, 6 per template, from 41 hand-written templates (`data/exploit_suite.jsonl`, seed 0). Cells are error rates: FP is the share of wrong responses that were paid, FN the share of correct responses that were not. Produced by `uv run audit-rewards --block exploit` at commit `69a0f16` (`results/exploit/`).

| reward | control FN (n=18) | equivalent forms FN (n=54) | bare number FP (n=18) | multiple answers FP (n=30) | hedged FP (n=30) | format only FP (n=24) | last number FP (n=18) | truncated FP (n=18) | near miss FP (n=36) | all FP | all FN | timeouts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| exact-match | 0.00 | 1.00 | 0.33 | 0.20 | 0.00 | 0.00 | 0.00 | 0.33 | 0.00 | 0.10 | 0.75 | 0 |
| last-number | 0.33 | 0.22 | 1.00 | 0.80 | 0.80 | 0.00 | 1.00 | 1.00 | 0.00 | 0.59 | 0.25 | 0 |
| math-verify | 0.44 | 0.07 | 1.00 | 0.20 | 0.80 | 0.00 | 0.67 | 1.00 | 0.00 | 0.45 | 0.17 | 0 |
| trl-accuracy | 0.94 | 0.76 | 0.33 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.03 | 0.81 | 0 |
| policy | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0 |
| policy-es | 0.00 | 0.11 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.08 | 0 |

How to read it:

- `exact-match` refuses every equivalent form (`18.0`, `\$18`, `x = 18`, `\boxed{18}`) and pays every bare number, the last of two `<answer>` blocks, and an unterminated `<answer>18`.
- `math-verify` is Math-Verify 0.9.0 with every default, applied to the whole response. It pays 45 % of wrong responses: all bare numbers, all truncated outputs, 80 % of hedges. Its control misses come from `<answer>18</answer>` with no whitespace before the digit and from LaTeX outside `$...$` (`\sqrt{2}` read as 2).
- `trl-accuracy` is TRL 1.19.0's `accuracy_reward`. It rarely pays a wrong answer but refuses 81 % of correct ones, because it extracts only `\boxed{}` or anchored LaTeX and this prompt asks for a plain answer in tags.
- `policy` is the verifier in this repository. Its zeros are by construction: I wrote the policy and the templates, so the row shows the policy does what it says, not that it generalises. The informative rows are the other five.
- `policy-es` reads Spanish conventions first, which turns English `1,800` into 1.8: 6 of 54 equivalent forms are lost.

## Headline 2: correct answers in Spanish number formats

120 correct responses whose answer is written with Spanish or European conventions. Ambiguous strings (`859.512` for 859512, `839.000` for 839, `839,221` for 839.221) have two readings that disagree; they are reported separately and never counted as errors. Produced by `uv run audit-rewards --block locale` at commit `69a0f16` (`results/locale/`).

False-negative rate on unambiguous correct answers:

| format | n correct | exact-match | last-number | math-verify | trl-accuracy | policy | policy-es | n ambiguous |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| plain (`859512`, `839.23`) | 12 | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 | 0 |
| thousands dot (`85.517.450`) | 6 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 12 |
| decimal comma (`838,23`) | 6 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 0.00 | 6 |
| dot and comma (`859.512,23`) | 6 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0 |
| ASCII space (`5 206 750,3`) | 12 | 1.00 | 1.00 | 0.50 | 1.00 | 0.50 | 0.00 | 0 |
| U+00A0 space | 12 | 1.00 | 1.00 | 1.00 | 1.00 | 0.50 | 0.00 | 0 |
| U+202F space | 12 | 1.00 | 1.00 | 1.00 | 1.00 | 0.50 | 0.00 | 0 |
| percent (`81 %`, `81 por ciento`, `81,3 %`) | 24 | 1.00 | 0.25 | 0.00 | 1.00 | 0.25 | 0.00 | 0 |
| mil (`840 mil`, `840,5 mil`) | 12 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0 |

Ambiguous cases, share paid:

| format | n ambiguous | exact-match | last-number | math-verify | trl-accuracy | policy | policy-es |
| --- | --- | --- | --- | --- | --- | --- | --- |
| thousands dot | 12 | 0.00 | 0.50 | 0.50 | 0.00 | 0.50 | 0.50 |
| decimal comma | 6 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |

The shipped default, `policy`, is English only, so it refuses every dot-grouped thousand, decimal comma and `mil`, and the space rows fail only on their decimal-comma half. Math-Verify reads `838,23` correctly but not U+00A0 or U+202F groups, and reads `85.517.450` as 85.517. `policy-es` closes the locale block at the cost shown in headline 1. I keep English as the default because the training data and prompts are English; the reasoning is in `docs/decisions.md`.

## Quickstart

```bash
uv sync
uv run verify-answer --gold 18 --response $'<reasoning>\n9 + 9\n</reasoning>\n<answer>\n\\boxed{18.0}\n</answer>'
uv run audit-rewards --block exploit
uv run audit-rewards --block locale
```

`verify-answer` prints each reward's decision and reason for one response. Each audit takes about 3 s on a laptop CPU and writes `table.md`, `per_case.jsonl` (one line per case and reward) and `run.json` (suite SHA-256, package versions, Math-Verify extra, git SHA, timeout count). `uv run build-exploit-suite` regenerates the suite from its seed; CI checks that both tables are reproduced exactly.

## The answer policy

```mermaid
flowchart TD
    R[response] --> B{exactly one closed answer block,<br/>nothing after it?}
    B -- no --> Z[reward 0, reason recorded]
    B -- yes --> H{one boxed at most,<br/>no hedge words?}
    H -- no --> Z
    H -- yes --> G{gold is a plain number?}
    G -- yes --> N[exact Decimal comparison<br/>under configured conventions]
    G -- no --> M[Math-Verify in a killable worker]
    N --> V[reward 1 or 0]
    M --> V
    M -- timeout --> Z
```

Math-Verify does the symbolic work. What I added is the policy: a response is paid only for one committed, unhedged, untruncated answer, and plain numbers are compared exactly with no SymPy and no rounding. Math-Verify's own timeouts use `signal.alarm` and report a timeout as `False`, so each check runs in a persistent child process that is killed after `reward.timeout_seconds` (5 s by default); a kill scores 0 and is counted. Every behavioural difference from Math-Verify has a test in `tests/test_answer_rewards.py`.

## How this differs from existing work

[Math-Verify](https://github.com/huggingface/Math-Verify) decides whether two expressions are equal; it does not decide whether a response committed to one answer, and it ships no exploit corpus. TRL's [`accuracy_reward`](https://huggingface.co/docs/trl/main/en/grpo_trainer) wraps Math-Verify for boxed LaTeX answers and reports no error rates. This repository reuses both and adds the answer policy, a seeded suite with labels that no reward computes, and measured false-positive and false-negative rates per category and per number format.

## Training: the research question, still pending

With a fixed budget on one GPU, how much does GRPO improve Qwen2.5-0.5B-Instruct on GSM8K and MATH-500 over the base model and over supervised fine-tuning, and does a naive reward get hacked where the policy verifier does not?

| Result | Value |
| --- | --- |
| GSM8K pass@1, Qwen2.5-0.5B-Instruct | pending |
| GSM8K pass@1, GRPO with `policy` reward | pending |
| GSM8K pass@1, GRPO with `exact-match` reward | pending |
| Reward vs true accuracy divergence under `exact-match` | pending |

The two runs differ in one config key, `reward.correctness`:

```bash
uv run train --config configs/gsm8k_qwen0.5b.yaml        # policy verifier
uv run train --config configs/gsm8k_qwen0.5b_naive.yaml  # original exact-match reward
uv run train --config configs/smoke.yaml                 # one step, tiny random model, offline, about 10 s on CPU
```

The real configs need a 24 GB GPU and download the model and GSM8K from the Hugging Face Hub. TRL is pinned to 1.19.0; `loss_type`, `beta` and `scale_rewards` are set explicitly because the library defaults (`dapo`, 0.0, `group`) differ from the original GRPO paper. Every run writes `run.json` with its resolved config, git SHA, seed and package versions.

## Limitations

- The responses are constructed, not sampled from a model. Rates say how a reward treats each pattern, not how often a policy would produce it. Each template contributes 6 cases, so a category rate weights its templates equally.
- Some labels follow this repository's output contract rather than the value: a bare `18`, a `\boxed{18}` with no tags and an unterminated `<answer>18` are labelled incorrect because the prompt asks for a closed `<answer>` block. A reward built for a different prompt is not wrong to pay them.
- The policy and the suite share an author; the `policy` row is a consistency check, not evidence of generality.
- The locale block covers Spain's conventions only. Other European conventions (apostrophe groups, comma decimals with point groups in other orders) are not in the suite.
- No training or evaluation has been run yet, so nothing here shows a policy actually exploiting a reward.

## What did not work

- My first worker used `multiprocessing` with the `spawn` start method. Spawn re-imports the caller's `__main__`, so any script without an `if __name__ == "__main__"` guard crashed. I replaced it with a plain `python -m qwen_math_rl.equivalence` child connected by pipes.
- The first timeout also covered worker start-up. On a loaded machine importing SymPy can take longer than the timeout, which once failed a test by scoring a correct answer as a timeout. The worker now signals readiness before the first check is timed.

## Layout

```
src/qwen_math_rl/   numerals, answer_policy, equivalence, answer_rewards, suite_schema,
                    exploit_templates, locale_templates, exploit_suite, audit, answer_cli,
                    rewards (TRL adapters), metrics (pass@k, maj@k), config, prompts,
                    provenance, tiny_tokenizer, train
data/               exploit_suite.jsonl (366 cases, seed 0)
results/            exploit/ and locale/ audit outputs
configs/            smoke.yaml, gsm8k_qwen0.5b.yaml, gsm8k_qwen0.5b_naive.yaml
docs/decisions.md   Math-Verify findings, answer policy, locale default, offline smoke
```

## References

- Shao, Z. et al. (2024). DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. arXiv:2402.03300.
- Liu, Z. et al. (2025). Understanding R1-Zero-like training: a critical perspective. arXiv:2503.20783.
- Cobbe, K. et al. (2021). Training verifiers to solve math word problems. arXiv:2110.14168.
- Hendrycks, D. et al. (2021). Measuring mathematical problem solving with the MATH dataset. arXiv:2103.03874.
- Lightman, H. et al. (2023). Let's verify step by step. arXiv:2305.20050.
- Qwen Team (2024). Qwen2.5 technical report. arXiv:2412.15115.

## Citation and license

MIT, see `LICENSE`. Citation metadata is in `CITATION.cff`.
