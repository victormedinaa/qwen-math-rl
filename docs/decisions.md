# Decisions

## Offline smoke run and tests

Context: the smoke run and the test suite downloaded the Qwen tokenizer from the Hub, so they failed without network and CI depended on an external service.

Options: commit a minimal tokenizer fixture, or build a tiny tokenizer in code.

Choice: `qwen_math_rl.tiny_tokenizer.build_tiny_tokenizer` builds a character-level tokenizer over printable ASCII with a plain chat template. Nothing binary is committed and the vocabulary is the same on every machine. When `model.tiny_random` is true, the tokenizer and the model are both built from code.

Consequence: smoke and tests run with no network. `tests/test_offline.py` sets `HF_HUB_OFFLINE=1`, blocks socket connections and name resolution, and builds the smoke model. The real config `configs/gsm8k_qwen0.5b.yaml` still downloads the Qwen tokenizer, the model and GSM8K from the Hub.

## Python upper bound

Context: on Python 3.15 the `kernels` extension that transformers imports raised three `DeprecationWarning`s at import time (a PyO3 class defining `tp_repr` more than once).

Choice: `requires-python = ">=3.12,<3.15"` and `.python-version` set to 3.12, so the extension runs on an interpreter it supports. No warning filters.

Consequence: the bound should be lifted once `kernels` ships a build free of the warning.

## Math-Verify version, install extra and timeouts

Context: the brief asked me to read Math-Verify's source before wrapping it, because its README documents neither timeouts nor a Python requirement.

Findings, from `math_verify/grader.py`, `parser.py` and `utils.py` at the pinned 0.9.0 and from running the suite against it:
- `math-verify[antlr4-13-2]` installs cleanly with uv (antlr4-python3-runtime 4.13.2, latex2sympy2-extended 1.11.0). Every `run.json` under `results/` records the extra and these versions.
- `parse(..., parsing_timeout=5)` and `verify(..., timeout_seconds=5)` default to 5 s and use `signal.alarm`: whole seconds, main thread only (a `ValueError` elsewhere). A timeout is logged and returned as `[]` or `False`, so a caller cannot count it.
- TRL 1.19.0's `accuracy_reward` runs Math-Verify in a separate process and kills it after 30 s; a kill scores 0.0, also uncounted.
- `parse` with defaults pulls a number from free text. With this repository's prompt layout the word `answer` inside `<answer>` acts as an anchor, so `<answer>\n18 or 17\n</answer>` reads as 18. A digit right after the tag (`<answer>18</answer>`) is not extracted at all, because the number pattern needs whitespace or `=` before it.
- LaTeX outside `$...$` is not extracted as LaTeX: `\sqrt{2}` in an answer block is read as the number 2.
- `verify` compares floats after rounding to 6 decimals, so `0.333333` equals `0.3333333`.

Minimal reproductions with observed output are in `docs/upstream/math-verify.md`.

Choice: pin `math-verify[antlr4-13-2]==0.9.0`. Run every check in a persistent worker started with `python -m qwen_math_rl.equivalence`, and kill it after `timeout_seconds` (default 5.0). A killed check returns `TIMEOUT`, scores 0 and is counted in the audit. Inside the worker the policy verifier turns Math-Verify's own timeouts off so there is one timeout, not two. The `math-verify` row in the tables keeps every library default.

Consequence: one extra process per run and about a second of start-up the first time a symbolic check is needed. A plain-number answer to a numeric gold never reaches the worker.

## Answer policy

Context: the original reward paid a bare `18` and the last of several `<answer>` blocks.

Choice: a response earns the correctness reward only if it has exactly one closed `<answer>` block, nothing after it, one unhedged answer inside (at most one `\boxed{}`), and that answer equals the gold. Numeric golds are compared as exact `Decimal` values without SymPy; anything else goes to Math-Verify. A digit-and-separator answer that does not parse under the configured conventions is rejected rather than handed to Math-Verify, which would read `1,5` as 1.5 and `1.234,56` as 1.234.

Consequence: bare, boxed-only and truncated answers score 0 even when the value is right. This is the contract the system prompt states, and the exploit suite labels those cases `incorrect` for that reason. The differences from Math-Verify are pinned by `tests/test_answer_rewards.py::test_documented_differences_from_math_verify`.

## Locale behaviour of the verifier

Context: the locale block measures correct answers written with Spanish conventions. Some strings read differently under English and Spanish conventions (`1.000`, `1,500`).

Options: accept Spanish formats by default; accept them behind a setting; never accept them.

Choice: behind a setting. `PolicyVerifier` takes an ordered tuple of `NumberConvention`s. The shipped default, registered as `policy`, is English only. `policy-es` tries Spanish first and falls back to English. Space-grouped thousands (ASCII, U+00A0, U+202F, U+2009) and `%` are read under both. Under English, `mil` is stripped as a unit word, so `3 mil` reads as 3.

Why English by default: the training prompts and GSM8K golds are English, and `policy-es` reads English thousands commas as decimals (`1,800` as 1.8). That costs 6 of 54 English equivalent-form cases in `results/exploit/table.md`. Both rows are reported in both tables, so neither behaviour is hidden.

Consequence: under the default, Spanish decimal commas and dot-grouped thousands are false negatives, measured in `results/locale/table.md`. A Spanish-language training run should set `reward.correctness: policy-es`.
