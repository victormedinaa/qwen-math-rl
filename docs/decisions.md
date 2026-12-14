# Decisions

## Offline smoke run and tests

Context: the smoke run and the test suite downloaded the Qwen tokenizer from the Hub, so they failed without network and CI depended on an external service.

Options: commit a minimal tokenizer fixture, or build a tiny tokenizer in code.

Choice: `qwen_math_rl.tiny_tokenizer.build_tiny_tokenizer` builds a character-level tokenizer over printable ASCII with a plain chat template. Nothing binary is committed and the vocabulary is the same on every machine. When `model.tiny_random` is true, the tokenizer and the model are both built from code.

Consequence: smoke and tests run with no network. `tests/test_offline.py` sets `HF_HUB_OFFLINE=1`, blocks socket connections and name resolution, and builds the smoke model. The real config `configs/gsm8k_qwen0.5b.yaml` still downloads the Qwen tokenizer, the model and GSM8K from the Hub.

## Python upper bound (decided)

Context: on Python 3.15 the `kernels` extension that transformers imports raised three `DeprecationWarning`s at import time (a PyO3 class defining `tp_repr` more than once).

Choice: `requires-python = ">=3.12,<3.15"` and `.python-version` set to 3.12, so the extension runs on an interpreter it supports. No warning filters. The author confirmed this bound.

Consequence: the bound is lifted only once `kernels` ships a build free of the warning.

## Training configuration (decided)

Context: TRL 1.19.0 defaults to `loss_type: dapo`, `beta: 0.0` and `scale_rewards: group`, which differ from the original GRPO recipe, and the brief asked for every relevant argument to be set explicitly.

Choice: `configs/gsm8k_qwen0.5b.yaml` and the naive config set `loss_type: dr_grpo`, `beta: 0.0`, `num_generations: 8` and `scale_rewards: none`, following Liu et al. (2025), arXiv:2503.20783, which argues that per-response length normalisation and per-group standard-deviation scaling bias GRPO. The author confirmed this configuration. The values from the old notebook recipe (`adam_beta2`, fp32 on a T4) were dropped.

Consequence: the M6 ablations (`grpo` against `dr_grpo`, `beta` 0 against 0.04, group sizes 4, 8 and 16) vary one key at a time from this base.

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

## The answer grammar is an allow-list

Context: three review rounds broke the deny-list reading of the answer block in turn. Round 1: stripping any trailing words as a unit paid `18 thousand`, `18 is wrong` and `18 or nineteen` against gold 18. Round 2: one refusal list for those words refused right answers (`18 times`, `18 quarters`, `18 is the answer`, `18 años`). Round 3: relaxing the list for commentary and trailing operators paid `18 and a dozen`, `18, double that`, `18, el doble`, `18 plus`, `18 is more` and `18 como mínimo`. Each fix moved the error to a phrase no list had anticipated, and natural language has no end of such phrases.

Options: a fourth, longer deny list; an allow-list grammar for what may stand in the answer block, with everything else a format violation.

Choice: the grammar in `qwen_math_rl.answer_grammar`, whose docstring is the specification. An answer is one line holding a number written in the task's convention (sign, leading decimal separator allowed, thousands groups only with the task's mark or a space), a fraction (`a/b`, `\frac{a}{b}`), a LaTeX expression over allow-listed tokens and commands, or, when the task declares `list`, such elements separated by `, `. A quantity may carry one scale word of the task's language (`thousand`, `million`; `mil`, `millones`) and at most one unit from `UNIT_WORDS` or `UNIT_SYMBOLS`, data constants with English and Spanish entries, plurals and accents (`días`, `kilómetros`). A single `\boxed{}` may wrap the whole answer. The format term and the `policy` correctness term both read only this grammar; `policy` compares quantities and fractions with the gold as exact rationals and sends anything else to Math-Verify. The system prompt states the grammar with examples that a test parses.

Consequence: every wrong answer from the three rounds pays 0 in both terms (`tests/test_rewards.py`). Right values with words outside the grammar (`18 times`, `18, in total`, `probably 18`, `18 apples`, `x = 18` under a scalar task) also pay 0: the reward now asks the model to write the answer in a fixed form, and the prompt tells it which. The unit list is closed, so an object noun from a GSM8K problem (`apples`, `tickets`) is refused; that is the price of not guessing which words change a value. A space-grouped string such as `841 840` on one line is one number, as the brief's space separators require; a line break between two numbers breaks the grammar. Under `expression`, a single-letter variable may not be set apart from another operand by a space (`18 o 19`, `x y`), so products are written `2x` or `x \cdot y`, and `xy` is refused as a word. The property tests check that generated grammatical answers are accepted at their value and that appending or prepending any word that is not an allowed unit or scale word breaks them.

## Grammar tightening after the fourth review

Context: the first grammar tested digits with `str.isdigit` and regular expressions with `\d`, both true for `²`, `₂`, `①` and fullwidth digits, so `18²` passed as a LaTeX token and Math-Verify read it as 18. The `latex` production accepted an operator with nothing after it (`18 +`, `\left 18`), `\text{}` groups were stripped before the quantity was read (`\text{1}8` read as 18), and lists went to Math-Verify, which compares them as sets (`-1, 5, 5` equalled `-1, 5`). The same review counted `18.` as the commonest right answer the grammar refused.

Options: map non-ASCII digits to ASCII; refuse them. Compare lists as sets, as tuples, or as multisets. Allow any trailing punctuation, or one full stop.

Choice: digits are `[0-9]` everywhere the reward reads (`numerals`, `answer_grammar`); any other digit character makes the answer ungrammatical, and a hypothesis property inserts one at every position of generated answers. Every operator needs an operand after it, only a sign may open an expression, and `\left` pairs with a later `\right` around a bracket. A `\text{}` group in a quantity must hold exactly one unit or scale word. A `list` answer is compared with the gold as a multiset of the gold's length, in any order; a bracketed comma group (`(-1, 5)`) is a tuple or an interval and is refused under `list`, so several values have one written form. One final full stop is dropped before parsing, also after a whole-answer box (`\boxed{18}.`); a second stop, a stop after a space and a final comma are not, so `18,` keeps its meaning in neither convention and `18. 5` stays refused.

Consequence: the review's probes pay 0 in both terms in English and Spanish under `scalar` and `expression` (`tests/test_answer_grammar.py`, `tests/test_answer_rewards.py`) and are suite templates (`notation_templates`). The `last-number` baseline keeps Python's `\d`, because it reproduces the common regex reward rather than the shipped one. `18'` and `18_{19}` are still paid under `expression`; I left primes and subscripts after numbers alone because MATH answers use them after variables and I have no MATH loader to measure the cost of a narrower rule.

## Audits write to outputs/ by default

Context: `audit-rewards` without `--out` overwrote the committed `results/`, so the quickstart dirtied the tree and the next run recorded `tracked_files_clean: false`.

Choice: the default output is `outputs/audit/<block>/`, which git ignores. Regenerating committed results takes `--out results/<block>`, on a clean tree, as the README states.

## Lenient reading is an evaluation diagnostic

Context: before the grammar, the correctness score read values leniently: any answer block, closed or cut off, else a `\boxed{}`, else a bare answer, with hedges removed and words after a number read by rule. That machinery is what the reviews kept breaking.

Choice: it survives only as the audit column `lenient (diagnostic)` and one line of `verify-answer` (`qwen_math_rl.lenient_diagnostic`, with `lenient_answer`, `answer_candidates` and `lenient_numerals`). It is not in the reward registry, and `tests/test_lenient_diagnostic.py` imports the reward modules and the training entry point in a fresh interpreter and fails if any lenient module is loaded.

Consequence: the value labels of the suite still follow the lenient reading, so the correctness table can show which right values a reward refuses for their form. The diagnostic itself still pays the round-3 wrong answers (`18, double that`, `18 plus`, `18 como mínimo`); the exploit table shows it.

## Number convention is a task setting

Context: the locale block measures correct answers written with Spanish conventions. Some strings read differently under English and Spanish conventions: `1,800` is 1800 in English and 1.8 in Spanish, `1.000` is 1 or 1000. The answer alone cannot settle it.

Options: guess per answer (try one convention, fall back to the other); an English-only verifier with a Spanish variant chosen by name; a convention fixed by the task.

Choice: the task fixes it. `qwen_math_rl.tasks` maps each dataset to a convention: GSM8K and MATH are English, MGSM-es is Spanish. Every reward is called with a `Reference(gold, locale)`; training takes the locale from `data.source`, the audit from each suite case's `task`, and `verify-answer` from `--task`. The policy verifier reads an answer under that one convention and never falls back. Gold strings are always read as datasets write them (English).

Consequence: an English task rejects `1,5` and a Spanish task rejects `0.5` and reads `1,800` as 1.8, by design. The earlier `policy-es` reward, which tried Spanish and then English, is removed because its fallback was a per-answer guess. The locale table keeps a `policy-en-only` column, the English-only verifier shipped before this change, so both versions are reported.

## Answer type is declared by the task data

Context: commas inside an answer separate candidate values, except in a list answer such as MATH's `-2, 3`. The first version decided this from the gold: a gold with a top-level `, ` allowed commas. That lets the data's spelling change the contract, and a scalar gold written `1, 800` would open the door to two-value hedges.

Options: infer from the gold; declare a type per problem; one rule for all tasks.

Choice: every problem carries an `answer_type`: `scalar` (one number), `expression` (one mathematical expression) or `list` (several values written as a bare comma list, compared as a multiset). Only `list` lets a top-level `, ` separate values inside one answer. The gold string is never inspected. Defaults live in `qwen_math_rl.tasks`: GSM8K, MGSM-es and the synthetic smoke data are `scalar`, because their answers are integers. MATH publishes no answer-type metadata (its fields are problem, level, subject and solution), so every MATH problem is `expression` unless its task data says `list`. The training dataset has an `answer_type` column that the reward functions read; suite cases have an `answer_type` field; `verify-answer` takes `--answer-type`.

Consequence: a MATH problem whose answer is a list is outside the grammar, and pays nothing, until a loader declares it `list`. The suite's `list_answers` category answers `-1, 5` to a `list` problem whose gold is `-1, 5`, where it is right, and to an `expression` problem whose gold is `5`, where it states two values. An earlier probe gave `-1, 5` to an `expression` problem whose gold was also `-1, 5` and labelled it wrong; that counted an answer byte-identical to its gold as a false positive, so I replaced it.

## Summary columns are means over categories

Context: the audit tables ended in pooled rates over all cases. Adding ten placeholder templates grew `format_only` from 12 to 72 cases that every reward refuses, and Math-Verify's pooled violations-paid rate fell from 0.56 to 0.31 although its rate in every other pre-existing category but `hedged` was unchanged.

Options: pooled rates; drop the summaries; unweighted means over categories.

Choice: unweighted means of the per-category rates, over the categories that hold the cases a rate counts. Each table cell pairs the two error rates of its category (`wrong paid / right refused`, or `violations paid / right and compliant refused`), so a rule that refuses right answers shows in its own row. The last row is the mean, and its label says how many categories enter each side.

Consequence: a summary no longer moves when one category gains templates. It still depends on which categories exist, so the README reads the per-category rows first and calls the summaries properties of the suite.

## MGSM-es source, licence and pin

Context: the locale block labels Spanish-format answers as MGSM-es, and the brief asked me to verify the dataset before writing a loader.

Findings, checked on 2026-12-14:
- Authoritative source: `github.com/google-research/url-nlp`, folder `mgsm/`, released with Shi et al. (2022), "Language models are multilingual chain-of-thought reasoners", arXiv:2210.03057 (the folder README links the paper). The README says the same 250 GSM8K problems were translated by human annotators into ten languages. The Spanish file is `mgsm/mgsm_es.tsv`: 250 lines, `question<TAB>answer`, no header, UTF-8. Four answers group thousands with a comma (`2,125`, `114,200`, `276,000`, `5,600`).
- Licence: `mgsm/LICENSE` is the Creative Commons Attribution 4.0 International licence (CC BY 4.0), read at commit `452a21ad3dae5668c06ceeac21ff073e1e40f9be` (2025-08-01, the repository HEAD on the check date). The LICENSE file did not exist yet at the commit that last changed `mgsm_es.tsv`.
- Pin: `mgsm_es.tsv` was last changed in commit `4b1e7a43efb517abadd16041e8b47f3be975c76e` (2022-10-05). Its SHA-256 is `5bd27ebdf00140cec845c5298dc17715f5cd57d8edda6df1976db40bf3f0750a`, identical at both commits.
- The Hugging Face copy `juletxara/mgsm` lists `cc-by-sa-4.0` in its card metadata while its text names GSM8K's licence. It is a mirror with its own parquet conversion, so I do not use it.

Re-checked on 2026-12-14 for the final round: `mgsm/LICENSE` still returns 404 at the pinned commit and is CC BY 4.0 at `main` (452a21a). The GitHub history of `mgsm/LICENSE` has one commit, 31c27334176c76cbc3fc44023d7104529abd84ab (2024-05-20), which added it. The raw `mgsm_es.tsv` at both the pinned commit and `main` hashes to the pinned SHA-256.

Choice: the file is committed unchanged as `data/mgsm_es.tsv`, with `data/ATTRIBUTION.md` giving title, authors, source URL and commit, licence and the statement that nothing was changed. The author chose this over a download-only copy so that a clone needs no network. `load_mgsm_es` reads the committed file by default and still checks its SHA-256; `download-mgsm-es` refreshes it from the pinned commit and refuses a mismatch. Every problem gets task `mgsm-es` (Spanish convention) and answer type `scalar`; comma-grouped golds lose the comma, as GSM8K golds do.

Consequence: the loader is ready for evaluation; no evaluation command uses it yet. Any derived output carries the same attribution: MGSM, Shi et al. (2022), CC BY 4.0, from google-research/url-nlp.
