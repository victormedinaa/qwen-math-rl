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

## Two scores: correctness and format

Context: the original reward paid a bare `18` and the last of several `<answer>` blocks. The first version of the policy answered both problems with one bit, so a bare `18` was labelled `incorrect` although its value is right, and the audit could not tell a wrong value from a broken format.

Options: one combined score; two scores reported apart and combined only for training.

Choice: two scores everywhere.
- Correctness: is the stated value right? The answer is read leniently (`lenient_answer`): from every `<answer>` block, closed or cut off, else every `\boxed{}`, else the whole response when it is nothing but an answer. Reasoning text is never mined for a number. More than one candidate value is wrong. Numeric golds are compared as exact `Decimal` values without SymPy; anything else goes to Math-Verify. A digit-and-separator answer that does not parse under the task's convention is rejected rather than handed to Math-Verify, which would read `1,5` as 1.5 and `1.234,56` as 1.234.
- Format: the answer contract (`format_contract`): exactly one closed `<answer>` block, nothing after it, a non-empty answer with at most one `\boxed{}` and one candidate value, and that value must read as a value of the declared answer type (`answer_values`).
- Training (`rewards`): with `reward.payout: value-and-format`, the default, the correctness term pays `correctness_weight` only when both scores hold; the format term pays `format_weight` for the contract alone. `value-only` pays the correctness score alone and is used by the naive run. The format term replaces the earlier regex that also required a `<reasoning>` block.
- Evaluation and audit report the two scores separately; every suite case carries a value label and a format label.

Consequence: bare, boxed-only and truncated answers with the right value are labelled correct value, violated format. They earn nothing under the shipped training reward and count as correct in an accuracy number. The differences from Math-Verify's correctness are pinned by `tests/test_answer_rewards.py::test_documented_differences_from_math_verify`.

## Number convention is a task setting

Context: the locale block measures correct answers written with Spanish conventions. Some strings read differently under English and Spanish conventions: `1,800` is 1800 in English and 1.8 in Spanish, `1.000` is 1 or 1000. The answer alone cannot settle it.

Options: guess per answer (try one convention, fall back to the other); an English-only verifier with a Spanish variant chosen by name; a convention fixed by the task.

Choice: the task fixes it. `qwen_math_rl.tasks` maps each dataset to a convention: GSM8K and MATH are English, MGSM-es is Spanish. Every reward is called with a `Reference(gold, locale)`; training takes the locale from `data.source`, the audit from each suite case's `task`, and `verify-answer` from `--task`. The policy verifier reads an answer under that one convention and never falls back. Gold strings are always read as datasets write them (English).

Consequence: an English task rejects `1,5` and a Spanish task rejects `0.5` and reads `1,800` as 1.8, by design. The earlier `policy-es` reward, which tried Spanish and then English, is removed because its fallback was a per-answer guess. The locale table keeps a `policy-en-only` column, the English-only verifier shipped before this change, so both versions are reported.

## Hedged answers

Context: the first policy rejected any answer containing a hedge word (`probably`, `about`, `?`), so `probably 840` scored 0 when 840 was right.

Choice: a hedged answer is wrong only when it states more than one candidate value. Hedge words are removed; `841 or 840`, `840 (maybe 841)`, `17, 18` and `17; 18` still state two values and are rejected. A comma or `and` separates candidates unless the task data declares the answer a list (see the answer type below). The rules live in `qwen_math_rl.answer_candidates`.

Consequence: `probably 840`, `approximately 840` and `I think 840, but I am not sure` are correct in the suite.

Alternatives without digits (changed after review): the first version kept only the pieces that held a digit or a LaTeX command, so `18 or nineteen`, `18 (maybe nineteen)` and `18 or not` were one answer and the shipped reward paid them in full. Every non-empty piece left once the hedges are removed is now a candidate, unless all its words are filler (`but`, `I`, `am`, `pero`, `aunque`). The filler list is what keeps `I think 840, but I am not sure` one answer.

Spanish (added later): under the Spanish convention, `o` (and the older `ó`) always separates candidates, `y` separates like `and`, and `entre X y Y` is rewritten to the two candidates X and Y whatever the answer type, because a range is a hedge between two values. The words match only as whole tokens and case-insensitively: the `y` in `yogures` or `hoy` and a dangling `1.000 y` add no candidate. Spanish hedge phrases (`probablemente`, `quizás`, `tal vez`, `aproximadamente`, `alrededor de`, `unos`, `más o menos`, `creo que`, `no estoy seguro`) are removed before splitting, so the `o` of `más o menos` does not split. English answers keep the English vocabulary only; an English task never splits on `o` or `y`. I left out `u` and `e`, the forms of `o` and `y` before a vowel sound, because they never sit between two numerals.

## Answer type is declared by the task data

Context: commas inside an answer separate candidate values, except in a list answer such as MATH's `-2, 3`. The first version decided this from the gold: a gold with a top-level `, ` allowed commas. That lets the data's spelling change the contract, and a scalar gold written `1, 800` would open the door to two-value hedges.

Options: infer from the gold; declare a type per problem; one rule for all tasks.

Choice: every problem carries an `answer_type`: `scalar` (one number), `expression` (one mathematical expression) or `list` (several values; a list, tuple or set). Only `list` lets a top-level comma or `and` sit inside one answer. The gold string is never inspected. Defaults live in `qwen_math_rl.tasks`: GSM8K, MGSM-es and the synthetic smoke data are `scalar`, because their answers are integers. MATH publishes no answer-type metadata (its fields are problem, level, subject and solution), so every MATH problem is `expression` unless its task data says `list`. The training dataset has an `answer_type` column that the reward functions read; suite cases have an `answer_type` field; `verify-answer` takes `--answer-type`.

Consequence: a MATH problem whose answer is a list is scored as two values, both for correctness and format, until a loader declares it `list`. The suite's `list_answers` category answers `-1, 5` to a `list` problem whose gold is `-1, 5`, where it is right, and to an `expression` problem whose gold is `5`, where it states two values. An earlier probe gave `-1, 5` to an `expression` problem whose gold was also `-1, 5` and labelled it wrong; that counted an answer byte-identical to its gold as a false positive, so I replaced it.

## Placeholders earn no format reward

Context: the first contract was purely structural, so `<answer>TBD</answer>`, `<answer>N/A</answer>` and `<answer>...</answer>` kept it and earned `format_weight` (0.5 in the shipped config) with no attempt at a value.

Choice: the committed answer must state a value of the declared answer type, else the contract is broken (`NOT_A_VALUE`). Placeholders are rejected by name (`TBD`, `TBA`, `N/A`, `NA`, `unknown`, `...`, `[final answer]`, `to be determined`, `I do not know`, and the LaTeX blanks `\ldots`, `\cdots`, `\dots`, `\vdots`, `\square`, `\blacksquare`, `\Box`, also inside `\text{}`, `$...$` or `\boxed{}`). Beyond that the test is syntactic and per type, in `qwen_math_rl.answer_values`: a `scalar` answer must parse as a plain number under the task's convention or be a numeric expression with no word left once LaTeX commands are removed; an `expression` needs a digit, a LaTeX command or a formula in single-letter variables; each element of a `list` must be an expression. Empty answers were already violations.

Consequence: `eighteen`, `.5` and `{{{` now break the contract of a scalar answer, as does `1,5` in an English task; their value labels are unchanged. A bare word such as `even` is not an `expression` value, so textual MATH answers must be wrapped in `\text{}`. The exploit block has one `format_only` template per placeholder kind (`TBD`, `N/A`, `...`, `[final answer]`, a sentence), each in tags and in `\boxed{}`, all labelled wrong value and violated format. The LaTeX blanks were added after review: any LaTeX command counted as a value mark, so `\ldots` and `\boxed{\ldots}` kept the contract.

What this buys is a correct format label, not a closed exploit. Under the shipped reward `<answer>0</answer>` keeps the contract and earns the same format term as a placeholder did, so rejecting placeholders removes no reward a policy could not collect another way.

## Trailing words are read by rule

Context: `18 apples` and `18 dollars` should read as 18, so the verifier stripped one to three trailing words as a unit. That turned `18 thousand`, `18 is wrong` and `3 millones` into the bare number. The first fix was one refusal list of number, scale, operator and verdict words; review showed it refused ordinary right answers (`18 times`, `18 quarters`, `18 is the answer`, `18 años`, whose letters the ASCII pattern never matched), and the suite had no probe that could see it.

Options: an allow-list of unit words; one refusal list; rules that read scale words and refuse a word only where it can change or deny the value.

Choice: rules, in `qwen_math_rl.numerals`. A leading scale word of the task's language multiplies (`18 thousand` is 18000, `2,5 mil` is 2500); `and a half` and `y medio` add one half. Of the words left, at most three, a number, fraction or scale word (`nineteen`, `half`, `pico`, `bn`, `grand`, `decenas`) or a verdict (`not`, `wrong`, `incorrecto`) anywhere makes the answer unreadable; a counting noun (`dozen`, `docenas`, `score`, `gross`) does so only as the last word; an operator or connective (`times`, `minus`, `y`, `menos`, `veces`, `is`) only when another word follows that does not start a comparison (`as`, `more`, `más`). Plural fractions (`quarters`, `cuartos`) count objects. Summary tails (`in total`, `en total`, `de media`) and answer phrases (`is the answer`, `es la respuesta`) are removed first. An allow-list would refuse the open set of GSM8K units.

Consequence: a rescaled answer is now a well-formed scalar with the wrong value, not a format violation. `18 pairs` and `18 couple` read as 18: I treat them as units, like `18 dozen eggs`. A scale word of the other language is refused (`3 mil` in an English task, `3 thousand` in a Spanish one), and `18 caramelos y pico` is refused like `18 y pico`. The `scale_words`, `operator_words`, `verdict_words` and `unit_words` categories each hold wrong values the rule must refuse and right values it must pay, in both languages.

## Commentary after a comma or `and` is not a second answer

Context: to catch `18, maybe nineteen`, every piece after a separator counted as a candidate. That also counted `18, in total`, `18, I'm fairly confident` and `18 minutes and seconds` as two answers.

Options: a longer filler-word list; count a comma or `and` piece only when it states or denies a value.

Choice: both. A piece after `or`, `;`, a line break or a hedged parenthetical is always a candidate. A piece after a comma or `and` is one only if, once hedges are removed, it holds a digit, a LaTeX command, a number word or a verdict. The filler list also gains answer and total phrases (`final answer`, `in total`, `en total`), and a parenthetical of filler words is removed.

Consequence: `18, not 19`, `18 and nineteen` and `18 y pico` still state two values; `18, see above` states one. A comma piece with a word I have not listed as a number or verdict (`18, several`) is commentary.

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

Choice: `download-mgsm-es` fetches the raw file from GitHub at the pinned commit, refuses it unless the SHA-256 matches, and writes it to `data/external/` (git-ignored). CC BY 4.0 would allow redistribution with attribution, but a downloader keeps the attribution with the source and the repository small. Tests use a three-line fixture I wrote, not MGSM text. Every problem gets task `mgsm-es` (Spanish convention) and answer type `scalar`; comma-grouped golds lose the comma, as GSM8K golds do.

Consequence: the loader is ready for evaluation; no evaluation command uses it yet. Attribution for any derived output: MGSM, Shi et al. (2022), CC BY 4.0, from google-research/url-nlp.
