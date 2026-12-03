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
