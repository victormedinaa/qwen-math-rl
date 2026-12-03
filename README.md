# qwen-math-rl

GRPO (Group Relative Policy Optimization, [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)) with verifiable rewards for small Qwen models on grade-school math, trained through TRL.

[![ci](https://github.com/victormedinaa/qwen-math-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/victormedinaa/qwen-math-rl/actions/workflows/ci.yml)

## Question

With a fixed budget on one GPU, how much does GRPO improve Qwen2.5-0.5B-Instruct on GSM8K and MATH-500 over the base model and over supervised fine-tuning, and which design choices matter? The first finding that shaped this repo: the original reward paid 2.0 for a bare `18` with no tags and 0.0 for `18.0`. I am replacing it with a verifier and measuring how exploitable rule-based math rewards are.

| Result | Value |
| --- | --- |
| GSM8K pass@1, base | pending |
| GSM8K pass@1, GRPO | pending |
| Exploit-suite false-positive rate, naive reward | pending |

## Quickstart

```bash
uv sync
uv run train --config configs/smoke.yaml
uv run pytest
```

The smoke config trains one GRPO step on a two-layer randomly initialised model with synthetic arithmetic prompts. It runs fully offline with a character-level tokenizer built in code, and finishes in about 10 seconds on CPU. `configs/gsm8k_qwen0.5b.yaml` is the real run. It needs a GPU with 24 GB (full fine-tuning) and downloads the Qwen tokenizer, model and GSM8K from the Hugging Face Hub.

Every run writes `run.json` (resolved config, git SHA, seed, package versions) into its `output_dir`.

## Status

Foundation only. The current reward pays for exactly one `<answer>` block whose number equals the reference by value, and a small format reward for reasoning followed by answer. It is a placeholder for the answer verifier, the exploit suite, evaluation and ablations, none of which exist yet.

## Layout

```
src/qwen_math_rl/   config.py (pydantic), prompts.py, rewards.py, tiny_tokenizer.py, train.py
configs/            smoke.yaml, gsm8k_qwen0.5b.yaml
tests/
```

TRL is pinned to 1.19.0. I set `loss_type`, `beta` and `scale_rewards` explicitly in every config because the library defaults (`dapo`, 0.0, `group`) differ from the original GRPO paper.

## License

MIT, see `LICENSE`. Citation metadata is in `CITATION.cff`.
