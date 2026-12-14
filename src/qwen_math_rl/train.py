"""Command-line entry point for GRPO training."""

import argparse
import json
import logging
import sys
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Qwen2Config,
)
from trl import GRPOConfig, GRPOTrainer

from qwen_math_rl.answer_rewards import build_answer_reward
from qwen_math_rl.config import RunConfig, load_config
from qwen_math_rl.equivalence import MathVerifyWorker
from qwen_math_rl.prompts import build_dataset
from qwen_math_rl.provenance import git_sha, package_versions
from qwen_math_rl.rewards import PAYOUTS, contract_reward
from qwen_math_rl.tiny_tokenizer import build_tiny_tokenizer

LOGGER = logging.getLogger(__name__)
TINY_HIDDEN_SIZE = 32
TINY_LAYERS = 2
TINY_HEADS = 2
TRACKED_PACKAGES = ("torch", "transformers", "trl", "peft", "datasets")


def build_model(config: RunConfig, tokenizer: PreTrainedTokenizerBase) -> PreTrainedModel:
    """Load the pretrained model, or build a tiny randomly initialised one for smoke runs."""
    if not config.model.tiny_random:
        pretrained: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
            config.model.name, torch_dtype=torch.float32
        )
        return pretrained
    tiny = Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=TINY_HIDDEN_SIZE,
        intermediate_size=2 * TINY_HIDDEN_SIZE,
        num_hidden_layers=TINY_LAYERS,
        num_attention_heads=TINY_HEADS,
        num_key_value_heads=TINY_HEADS,
    )
    model: PreTrainedModel = AutoModelForCausalLM.from_config(tiny)  # type: ignore[no-untyped-call]
    return model


def build_tokenizer(config: RunConfig) -> PreTrainedTokenizerBase:
    """Return the in-code tokenizer for tiny runs, otherwise download the model's tokenizer."""
    if config.model.tiny_random:
        return build_tiny_tokenizer()
    return AutoTokenizer.from_pretrained(config.model.name, padding_side="left")


def build_training_args(config: RunConfig) -> GRPOConfig:
    grpo = config.grpo
    return GRPOConfig(
        output_dir=str(config.output_dir),
        run_name=config.name,
        seed=config.seed,
        learning_rate=grpo.learning_rate,
        max_steps=grpo.max_steps,
        per_device_train_batch_size=grpo.per_device_batch_size,
        gradient_accumulation_steps=grpo.gradient_accumulation_steps,
        num_generations=grpo.num_generations,
        max_completion_length=grpo.max_completion_length,
        beta=grpo.beta,
        loss_type=grpo.loss_type,
        scale_rewards=grpo.scale_rewards,
        warmup_steps=grpo.warmup_ratio,
        weight_decay=grpo.weight_decay,
        max_grad_norm=grpo.max_grad_norm,
        reward_weights=[config.reward.correctness_weight, config.reward.format_weight],
        use_cpu=not torch.cuda.is_available(),
        report_to="none",
        save_strategy="no",
        logging_steps=1,
    )


def write_run_record(config: RunConfig) -> None:
    """Write the resolved config, git SHA, seed and package versions next to the outputs."""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "config": json.loads(config.model_dump_json()),
        "git_sha": git_sha(),
        "seed": config.seed,
        "versions": package_versions(TRACKED_PACKAGES),
    }
    (config.output_dir / "run.json").write_text(json.dumps(record, indent=2))


def run(config: RunConfig) -> None:
    write_run_record(config)
    tokenizer = build_tokenizer(config)
    dataset: Dataset = build_dataset(config.data)
    with MathVerifyWorker(config.reward.timeout_seconds) as worker:
        answer_reward = build_answer_reward(config.reward.correctness, worker)
        correctness = PAYOUTS[config.reward.payout](answer_reward, config.data.locale)
        trainer = GRPOTrainer(
            model=build_model(config, tokenizer),
            processing_class=tokenizer,
            reward_funcs=[correctness, contract_reward(config.data.locale)],
            args=build_training_args(config),
            train_dataset=dataset,
        )
        trainer.train()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train a small causal LM with GRPO.")
    parser.add_argument("--config", type=Path, required=True, help="YAML run configuration.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    if not args.config.is_file():
        sys.exit(f"config not found: {args.config}")
    run(load_config(args.config))


if __name__ == "__main__":
    main()
