"""Validated run configuration loaded from YAML."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from qwen_math_rl.answer_rewards import RewardName
from qwen_math_rl.numerals import NumberConvention
from qwen_math_rl.rewards import Payout
from qwen_math_rl.tasks import task_locale


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ModelConfig(Frozen):
    name: str
    tiny_random: bool = False


class DataConfig(Frozen):
    source: Literal["gsm8k", "synthetic"]
    max_examples: int | None = Field(default=None, gt=0)

    @property
    def locale(self) -> NumberConvention:
        """Number convention of the dataset, used to read every answer to it."""
        return task_locale(self.source)


class RewardConfig(Frozen):
    correctness: RewardName = "policy"
    payout: Payout = "value-and-format"
    timeout_seconds: float = Field(default=5.0, gt=0)
    correctness_weight: float = Field(default=2.0, ge=0)
    format_weight: float = Field(default=0.5, ge=0)


class GrpoConfig(Frozen):
    learning_rate: float = Field(gt=0)
    max_steps: int = Field(gt=0)
    per_device_batch_size: int = Field(gt=0)
    gradient_accumulation_steps: int = Field(gt=0)
    num_generations: int = Field(gt=1)
    max_completion_length: int = Field(gt=0)
    beta: float = Field(ge=0)
    loss_type: Literal["grpo", "dr_grpo", "dapo"]
    scale_rewards: Literal["group", "batch", "none"]
    warmup_ratio: float = Field(default=0.1, ge=0, lt=1)
    weight_decay: float = Field(default=0.0, ge=0)
    max_grad_norm: float = Field(default=1.0, gt=0)


class RunConfig(Frozen):
    name: str
    seed: int
    output_dir: Path
    model: ModelConfig
    data: DataConfig
    reward: RewardConfig
    grpo: GrpoConfig


def load_config(path: Path) -> RunConfig:
    """Parse a YAML file into a validated `RunConfig`.

    Raises
    ------
    FileNotFoundError
        If `path` does not exist.
    pydantic.ValidationError
        If the file has unknown keys or out-of-range values.
    """
    return RunConfig.model_validate(yaml.safe_load(path.read_text()))
