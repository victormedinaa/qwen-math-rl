from pathlib import Path

from qwen_math_rl.config import load_config
from qwen_math_rl.train import build_training_args, write_run_record

SMOKE = Path(__file__).parent.parent / "configs" / "smoke.yaml"


def test_training_args_carry_explicit_grpo_settings() -> None:
    args = build_training_args(load_config(SMOKE))
    assert (args.loss_type, args.beta, args.scale_rewards) == ("dr_grpo", 0.0, "none")
    assert args.reward_weights == [1.0, 0.2]
    assert args.seed == 0


def test_run_record_has_provenance(tmp_path: Path) -> None:
    config = load_config(SMOKE)
    config = config.model_copy(update={"output_dir": tmp_path})
    write_run_record(config)
    text = (tmp_path / "run.json").read_text()
    assert '"git_sha"' in text
    assert '"trl": "1.19.0"' in text
