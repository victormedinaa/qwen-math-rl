"""Fixed prompt template and dataset construction.

The system prompt states the answer grammar the reward enforces
(`answer_grammar`), with examples that a test parses with the grammar.
"""

from typing import Final

from datasets import Dataset, load_dataset

from qwen_math_rl.config import DataConfig
from qwen_math_rl.tasks import default_answer_type

ANSWER_EXAMPLES: Final = ("18", "-2.5", "3/4", "\\frac{3}{4}", "18 dollars", "15%")
SYSTEM_PROMPT: Final = (
    "Respond in the following format:\n<reasoning>\n...\n</reasoning>\n<answer>\n...\n</answer>\n"
    "Inside <answer> write only the final value: a number, a fraction or a LaTeX expression, "
    "optionally followed by one unit, for example "
    + ", ".join(ANSWER_EXAMPLES)
    + ". Write no words, hedges or explanation there."
)
GSM8K_ANSWER_MARKER: Final = "####"
SYNTHETIC_SIZE: Final = 16


def build_messages(question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


def gsm8k_final_answer(solution: str) -> str:
    """Return the text after the last `####` marker of a GSM8K solution.

    Raises
    ------
    ValueError
        If the marker is missing.
    """
    if GSM8K_ANSWER_MARKER not in solution:
        raise ValueError("GSM8K solution has no #### marker")
    return solution.rsplit(GSM8K_ANSWER_MARKER, 1)[1].strip().replace(",", "")


def build_dataset(config: DataConfig) -> Dataset:
    """Return a dataset with `prompt` (chat messages), `answer` and `answer_type` columns.

    Every GSM8K and synthetic answer is an integer, so `answer_type` is the
    task default, `scalar`, on every row; the reward functions read the column.
    """
    if config.source == "synthetic":
        rows = [(f"What is {i} + {i + 1}?", str(2 * i + 1)) for i in range(SYNTHETIC_SIZE)]
    else:
        raw = load_dataset("openai/gsm8k", "main", split="train")
        rows = [(r["question"], gsm8k_final_answer(r["answer"])) for r in raw]
    if config.max_examples is not None:
        rows = rows[: config.max_examples]
    return Dataset.from_dict(
        {
            "prompt": [build_messages(question) for question, _ in rows],
            "answer": [answer for _, answer in rows],
            "answer_type": [default_answer_type(config.source).value] * len(rows),
        }
    )
