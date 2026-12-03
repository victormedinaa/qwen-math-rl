"""Character-level tokenizer built in code, so smoke runs need no Hub access."""

import string
from typing import Final

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

PAD: Final = "<pad>"
EOS: Final = "<eos>"
UNK: Final = "<unk>"
SPECIAL_TOKENS: Final = (PAD, EOS, UNK)
CHAT_TEMPLATE: Final = (
    "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}"
    "{% if add_generation_prompt %}assistant: {% endif %}"
)


def build_tiny_tokenizer() -> PreTrainedTokenizerFast:
    """Return a character-level tokenizer over printable ASCII with a plain chat template.

    The vocabulary is the three special tokens followed by `string.printable`, so
    the result is identical on every machine and needs no download. Padding is on
    the left, as GRPO generation requires.
    """
    characters = sorted(set(string.printable) - set("\x0b\x0c"))
    vocab = {token: index for index, token in enumerate([*SPECIAL_TOKENS, *characters])}
    backend = Tokenizer(models.WordLevel(vocab, unk_token=UNK))
    backend.pre_tokenizer = pre_tokenizers.Split(Regex("."), behavior="isolated")
    backend.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(  # type: ignore[no-untyped-call]
        tokenizer_object=backend,
        pad_token=PAD,
        eos_token=EOS,
        unk_token=UNK,
        padding_side="left",
        chat_template=CHAT_TEMPLATE,
    )
