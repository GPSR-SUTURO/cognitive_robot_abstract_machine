"""
Stand-ins for the tokenizer and the model that write turns in conversation rollouts.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass, field

from cramspeech.plan_training.conversation_rollout import TextTokenizer, TurnGenerator
from cramspeech.planning_core.conversation import (
    ChatMarkup,
)
from typing_extensions import Sequence


# %% Conversation rollouts
@dataclass(kw_only=True)
class CharacterTokenizer(TextTokenizer):
    """
    Takes each character as one token, and the end tag of a message as the token that
    ends a turn.
    """

    def encode_text(self, *, text: str) -> list[int]:
        return [ord(character) for character in text]

    def decode_tokens(self, *, token_ids: Sequence[int]) -> str:
        return "".join(chr(token_id) for token_id in token_ids).removesuffix(
            ChatMarkup.MESSAGE_END
        )


@dataclass(kw_only=True)
class GeneratorWritingTurns(TurnGenerator):
    """
    Writes the given turns one per call, each closed by the end tag of a message.
    """

    turns: list[str]
    """
    What the model writes, in order.
    """

    tokenizer: CharacterTokenizer = field(default_factory=CharacterTokenizer)
    """
    Turns the text of a turn into its tokens.
    """

    def generate_turns(self, *, token_prefixes: Sequence[list[int]]) -> list[list[int]]:
        return [
            self.tokenizer.encode_text(
                text=f"{self.turns.pop(0)}{ChatMarkup.MESSAGE_END}"
            )
            for _ in token_prefixes
        ]


# %% Training chats
@dataclass(frozen=True, kw_only=True)
class CharacterEncoding:
    """
    The tokens of a text with their place in it, named as Hugging Face names them.
    """

    input_ids: list[int]
    """
    One token per character.
    """

    offset_mapping: list[tuple[int, int]]
    """
    Where the character of each token begins and ends.
    """


@dataclass(kw_only=True)
class CharacterOffsetTokenizer:
    """
    Takes each character as one token, called as a Hugging Face tokenizer is.
    """

    def __call__(
        self, text: str, *, add_special_tokens: bool, return_offsets_mapping: bool
    ) -> CharacterEncoding:
        return CharacterEncoding(
            input_ids=[ord(character) for character in text],
            offset_mapping=[(start, start + 1) for start in range(len(text))],
        )
