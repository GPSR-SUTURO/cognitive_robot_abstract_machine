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
