"""
The chats a plan model is fine-tuned on: oracle conversations, and general chats that
keep it answering what it knew before.
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

from krrood.adapters.json_serializer import from_json, to_json
from typing_extensions import TYPE_CHECKING, Any, Self, Sequence

from cramspeech.plan_dataset.dataset import (
    DatasetSplit,
    TaskBundle,
)
from cramspeech.plan_training.command_line import CommandLineSettings
from cramspeech.plan_training.exceptions import TooFewGeneralChats
from cramspeech.planning_core.conversation import (
    ChatMessage,
    ChatRole,
    ChatTextPart,
    MultiTurnChatFormatter,
)

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


# %% files
@dataclass(frozen=True, kw_only=True)
class JsonLineRecord:
    """
    A record that a file holds one per line, as JSON.
    """

    @classmethod
    def read_json_lines(cls, *, path: Path) -> list[Self]:
        """
        :param path: A file of one record per line.
        :return: Its records, in order.
        """
        return [
            from_json(json.loads(line))
            for line in path.read_text(encoding="utf-8").splitlines()
        ]

    @classmethod
    def write_json_lines(cls, *, path: Path, records: Sequence[Self]) -> None:
        """
        :param path: The file to write.
        :param records: The records, one per line.
        """
        path.write_text(
            "".join(
                json.dumps(to_json(record), ensure_ascii=False) + "\n"
                for record in records
            ),
            encoding="utf-8",
        )


# %% chats
@dataclass(frozen=True, kw_only=True)
class GeneralChat(JsonLineRecord):
    """
    A question without the header of a planning prompt and the answer of the base model.
    """

    question: str
    """
    What the user asks.
    """

    answer: str
    """
    What the base model answered.
    """

    @property
    def messages(self) -> list[ChatMessage]:
        """
        The question as the user message and the answer as the assistant message.
        """
        return [
            ChatMessage(role=ChatRole.USER, text=self.question),
            ChatMessage(role=ChatRole.ASSISTANT, text=self.answer),
        ]


@dataclass(frozen=True, kw_only=True)
class TrainingChat(JsonLineRecord):
    """
    One chat as the model is trained on it.
    """

    parts: tuple[ChatTextPart, ...]
    """
    The text of the chat in order, each piece marked as learned or not.
    """


# %% tokens
@dataclass(frozen=True, kw_only=True)
class TokenizedChat:
    """
    The tokens of a training chat.
    """

    input_ids: list[int]
    """
    The tokens, with none added to those of the text.
    """

    assistant_mask: list[int]
    """
    One for every token the model learns to write, zero for every other.
    """

    @classmethod
    def from_chat(
        cls, *, chat: TrainingChat, tokenizer: PreTrainedTokenizerBase
    ) -> Self:
        """
        :param chat: The chat to learn.
        :param tokenizer: The tokenizer of the model.
        :return: Its tokens, each learned if it begins inside a learned part.
        """
        learned_characters = [part.is_learned for part in chat.parts for _ in part.text]
        encoding = tokenizer(
            "".join(part.text for part in chat.parts),
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        return cls(
            input_ids=encoding.input_ids,
            assistant_mask=[
                int(learned_characters[start]) for start, _ in encoding.offset_mapping
            ],
        )


@dataclass(frozen=True, kw_only=True)
class TokenizedChatSelection:
    """
    The chats that fit into a model, which are never cut, since a chat ends in what the
    model has to learn.
    """

    chats: tuple[TokenizedChat, ...]
    """
    The chats that fit, in order.
    """

    left_out_count: int
    """
    How many chats were too long.
    """

    @classmethod
    def from_chats(
        cls,
        *,
        chats: Sequence[TrainingChat],
        tokenizer: PreTrainedTokenizerBase,
        maximum_token_count: int,
    ) -> Self:
        """
        :param chats: The chats to learn.
        :param tokenizer: The tokenizer of the model.
        :param maximum_token_count: The most tokens a chat may have.
        :return: The chats that fit, with a warning in the log if any does not.
        """
        tokenized_chats = [
            TokenizedChat.from_chat(chat=chat, tokenizer=tokenizer) for chat in chats
        ]
        fitting_chats = tuple(
            chat
            for chat in tokenized_chats
            if len(chat.input_ids) <= maximum_token_count
        )
        left_out_count = len(tokenized_chats) - len(fitting_chats)
        if left_out_count:
            logging.getLogger(__name__).warning(
                "Left out %s of %s chats, which are longer than %s tokens.",
                left_out_count,
                len(tokenized_chats),
                maximum_token_count,
            )
        return cls(chats=fitting_chats, left_out_count=left_out_count)


# %% training mix
@dataclass(kw_only=True)
class TrainingChatMix:
    """
    The oracle conversations of episodes, mixed with a share of general chats.
    """

    episodes: Sequence[TaskBundle]
    """
    The episodes whose oracle conversations the model learns.
    """

    general_chats: Sequence[GeneralChat]
    """
    The general chats to draw from, in order.
    """

    general_chat_share: float
    """
    The share of general chats among all chats of the mix, below one.
    """

    formatter: MultiTurnChatFormatter = field(default_factory=MultiTurnChatFormatter)
    """
    Writes the chats as the plan model reads them.
    """

    @property
    def general_chat_count(self) -> int:
        """
        How many general chats join the episodes so that they make up
        :attr:`general_chat_share` of the mix.
        """
        return round(
            len(self.episodes)
            * self.general_chat_share
            / (1.0 - self.general_chat_share)
        )

    def render_chats(self) -> list[TrainingChat]:
        """
        :return: The oracle conversation of every episode, then the first
            :attr:`general_chat_count` general chats.
        :raises TooFewGeneralChats: If there are fewer general chats.
        """
        if len(self.general_chats) < self.general_chat_count:
            raise TooFewGeneralChats(
                needed_count=self.general_chat_count,
                available_count=len(self.general_chats),
            )
        message_lists = [
            *(
                self.formatter.conversation_messages(conversation=episode.conversation)
                for episode in self.episodes
            ),
            *(chat.messages for chat in self.general_chats[: self.general_chat_count]),
        ]
        return [
            TrainingChat(parts=tuple(self.formatter.render_parts(messages=messages)))
            for messages in message_lists
        ]


# %% command line
@dataclass(frozen=True, kw_only=True)
class TrainingChatCommandLine(CommandLineSettings):
    """
    Write the chats of a fine-tuning run.
    """

    dataset_directory: Path
    """
    The directory the plan dataset was exported to.
    """

    general_chat_path: Path
    """
    The file of general chats the base model wrote.
    """

    output_path: Path
    """
    The file the chats go into, one per line.
    """

    split: DatasetSplit = DatasetSplit.TRAIN
    """
    The split whose episodes the chats are made of.
    """

    episode_count: int = 4500
    """
    How many episodes of :attr:`split`, the first ones, become chats.
    """

    general_chat_share: float = 0.15
    """
    The share of general chats among all chats.
    """

    @classmethod
    def run(cls) -> None:
        """
        Read the settings from the command line and write the chats.

        :raises TooFewEpisodes: If the split holds fewer episodes than asked for.
        """
        logging.basicConfig(level=logging.INFO)
        settings = cls.from_command_line(arguments=sys.argv[1:])
        episodes = TaskBundle.read_split(
            dataset_directory=settings.dataset_directory,
            split=settings.split,
            episode_count=settings.episode_count,
        )
        chats = TrainingChatMix(
            episodes=episodes,
            general_chats=GeneralChat.read_json_lines(path=settings.general_chat_path),
            general_chat_share=settings.general_chat_share,
        ).render_chats()
        TrainingChat.write_json_lines(path=settings.output_path, records=chats)
        logging.getLogger(__name__).info(
            "Wrote %s chats into %s.", len(chats), settings.output_path
        )
