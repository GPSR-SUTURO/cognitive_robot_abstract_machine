"""
The chats a plan model is fine-tuned on: oracle conversations of dataset episodes and
general chats that keep it answering what it knew before.
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

from krrood.adapters.json_serializer import from_json, to_json
from typing_extensions import Self, Sequence

from cramspeech.plan_dataset.dataset import (
    ChatMessage,
    ChatRole,
    ChatTextPart,
    DatasetFileName,
    DatasetSplit,
    MultiTurnChatFormatter,
    OracleTrajectoryBuilder,
    TaskBundle,
)
from cramspeech.plan_dataset.world import QuerySignature, WorldResponseFormat
from cramspeech.plan_training.command_line import CommandLineSettings
from cramspeech.plan_training.exceptions import TooFewEpisodes, TooFewGeneralChats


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


# %% training mix
@dataclass(kw_only=True)
class TrainingChatMix:
    """
    The oracle conversations of episodes, written in one variant of the world query
    tool, mixed with a share of general chats.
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

    query_signature: QuerySignature = QuerySignature.FILTERS
    """
    The arguments the world query tool takes in the conversations.
    """

    response_format: WorldResponseFormat = WorldResponseFormat.COMPACT_ROOM_LINES
    """
    How the answers of the world query tool look in the conversations.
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
        :return: The oracle conversation of every episode, rewritten in the variant of
            the mix, then the first :attr:`general_chat_count` general chats.
        :raises TooFewGeneralChats: If there are fewer general chats.
        """
        if len(self.general_chats) < self.general_chat_count:
            raise TooFewGeneralChats(
                needed_count=self.general_chat_count,
                available_count=len(self.general_chats),
            )
        message_lists = [
            *(
                self.formatter.conversation_messages(
                    conversation=OracleTrajectoryBuilder(
                        world_graph=episode.world_graph,
                        query_signature=self.query_signature,
                        response_format=self.response_format,
                    ).build_conversation(drawn_instruction=episode.drawn_instruction)
                )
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
    Write the chats of a fine-tuning run in one variant of the world query tool.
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

    episode_count: int = 500
    """
    How many episodes of the training split, the first ones, the model learns.
    """

    general_chat_share: float = 0.15
    """
    The share of general chats among all chats.
    """

    query_signature: QuerySignature = QuerySignature.FILTERS
    """
    The arguments the world query tool takes in the conversations.
    """

    response_format: WorldResponseFormat = WorldResponseFormat.COMPACT_ROOM_LINES
    """
    How the answers of the world query tool look in the conversations.
    """

    @classmethod
    def run(cls) -> None:
        """
        Read the settings from the command line and write the chats.

        :raises TooFewEpisodes: If the training split holds fewer episodes than asked
            for.
        """
        logging.basicConfig(level=logging.INFO)
        settings = cls.from_command_line(arguments=sys.argv[1:])
        episodes = TaskBundle.read_json_lines(
            path=settings.dataset_directory
            / f"{DatasetSplit.TRAIN}{DatasetFileName.EPISODE_SUFFIX}"
        )
        if len(episodes) < settings.episode_count:
            raise TooFewEpisodes(
                needed_count=settings.episode_count, available_count=len(episodes)
            )
        chats = TrainingChatMix(
            episodes=episodes[: settings.episode_count],
            general_chats=GeneralChat.read_json_lines(path=settings.general_chat_path),
            general_chat_share=settings.general_chat_share,
            query_signature=settings.query_signature,
            response_format=settings.response_format,
        ).render_chats()
        TrainingChat.write_json_lines(path=settings.output_path, records=chats)
        logging.getLogger(__name__).info(
            "Wrote %s chats into %s.", len(chats), settings.output_path
        )
