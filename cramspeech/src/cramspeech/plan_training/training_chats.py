"""
The training data of a plan model: the chats of fine-tuning, oracle conversations and
general chats that keep it answering what it knew before, and the plan turns of
reinforcement learning with what judges them.
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

from krrood.adapters.json_serializer import from_json, to_json
from typing_extensions import TYPE_CHECKING, Any, Self, Sequence

from cramspeech.plan_dataset.command_binder import (
    DrawnInstruction,
)
from cramspeech.plan_dataset.dataset import (
    DatasetFileName,
    DatasetSplit,
    TaskBundle,
)
from cramspeech.plan_dataset.planner import (
    PlanVerifier,
)
from cramspeech.plan_training.command_line import CommandLineSettings
from cramspeech.plan_training.exceptions import TooFewEpisodes, TooFewGeneralChats
from cramspeech.plan_training.scoring import (
    PlanRewardScorer,
)
from cramspeech.planning_core.conversation import (
    ChatMessage,
    ChatRole,
    ChatTextPart,
    MultiTurnChatFormatter,
)
from cramspeech.planning_core.world import WorldGraph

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


# %% plan turns
@dataclass(frozen=True, kw_only=True)
class PlanTurnTask(JsonLineRecord):
    """
    The plan turn of an oracle conversation for a model to write: the conversation up to
    it, and what judges the plan.
    """

    prompt: str
    """
    The chat with the instruction and the queries and answers of the oracle, ending
    where the plan turn begins.
    """

    world_graph: WorldGraph
    """
    The world as the map shows it.
    """

    drawn_instruction: DrawnInstruction
    """
    The instruction with the state it starts in, its goal and its shortest plan.
    """

    allowed_identifiers: frozenset[str]
    """
    The identifiers the plan may name after the queries of the oracle.
    """

    @classmethod
    def from_episode(
        cls,
        *,
        episode: TaskBundle,
    ) -> Self:
        """
        :param episode: The episode whose oracle conversation ends in the plan turn.
        :return: The plan turn of the oracle conversation.
        """
        conversation = episode.conversation
        return cls(
            prompt=MultiTurnChatFormatter().render_prompt(
                instruction=conversation.instruction,
                robot_location=conversation.robot_location,
                exchanges=conversation.exchanges,
            ),
            world_graph=episode.world_graph,
            drawn_instruction=episode.drawn_instruction,
            allowed_identifiers=episode.shown_identifiers(queries=conversation.queries),
        )

    def score_plan_text(self, *, text: str, scorer: PlanRewardScorer) -> float:
        """
        :param text: What a model wrote as the plan turn.
        :param scorer: Turns the verification of the plan into a reward.
        :return: The reward of the plan, run on the truth of the world, with the
            queries of the oracle as the budget.
        """
        return scorer.score_plan(
            report=PlanVerifier(world_graph=self.world_graph).verify_plan(
                plan_text=text.strip(),
                goal=self.drawn_instruction.goal,
                state=self.drawn_instruction.state,
                allowed_identifiers=self.allowed_identifiers,
            ),
            optimal_step_count=len(self.drawn_instruction.plan.steps),
            query_count=0,
            query_budget=0,
        )


@dataclass(kw_only=True)
class PlanTurnReward:
    """
    Rewards the plans a model writes for plan turns.
    """

    tasks: Sequence[PlanTurnTask]
    """
    The plan turns, in the order of their task index.
    """

    scorer: PlanRewardScorer = field(default_factory=PlanRewardScorer)
    """
    Turns the verification of a plan into a reward.
    """

    def score_completions(
        self,
        *,
        completions: Sequence[str],
        task_index: Sequence[int],
        **trainer_inputs: Any,
    ) -> list[float]:
        """
        :param completions: The plans the model wrote.
        :param task_index: The task each plan was written for.
        :param trainer_inputs: The other inputs a trainer passes, which do not count.
        :return: The reward of each plan.
        """
        return [
            self.tasks[index].score_plan_text(text=completion, scorer=self.scorer)
            for completion, index in zip(completions, task_index, strict=True)
        ]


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

    episode_count: int = 500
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
        episodes = TaskBundle.read_json_lines(
            path=settings.dataset_directory
            / f"{settings.split}{DatasetFileName.EPISODE_SUFFIX}"
        )
        if len(episodes) < settings.episode_count:
            raise TooFewEpisodes(
                needed_count=settings.episode_count, available_count=len(episodes)
            )
        chats = TrainingChatMix(
            episodes=episodes[: settings.episode_count],
            general_chats=GeneralChat.read_json_lines(path=settings.general_chat_path),
            general_chat_share=settings.general_chat_share,
        ).render_chats()
        TrainingChat.write_json_lines(path=settings.output_path, records=chats)
        logging.getLogger(__name__).info(
            "Wrote %s chats into %s.", len(chats), settings.output_path
        )


@dataclass(frozen=True, kw_only=True)
class PlanTurnTaskCommandLine(CommandLineSettings):
    """
    Write the plan turns of reinforcement learning.
    """

    dataset_directory: Path
    """
    The directory the plan dataset was exported to.
    """

    output_path: Path
    """
    The file the tasks go into, one per line.
    """

    first_episode: int = 500
    """
    The first episode of the training split to use, after those of fine-tuning.
    """

    episode_count: int = 1000
    """
    How many episodes to use.
    """

    @classmethod
    def run(cls) -> None:
        """
        Read the settings from the command line and write the tasks.

        :raises TooFewEpisodes: If the training split holds fewer episodes than asked
            for.
        """
        logging.basicConfig(level=logging.INFO)
        settings = cls.from_command_line(arguments=sys.argv[1:])
        episodes = TaskBundle.read_json_lines(
            path=settings.dataset_directory
            / f"{DatasetSplit.TRAIN}{DatasetFileName.EPISODE_SUFFIX}"
        )
        last_episode = settings.first_episode + settings.episode_count
        if len(episodes) < last_episode:
            raise TooFewEpisodes(
                needed_count=last_episode, available_count=len(episodes)
            )
        tasks = [
            PlanTurnTask.from_episode(episode=episode)
            for episode in episodes[settings.first_episode : last_episode]
        ]
        PlanTurnTask.write_json_lines(path=settings.output_path, records=tasks)
        logging.getLogger(__name__).info(
            "Wrote %s tasks into %s.", len(tasks), settings.output_path
        )
