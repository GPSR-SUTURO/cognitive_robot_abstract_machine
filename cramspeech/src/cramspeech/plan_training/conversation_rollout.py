"""
Lets a language model plan episodes turn by turn with the world query tool, keeping the
tokens of every conversation and which of them the model wrote.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from typing_extensions import Sequence

from cramspeech.plan_dataset.dataset import (
    TaskBundle,
)
from cramspeech.plan_training.exceptions import QueryTurnLimitReached
from cramspeech.plan_training.scoring import (
    ConversationScorer,
    EpisodeEvaluation,
)
from cramspeech.planning_core.conversation import (
    AssistantTurn,
    MultiTurnChatFormatter,
    PlanningConversation,
    PlanTurn,
    QueryExchange,
)
from cramspeech.planning_core.exceptions import (
    PlanLanguageError,
)
from cramspeech.planning_core.eql import WorldQueryEngine


# %% language model
class TextTokenizer(ABC):
    """
    Turns text into the tokens of a language model and back.
    """

    @abstractmethod
    def encode_text(self, *, text: str) -> list[int]:
        """
        :param text: Any text.
        :return: Its tokens, with no token added.
        """

    @abstractmethod
    def decode_tokens(self, *, token_ids: Sequence[int]) -> str:
        """
        :param token_ids: Tokens the model wrote.
        :return: Their text, without the tokens that end a message.
        """


class TurnGenerator(ABC):
    """
    Lets a language model write the next turn of many conversations at once.
    """

    @abstractmethod
    def generate_turns(self, *, token_prefixes: Sequence[list[int]]) -> list[list[int]]:
        """
        :param token_prefixes: The tokens of each conversation so far, each ending where
            the next assistant turn begins.
        :return: The tokens of the turn the model writes for each, up to and including
            the token that ends it.
        """


# %% rollouts
@dataclass(kw_only=True)
class ConversationRollout:
    """
    One episode a model plans turn by turn.
    """

    episode: TaskBundle
    """
    The episode the model plans.
    """

    engine: WorldQueryEngine
    """
    Answers the queries of the model on the map of the episode.
    """

    prompt_text: str
    """
    The chat so far as the plan model would read it, ending where the next assistant
    turn begins.
    """

    prompt_token_ids: list[int]
    """
    The tokens of the first prompt, before the model wrote anything.
    """

    completion_token_ids: list[int] = field(default_factory=list)
    """
    The tokens after the first prompt: the turns of the model, the answers of the tool
    and the markup between them.
    """

    model_token_mask: list[int] = field(default_factory=list)
    """
    One for every token of :attr:`completion_token_ids` the model wrote, zero for every
    other.
    """

    exchanges: tuple[QueryExchange, ...] = ()
    """
    The turns of queries so far and their answers.
    """

    conversation: PlanningConversation | PlanLanguageError | None = None
    """
    The finished conversation, or why a turn ended it, or none while it goes on.
    """

    def add_tokens(
        self, *, token_ids: Sequence[int], is_written_by_model: bool
    ) -> None:
        """
        :param token_ids: Tokens that follow the conversation so far.
        :param is_written_by_model: Whether the model wrote them.
        """
        self.completion_token_ids.extend(token_ids)
        self.model_token_mask.extend([int(is_written_by_model)] * len(token_ids))


@dataclass(kw_only=True)
class ConversationRolloutRunner:
    """
    Lets a model plan episodes with the world query tool, as :class:`PlanModel` does but
    without a grammar, and scores each conversation.
    """

    tokenizer: TextTokenizer
    """
    The tokenizer of the model.
    """

    maximum_query_turn_count: int = 8
    """
    The most turns of queries before the model has to write the plan.
    """

    oracle_writes_queries: bool = False
    """
    Whether a rollout starts after the queries and answers of the oracle, so that the
    model writes only the plan.
    """

    formatter: MultiTurnChatFormatter = field(default_factory=MultiTurnChatFormatter)
    """
    Writes the chat as the plan model reads it.
    """

    conversation_scorer: ConversationScorer = field(default_factory=ConversationScorer)
    """
    Runs the plan of a finished conversation on the truth of its world.
    """

    def render_first_prompt(self, *, episode: TaskBundle) -> str:
        """
        :param episode: An episode.
        :return: The chat before the model writes anything, as the plan model reads it.
        """
        state = episode.drawn_instruction.state
        return self.formatter.render_prompt(
            instruction=episode.drawn_instruction.sentence,
            robot_location=state.robot_location,
            exchanges=self.first_exchanges(episode=episode),
        )

    def first_exchanges(self, *, episode: TaskBundle) -> tuple[QueryExchange, ...]:
        """
        :param episode: An episode.
        :return: The queries and answers before the model writes anything.
        """
        return episode.conversation.exchanges if self.oracle_writes_queries else ()

    def roll_out(
        self, *, episodes: Sequence[TaskBundle], generator: TurnGenerator
    ) -> list[ConversationRollout]:
        """
        :param episodes: The episodes to plan, one conversation each.
        :param generator: Writes the turns of the model.
        :return: The finished conversation of each episode, in order.
        """
        rollouts = [self.start_rollout(episode=episode) for episode in episodes]
        while unfinished := [
            rollout for rollout in rollouts if rollout.conversation is None
        ]:
            turns = generator.generate_turns(
                token_prefixes=[
                    rollout.prompt_token_ids + rollout.completion_token_ids
                    for rollout in unfinished
                ]
            )
            for rollout, token_ids in zip(unfinished, turns, strict=True):
                self.continue_rollout(rollout=rollout, token_ids=token_ids)
        return rollouts

    def score_rollout(self, *, rollout: ConversationRollout) -> EpisodeEvaluation:
        """
        :param rollout: A finished rollout.
        :return: The report and the reward of its conversation.
        """
        return self.conversation_scorer.score_conversation(
            episode=rollout.episode, conversation=rollout.conversation
        )

    def start_rollout(self, *, episode: TaskBundle) -> ConversationRollout:
        """
        :param episode: An episode.
        :return: Its rollout before the model wrote anything.
        """
        state = episode.drawn_instruction.state
        prompt_text = self.render_first_prompt(episode=episode)
        return ConversationRollout(
            episode=episode,
            engine=WorldQueryEngine.from_snapshot(
                snapshot=state.to_believed_snapshot(world_graph=episode.world_graph)
            ),
            prompt_text=prompt_text,
            prompt_token_ids=self.tokenizer.encode_text(text=prompt_text),
            exchanges=self.first_exchanges(episode=episode),
        )

    def continue_rollout(
        self, *, rollout: ConversationRollout, token_ids: Sequence[int]
    ) -> None:
        """
        :param rollout: An unfinished rollout.
        :param token_ids: The next turn the model wrote for it.
        """
        rollout.add_tokens(token_ids=token_ids, is_written_by_model=True)
        turn = AssistantTurn.read_text(
            text=self.tokenizer.decode_tokens(token_ids=token_ids)
        )
        if isinstance(turn, PlanLanguageError):
            rollout.conversation = turn
            return
        instruction = rollout.episode.drawn_instruction
        if isinstance(turn, PlanTurn):
            rollout.conversation = PlanningConversation(
                instruction=instruction.sentence,
                robot_location=instruction.state.robot_location,
                exchanges=rollout.exchanges,
                plan_turn=turn,
            )
            return
        query_turn_count = len(rollout.exchanges)
        if (
            self.oracle_writes_queries
            or query_turn_count == self.maximum_query_turn_count
        ):
            rollout.conversation = QueryTurnLimitReached(
                query_turn_count=query_turn_count
            )
            return
        rollout.exchanges += (
            QueryExchange(
                turn=turn,
                responses=tuple(
                    rollout.engine.execute_query(query=query).text
                    for query in turn.queries
                ),
            ),
        )
        messages = self.formatter.prompt_messages(
            instruction=instruction.sentence,
            robot_location=instruction.state.robot_location,
            exchanges=rollout.exchanges,
        )
        parts = self.formatter.render_parts(messages=messages)
        last_turn_end = max(
            index for index, part in enumerate(parts) if part.is_learned
        )
        rollout.prompt_text = self.formatter.render_chat_prompt(messages=messages)
        rollout.add_tokens(
            token_ids=self.tokenizer.encode_text(
                text=rollout.prompt_text.removeprefix(
                    "".join(part.text for part in parts[: last_turn_end + 1])
                )
            ),
            is_written_by_model=False,
        )
