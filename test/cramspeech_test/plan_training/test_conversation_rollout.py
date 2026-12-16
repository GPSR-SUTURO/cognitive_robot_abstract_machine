"""
Conversations a model plans turn by turn with the world query tool.
"""

from __future__ import annotations

import pytest
from cramspeech.plan_dataset.commands import (
    CommandCatalog,
)
from cramspeech.plan_dataset.dataset import (
    DatasetSplit,
    EpisodeGenerator,
    TaskBundle,
)
from cramspeech.plan_training.conversation_rollout import ConversationRolloutRunner
from cramspeech.plan_training.exceptions import QueryTurnLimitReached
from cramspeech.plan_training.scoring import (
    ConversationScorer,
)
from cramspeech.planning_core.conversation import (
    ChatMarkup,
    MultiTurnChatFormatter,
)
from cramspeech.planning_core.exceptions import (
    PlanLanguageError,
)
from cramspeech.planning_core.world import WorldGraph

from ..dataset.rollout_stand_ins import CharacterTokenizer, GeneratorWritingTurns


# %% fixtures
@pytest.fixture
def episode(catalog: CommandCatalog, command_world: WorldGraph) -> TaskBundle:
    """
    :return: An episode whose oracle asks for the world before it plans.
    """
    return next(
        episode
        for episode in EpisodeGenerator(catalog=catalog, seed=0).generate_split(
            split=DatasetSplit.TRAIN, world_graphs=[command_world], episode_count=2
        )
        if episode.conversation.exchanges
    )


@pytest.fixture
def runner() -> ConversationRolloutRunner:
    """
    :return: A runner over characters.
    """
    return ConversationRolloutRunner(tokenizer=CharacterTokenizer())


# %% rollouts
def test_rollout_of_the_oracle_turns_is_the_oracle_conversation(
    episode: TaskBundle, runner: ConversationRolloutRunner
) -> None:
    """
    A model that writes the turns of the oracle plays the oracle conversation, gets the
    reward the scorer gives that conversation, and only its turns are its own.
    """
    conversation = episode.conversation
    turns = [exchange.turn.render_text() for exchange in conversation.exchanges]
    turns.append(conversation.plan_turn.render_text())
    tokenizer = CharacterTokenizer()

    [rollout] = runner.roll_out(
        episodes=[episode], generator=GeneratorWritingTurns(turns=list(turns))
    )

    assert rollout.conversation == conversation
    assert runner.score_rollout(
        rollout=rollout
    ) == ConversationScorer().score_conversation(
        episode=episode, conversation=conversation
    )
    written_text = "".join(
        chr(token_id)
        for token_id, is_written in zip(
            rollout.completion_token_ids, rollout.model_token_mask
        )
        if is_written
    )
    assert written_text == "".join(f"{turn}{ChatMarkup.MESSAGE_END}" for turn in turns)
    assert tokenizer.decode_tokens(
        token_ids=rollout.prompt_token_ids + rollout.completion_token_ids
    ) + f"{ChatMarkup.MESSAGE_END}\n" == MultiTurnChatFormatter().render_conversation(
        conversation=conversation
    )


def test_query_after_the_last_allowed_query_turn_ends_the_conversation(
    episode: TaskBundle,
) -> None:
    """
    A model that keeps asking after its last allowed turn of queries writes no plan.
    """
    query_turn = episode.conversation.exchanges[0].turn.render_text()
    runner = ConversationRolloutRunner(
        tokenizer=CharacterTokenizer(), maximum_query_turn_count=1
    )

    [rollout] = runner.roll_out(
        episodes=[episode],
        generator=GeneratorWritingTurns(turns=[query_turn, query_turn]),
    )

    assert rollout.conversation == QueryTurnLimitReached(query_turn_count=1)
    assert len(rollout.exchanges) == 1


def test_unreadable_turn_ends_the_conversation(
    episode: TaskBundle, runner: ConversationRolloutRunner
) -> None:
    """
    A turn that is no tool call and no plan ends the conversation with the reward of
    unreadable text.
    """
    [rollout] = runner.roll_out(
        episodes=[episode], generator=GeneratorWritingTurns(turns=["navigate("])
    )

    assert isinstance(rollout.conversation, PlanLanguageError)
    assert (
        runner.score_rollout(rollout=rollout).reward
        == ConversationScorer().reward_scorer.unreadable_reward
    )


# %% plan turns
def test_model_that_only_plans_starts_after_the_queries_of_the_oracle(
    episode: TaskBundle,
) -> None:
    """
    The prompt is the oracle conversation up to its plan, the plan of the oracle gets
    the reward of the whole oracle conversation, and a further query ends the rollout.
    """
    conversation = episode.conversation
    runner = ConversationRolloutRunner(
        tokenizer=CharacterTokenizer(), oracle_writes_queries=True
    )
    plan_text = conversation.plan_turn.render_text()
    query_text = conversation.exchanges[0].turn.render_text()

    planned, asking = (
        runner.roll_out(
            episodes=[episode], generator=GeneratorWritingTurns(turns=[text])
        )[0]
        for text in (plan_text, query_text)
    )

    assert MultiTurnChatFormatter().render_conversation(conversation=conversation) == (
        f"{runner.render_first_prompt(episode=episode)}{plan_text}"
        f"{ChatMarkup.MESSAGE_END}\n"
    )
    assert planned.conversation == conversation
    assert runner.score_rollout(
        rollout=planned
    ) == ConversationScorer().score_conversation(
        episode=episode, conversation=conversation
    )
    assert asking.conversation == QueryTurnLimitReached(
        query_turn_count=len(conversation.exchanges)
    )
