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
    OracleTrajectoryBuilder,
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
from cramspeech.planning_core.world import (
    QuerySignature,
    WorldGraph,
    WorldResponseFormat,
)

from ..dataset.language_model_stand_ins import CharacterTokenizer, GeneratorWritingTurns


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
    :return: A runner in the variant of the located search with compact answers.
    """
    return ConversationRolloutRunner(
        tokenizer=CharacterTokenizer(),
        query_signature=QuerySignature.QUERY_AND_LOCATION,
        response_format=WorldResponseFormat.COMPACT_ROOM_LINES,
    )


# %% rollouts
def test_rollout_of_the_oracle_turns_is_the_oracle_conversation(
    episode: TaskBundle, runner: ConversationRolloutRunner
) -> None:
    """
    A model that writes the turns of the oracle plays the oracle conversation, gets the
    reward the scorer gives that conversation, and only its turns are its own.
    """
    conversation = OracleTrajectoryBuilder(
        world_graph=episode.world_graph,
        query_signature=QuerySignature.QUERY_AND_LOCATION,
        response_format=WorldResponseFormat.COMPACT_ROOM_LINES,
    ).build_conversation(drawn_instruction=episode.drawn_instruction)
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
    query_turn = (
        OracleTrajectoryBuilder(world_graph=episode.world_graph)
        .build_conversation(drawn_instruction=episode.drawn_instruction)
        .exchanges[0]
        .turn.render_text()
    )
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
