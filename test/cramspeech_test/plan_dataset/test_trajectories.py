"""
The conversations of the oracle: the words its queries use, what a refusal needs, and
the four ways of asking.
"""

from __future__ import annotations

import re
from dataclasses import replace

import pytest
from cramspeech.plan_dataset.commands import CommandCatalog
from cramspeech.plan_dataset.dataset import DatasetSplit, EpisodeGenerator
from cramspeech.plan_dataset.planner import CommandVocabulary
from cramspeech.plan_dataset.simulation import SituationKind, SymbolicState
from cramspeech.plan_dataset.trajectories import (
    OracleTrajectoryBuilder,
    QueryStrategy,
)
from cramspeech.planning_core.conversation import (
    MultiTurnChatFormatter,
    PlanningConversation,
)
from cramspeech.planning_core.eql import EqlQuery
from cramspeech.planning_core.world import (
    HouseholdItemNode,
    PlaceCapability,
    PlaceNode,
    WorldGraph,
)
from krrood.entity_query_language.verbalization.morphology import ensure_plural

from .test_pipeline import copy_world, drawn_instruction_of


# %% helpers
def converse(
    *,
    world_graph: WorldGraph,
    strategy: QueryStrategy,
    sentence: str,
    plan_text: str,
    robot_location: str = "kitchen_1",
    mentions: CommandVocabulary = CommandVocabulary(),
) -> PlanningConversation:
    """
    :param world_graph: A world.
    :param strategy: How the oracle asks.
    :param sentence: The instruction.
    :param plan_text: The plan of the instruction, which is one command.
    :param robot_location: Where the robot stands.
    :param mentions: What the sentence names.
    :return: The conversation of the oracle.
    """
    state = SymbolicState.from_world_graph(
        world_graph=world_graph,
        robot_location=robot_location,
        operator_location="bedroom_1",
    )
    drawn_instruction = replace(
        drawn_instruction_of(
            world_graph=world_graph,
            state=state,
            sentence=sentence,
            plan_text=plan_text,
            target_identifier=robot_location,
            situation_kind=SituationKind.CLEAN_MAP,
        ),
        command_mentions=(mentions,),
    )
    return OracleTrajectoryBuilder(
        world_graph=world_graph, strategy=strategy
    ).build_conversation(drawn_instruction=drawn_instruction)


def turns_of(*, conversation: PlanningConversation) -> list[tuple[bool, list[str]]]:
    """
    :param conversation: A conversation.
    :return: For each turn of queries whether it is a mistake, and its queries.
    """
    return [
        (exchange.is_mistake, [query.eql for query in exchange.turn.queries])
        for exchange in conversation.exchanges
    ]


APPLE_AND_DESK = {
    "sentence": "Find an apple on the side table, then go to the desk in the bedroom.",
    "plan_text": 'navigate(location="side_table_1")\nfind(object="apple")\n'
    'navigate(location="desk_1")',
    "mentions": CommandVocabulary(
        location_identifiers=frozenset({"side_table_1", "desk_1"}),
        object_names=frozenset({"apple"}),
    ),
}


# %% strategies
@pytest.mark.parametrize(
    ("strategy", "expected_turns"),
    [
        pytest.param(
            QueryStrategy.ONE_BY_ONE,
            [
                (False, [EqlQuery.from_object_word(word="apple").eql]),
                (False, [EqlQuery.from_place_words(place_word="desk").eql]),
            ],
            id="one by one",
        ),
        pytest.param(
            QueryStrategy.BATCHED,
            [
                (
                    False,
                    [
                        EqlQuery.from_object_word(word="apple").eql,
                        EqlQuery.from_place_words(place_word="side table").eql,
                        EqlQuery.from_place_words(place_word="desk").eql,
                    ],
                )
            ],
            id="batched",
        ),
        pytest.param(
            QueryStrategy.SPECIFIC,
            [
                (False, [EqlQuery.from_object_word(word="apple").eql]),
                (
                    False,
                    [
                        EqlQuery.from_place_words(
                            place_word="desk", room_word="bedroom"
                        ).eql
                    ],
                ),
            ],
            id="specific",
        ),
        pytest.param(
            QueryStrategy.RECOVERING,
            [
                (False, [EqlQuery.from_object_word(word="apple").eql]),
                (True, [EqlQuery.from_object_word(word="desk").eql]),
                (False, [EqlQuery.from_place_words(place_word="desk").eql]),
            ],
            id="recovering",
        ),
    ],
)
def test_each_strategy_asks_its_queries(
    command_world: WorldGraph,
    strategy: QueryStrategy,
    expected_turns: list[tuple[bool, list[str]]],
) -> None:
    """
    The same instruction is planned with the queries of each strategy.

    A wrong query finds nothing and the right one follows it.
    """
    conversation = converse(
        world_graph=command_world, strategy=strategy, **APPLE_AND_DESK
    )

    assert turns_of(conversation=conversation) == expected_turns
    assert all(
        exchange.responses == ("No matches.",)
        for exchange in conversation.exchanges
        if exchange.is_mistake
    )


def test_a_mistake_is_seen_by_the_model_but_neither_learned_nor_counted(
    command_world: WorldGraph,
) -> None:
    """
    The turn of the mistake is in the chat and is not learned, and the queries of the
    conversation, which set the query budget of scoring, are those of the plain one.
    """
    mistaken = converse(
        world_graph=command_world,
        strategy=QueryStrategy.RECOVERING,
        **APPLE_AND_DESK,
    )
    plain = converse(
        world_graph=command_world, strategy=QueryStrategy.ONE_BY_ONE, **APPLE_AND_DESK
    )
    formatter = MultiTurnChatFormatter()
    mistake_text = mistaken.exchanges[1].turn.render_text()
    parts = formatter.render_parts(
        messages=formatter.conversation_messages(conversation=mistaken)
    )

    assert mistaken.queries == plain.queries
    assert any(mistake_text in part.text and not part.is_learned for part in parts)
    assert not any(mistake_text in part.text and part.is_learned for part in parts)
    assert plain.exchanges[1].turn.render_text() in "".join(
        part.text for part in parts if part.is_learned
    )


# %% the same questions for the same sentence
@pytest.mark.parametrize("strategy", [QueryStrategy.ONE_BY_ONE, QueryStrategy.BATCHED])
def test_what_is_asked_first_does_not_tell_where_the_object_is(
    command_world: WorldGraph, strategy: QueryStrategy
) -> None:
    """
    Nobody knows before the first answer whether the map shows the apple on the side
    table, so the first turn is the same where it does and where it does not.

    One by one, the side table is asked for only after an answer that does not name it.
    """
    apple_query = EqlQuery.from_object_word(word="apple").eql
    side_table_query = EqlQuery.from_place_words(place_word="side table").eql
    without_apple = replace(
        command_world,
        objects=tuple(item for item in command_world.objects if item.label != "apple"),
    )
    mapped, unmapped = (
        [
            queries
            for _, queries in turns_of(
                conversation=converse(
                    world_graph=world_graph,
                    strategy=strategy,
                    sentence="Find an apple on the side table.",
                    plan_text='navigate(location="side_table_1")\nfind(object="apple")',
                    mentions=CommandVocabulary(
                        location_identifiers=frozenset({"side_table_1"}),
                        object_names=frozenset({"apple"}),
                    ),
                )
            )
        ]
        for world_graph in (command_world, without_apple)
    )

    assert (mapped, unmapped) == {
        QueryStrategy.ONE_BY_ONE: (
            [[apple_query]],
            [[apple_query], [side_table_query]],
        ),
        QueryStrategy.BATCHED: (
            [[apple_query, side_table_query]],
            [[apple_query, side_table_query]],
        ),
    }[strategy]


def test_every_room_the_sentence_names_is_asked_for(command_world: WorldGraph) -> None:
    """
    The plan skips the drive to the kitchen because the robot stands at the side table
    in it, which only the answer about the kitchen says.
    """
    conversation = converse(
        world_graph=command_world,
        strategy=QueryStrategy.ONE_BY_ONE,
        sentence="Find the waving person in the kitchen.",
        plan_text='find(person="waving person")',
        robot_location="side_table_1",
        mentions=CommandVocabulary(location_identifiers=frozenset({"kitchen_1"})),
    )

    assert turns_of(conversation=conversation) == [
        (False, [EqlQuery.from_room_word(word="kitchen").eql])
    ]
    assert "side_table_1" in conversation.exchanges[0].responses[0]


# %% words that were read
@pytest.mark.parametrize(
    ("sentence", "plan_text", "robot_location", "mentions", "expected_turns"),
    [
        pytest.param(
            "Throw it in the trash.",
            'navigate(location="trash_can_1")',
            "kitchen_1",
            CommandVocabulary(),
            [
                [
                    "an(entity(place).where(contains(place.capabilities, "
                    f"'{PlaceCapability.TRASH_RECEPTACLE}')))"
                ]
            ],
            id="trash was not named as a trash can",
        ),
        pytest.param(
            "Open the fridge.",
            'open(location="fridge_1")',
            "fridge_1",
            CommandVocabulary(),
            [[EqlQuery.from_place_words(place_word="fridge").eql]],
            id="where the robot stands is asked for if it opens",
        ),
        pytest.param(
            "Bring me a banana from the desk.",
            'say(text="<not_found>")',
            "kitchen_1",
            CommandVocabulary(
                location_identifiers=frozenset({"desk_1"}),
                object_names=frozenset({"banana"}),
            ),
            [
                [EqlQuery.from_object_word(word="banana").eql],
                [EqlQuery.from_place_words(place_word="desk").eql],
            ],
            id="a missing object is looked for before the robot says so",
        ),
        pytest.param(
            "Carry the sofa to the desk.",
            'say(text="<cannot_do>")',
            "kitchen_1",
            CommandVocabulary(location_identifiers=frozenset({"desk_1"})),
            [[EqlQuery.from_place_words(place_word="desk").eql]],
            id="a refusal is given after the location was asked for",
        ),
    ],
)
def test_oracle_asks_only_with_words_it_has_read(
    command_world: WorldGraph,
    sentence: str,
    plan_text: str,
    robot_location: str,
    mentions: CommandVocabulary,
    expected_turns: list[list[str]],
) -> None:
    """
    A word the instruction does not say is not asked for, a capability of a place is.

    A refusal asks for the missing object and for the locations its command mentions.
    """
    conversation = converse(
        world_graph=command_world,
        strategy=QueryStrategy.ONE_BY_ONE,
        sentence=sentence,
        plan_text=plan_text,
        robot_location=robot_location,
        mentions=mentions,
    )

    assert [
        queries for _, queries in turns_of(conversation=conversation)
    ] == expected_turns


def test_batched_turns_wait_for_what_the_instruction_cannot_say(
    command_world: WorldGraph,
) -> None:
    """
    The desk is no longer singled out by its capability, so it cannot be asked for by
    the instruction, and the query for every room comes in a turn of its own.

    More than four queries are spread over several turns.
    """
    shelf = PlaceNode(
        identifier="shelf_1",
        label="shelf",
        room_identifier="bedroom_1",
        capabilities=frozenset({PlaceCapability.SUPPORTING_SURFACE}),
    )
    world_graph = replace(command_world, places=(*command_world.places, shelf))
    waiting = converse(
        world_graph=world_graph,
        strategy=QueryStrategy.BATCHED,
        sentence="Find an apple.",
        plan_text='navigate(location="side_table_1")\nfind(object="apple")\n'
        'navigate(location="desk_1")',
        mentions=CommandVocabulary(
            location_identifiers=frozenset({"side_table_1"}),
            object_names=frozenset({"apple"}),
        ),
    )
    visited_places = ("side_table_1", "desk_1", "fridge_1", "sofa_1", "trash_can_1")
    many = converse(
        world_graph=command_world,
        strategy=QueryStrategy.BATCHED,
        sentence="Visit the side table, the desk, the fridge, the sofa and the "
        "trash can.",
        plan_text="\n".join(
            f'navigate(location="{place}")' for place in visited_places
        ),
        mentions=CommandVocabulary(location_identifiers=frozenset(visited_places)),
    )

    assert [queries for _, queries in turns_of(conversation=waiting)] == [
        [EqlQuery.from_object_word(word="apple").eql],
        ["an(entity(room))"],
    ]
    assert [len(queries) for _, queries in turns_of(conversation=many)] == [4, 1]


@pytest.mark.parametrize("robot_location", ["kitchen_1", "side_table_1"])
@pytest.mark.parametrize("strategy", [QueryStrategy.ONE_BY_ONE, QueryStrategy.BATCHED])
def test_oracle_asks_once_for_the_object_it_frees_its_hand_for(
    command_world: WorldGraph, robot_location: str, strategy: QueryStrategy
) -> None:
    """
    Only an answer about objects says what is in the hand, so the oracle asks for the
    apple also where the robot already stands at it, and never twice.
    """
    cup = HouseholdItemNode(identifier="cup_9", label="cup")

    conversation = converse(
        world_graph=replace(command_world, held_objects=(cup,)),
        strategy=strategy,
        sentence="Take the apple from the side table.",
        plan_text='navigate(location="side_table_1")\n'
        'place(object="cup_9", location="side_table_1")\npick_up(object="apple")',
        robot_location=robot_location,
        mentions=CommandVocabulary(object_names=frozenset({"apple"})),
    )

    assert turns_of(conversation=conversation) == [
        (False, [EqlQuery.from_object_word(word="apple").eql])
    ]
    assert conversation.exchanges[0].responses[0].endswith("holding: cup_9")


def test_every_query_word_of_every_drawn_episode_was_read_before(
    catalog: CommandCatalog, command_world: WorldGraph
) -> None:
    """
    In every strategy, each word of a query is, or has the plural of, a word of the
    instruction, the robot location or an earlier answer, or is a capability, except in
    a mistake, which alters a word that was read.

    A strategy that changed nothing in an episode is recorded as one by one.
    """
    worlds = [
        copy_world(world_graph=command_world, number=number) for number in range(5)
    ]
    episodes = EpisodeGenerator(catalog=catalog, seed=0).generate_split(
        split=DatasetSplit.TRAIN, world_graphs=worlds, episode_count=10
    )
    asked_word_count = 0

    for episode in episodes:
        for strategy in QueryStrategy:
            builder = OracleTrajectoryBuilder(
                world_graph=episode.world_graph, strategy=strategy
            )
            conversation = builder.build_conversation(
                drawn_instruction=episode.drawn_instruction
            )
            text = (
                f"{conversation.instruction}\n{conversation.robot_location}".casefold()
            )
            for exchange in conversation.exchanges:
                if exchange.is_mistake:
                    continue
                for query in exchange.turn.queries:
                    for word in re.findall(r"'([^']*)'", query.eql):
                        asked_word_count += 1
                        assert (
                            word in set(PlaceCapability)
                            or word.casefold() in text
                            or ensure_plural(word).casefold() in text
                        ), (strategy, conversation.instruction, query.eql)
                text += "\n" + "\n".join(exchange.responses).casefold()
        if episode.query_strategy is not QueryStrategy.ONE_BY_ONE:
            assert episode.conversation != OracleTrajectoryBuilder(
                world_graph=episode.world_graph
            ).build_conversation(drawn_instruction=episode.drawn_instruction)
    assert asked_word_count > 0
