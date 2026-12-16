"""
Asking a world graph what is where with queries of the entity query language.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
from cramspeech.planning_core.eql import EqlQuery, WorldQueryEngine
from cramspeech.planning_core.world import HouseholdItemNode, WorldGraph


# %% answers
@pytest.mark.parametrize(
    ("eql", "expected_text"),
    [
        (
            "an(entity(room))",
            "kitchen_1: side_table_1, fridge_1 [closed]\nbedroom_1: desk_1",
        ),
        (
            "an(entity(room).where(contains(room.names, 'Kitchen')))",
            "kitchen_1: side_table_1, fridge_1 [closed]",
        ),
        (
            "an(entity(place).where(contains(place.names, 'fridge_1')))",
            "kitchen_1: fridge_1 [closed] (bowl_1)",
        ),
        (
            "an(entity(place).where(contains(place.names, 'side table')))",
            "kitchen_1: side_table_1 (apple_1, knife_1)",
        ),
        (
            "an(entity(place).where(contains(place.names, 'table')))",
            "kitchen_1: side_table_1 (apple_1, knife_1)\nbedroom_1: desk_1 (orange_1)",
        ),
        (
            "an(entity(place).where(contains(place.names, 'table'), "
            "contains(place.room.names, 'bedroom')))",
            "bedroom_1: desk_1 (orange_1)",
        ),
        (
            "an(entity(place).where(contains(place.capabilities, 'openable')))",
            "kitchen_1: fridge_1 [closed] (bowl_1)",
        ),
        (
            "an(entity(place).where(contains(place.names, 'fridge'), "
            "place.is_open == False))",
            "kitchen_1: fridge_1 [closed] (bowl_1)",
        ),
        (
            "an(entity(place).where(contains(place.names, 'fridge'), "
            "place.is_open != False))",
            "No matches.",
        ),
        (
            "an(entity(place).where(or_(contains(place.names, 'desk'), "
            "contains(place.names, 'fridge'))))",
            "bedroom_1: desk_1 (orange_1)\nkitchen_1: fridge_1 [closed] (bowl_1)",
        ),
        (
            "an(entity(place).where(contains(place.room.names, 'kitchen'), "
            "not_(contains(place.names, 'table'))))",
            "kitchen_1: fridge_1 [closed] (bowl_1)",
        ),
        (
            "an(entity(place).where(and_(contains(place.names, 'table'), "
            "contains(place.room.names, 'kitchen'))))",
            "kitchen_1: side_table_1 (apple_1, knife_1)",
        ),
        (
            "an(entity(item).where(contains(item.names, 'apple')))",
            "kitchen_1: side_table_1 (apple_1)",
        ),
        (
            "an(entity(item).where(contains(item.names, 'fruit')))",
            "kitchen_1: side_table_1 (apple_1)\nbedroom_1: desk_1 (orange_1)",
        ),
        (
            "an(entity(item).where(contains(item.names, 'fruit'), "
            "contains(item.room.names, 'kitchen')))",
            "kitchen_1: side_table_1 (apple_1)",
        ),
        (
            "an(entity(item).where(contains(item.place.capabilities, 'openable')))",
            "kitchen_1: fridge_1 [closed] (bowl_1)",
        ),
        ("an(entity(item).where(contains(item.names, 'tomato')))", "No matches."),
    ],
)
def test_query_answers_with_the_matching_rooms_places_and_items(
    world_graph: WorldGraph, eql: str, expected_text: str
) -> None:
    """
    Rooms, places and items are found by their identifier, their type and their more
    general types, whatever the case of the word.

    An item inside the closed fridge is in no answer.
    """
    result = WorldQueryEngine(world_graph=world_graph).answer_query(
        query=EqlQuery(eql=eql)
    )

    assert result.text == expected_text


def test_open_container_shows_what_is_inside(world_graph: WorldGraph) -> None:
    """
    The tomato inside the fridge is visible once the fridge is open.
    """
    query = EqlQuery.from_place_words(place_word="fridge")

    closed = WorldQueryEngine(world_graph=world_graph).answer_query(query=query)
    opened = WorldQueryEngine(
        world_graph=world_graph, open_containers=frozenset({"fridge_1"})
    ).answer_query(query=query)

    assert closed.text == "kitchen_1: fridge_1 [closed] (bowl_1)"
    assert opened.text == "kitchen_1: fridge_1 [open] (bowl_1, tomato_1)"


@pytest.mark.parametrize(
    ("query", "expected_text"),
    [
        (
            EqlQuery.from_object_word(word="apple"),
            "kitchen_1: side_table_1 (apple_1)\nholding: cup_1",
        ),
        (EqlQuery.from_object_word(word="cup"), "No matches.\nholding: cup_1"),
        (EqlQuery.from_room_word(word="bedroom"), "bedroom_1: desk_1"),
    ],
)
def test_only_an_answer_about_objects_says_what_the_robot_holds(
    world_graph: WorldGraph, query: EqlQuery, expected_text: str
) -> None:
    """
    The held cup is at no place, so it never is a match, but every answer about objects
    names it, also one without a match.
    """
    cup = HouseholdItemNode(identifier="cup_1", label="cup")
    engine = WorldQueryEngine(world_graph=replace(world_graph, held_objects=(cup,)))

    result = engine.execute_query(query=query)

    assert result.text == expected_text
    assert ("cup_1" in engine.revealed_object_identifiers) == ("cup_1" in expected_text)


# %% what an answer reveals
def test_answer_stops_at_the_maximum_and_reveals_only_what_it_names(
    world_graph: WorldGraph,
) -> None:
    """
    The answer says how many matches are missing, and only the shown ones are revealed.
    """
    engine = WorldQueryEngine(world_graph=world_graph, maximum_returned_matches=1)

    result = engine.execute_query(query=EqlQuery.from_place_words(place_word="table"))

    assert result.text == "kitchen_1: side_table_1 (apple_1, knife_1)\nMore matches: 1"
    assert engine.revealed_location_identifiers == {"kitchen_1", "side_table_1"}
    assert engine.revealed_object_identifiers == {"apple_1", "knife_1"}


@pytest.mark.parametrize(
    "eql",
    [
        "__import__('os')",
        "an(entity(room)",
        "an(entity(place).where(contains(item.names, 'apple')))",
        "an(entity(item).where(contains(item.label, 'apple')))",
        "an(entity(place).where(contains(place.capabilities, 'edible')))",
    ],
)
def test_bad_query_gets_the_error_text_and_reveals_nothing(
    world_graph: WorldGraph, eql: str
) -> None:
    """
    A query that is no query of the tool, such as one that asks a place for an item
    condition, an unknown attribute or an unknown capability, gets the error text.
    """
    engine = WorldQueryEngine(world_graph=world_graph)

    result = engine.execute_query(query=EqlQuery(eql=eql))

    assert result.text == WorldQueryEngine.error_text
    assert not engine.revealed_location_identifiers
    assert not engine.revealed_object_identifiers
