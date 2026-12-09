"""
Asking a world graph what is where.
"""

from __future__ import annotations

import pytest

from cramspeech.plan_dataset.world import (
    PlaceCapability,
    WorldGraph,
    WorldQuery,
    WorldQueryEngine,
)


# %% filters
@pytest.mark.parametrize(
    ("query", "expected_places"),
    [
        (WorldQuery(), ["side_table_1", "desk_1", "fridge_1"]),
        (WorldQuery(room="kitchen"), ["side_table_1", "fridge_1"]),
        (WorldQuery(room="bedroom_1"), ["desk_1"]),
        (WorldQuery(place="fridge_1"), ["fridge_1"]),
        (WorldQuery(place="side table"), ["side_table_1"]),
        (WorldQuery(place="table"), ["side_table_1", "desk_1"]),
        (WorldQuery(object_name="knife_1"), ["side_table_1"]),
        (WorldQuery(object_name="bowl"), ["fridge_1"]),
        (WorldQuery(object_name="fruit"), ["side_table_1", "desk_1"]),
        (WorldQuery(object_name="object"), ["side_table_1", "desk_1", "fridge_1"]),
        (WorldQuery(capability=PlaceCapability.OPENABLE), ["fridge_1"]),
        (WorldQuery(room="kitchen", object_name="fruit"), ["side_table_1"]),
    ],
)
def test_query_returns_the_places_that_pass_every_filter(
    world_graph: WorldGraph, query: WorldQuery, expected_places: list[str]
) -> None:
    """
    Rooms, places and objects are found by their identifier, their type and their more
    general types.

    An object inside the closed fridge does not count.
    """
    result = WorldQueryEngine(world_graph=world_graph).execute_query(query=query)

    assert [match.place.identifier for match in result.matches] == expected_places


# %% answers
def test_closed_container_hides_only_what_is_inside(world_graph: WorldGraph) -> None:
    """
    The bowl on top of the fridge is visible either way.
    """
    query = WorldQuery(room="kitchen")
    closed = WorldQueryEngine(world_graph=world_graph)
    opened = WorldQueryEngine(
        world_graph=world_graph, open_containers=frozenset({"fridge_1"})
    )

    assert closed.execute_query(query=query).text == (
        "kitchen_1: side_table_1 (apple_1, knife_1), fridge_1 [closed] (bowl_1)"
    )
    assert opened.execute_query(query=query).text == (
        "kitchen_1: side_table_1 (apple_1, knife_1), fridge_1 [open] (bowl_1, tomato_1)"
    )


def test_answer_stops_at_the_maximum_number_of_places(world_graph: WorldGraph) -> None:
    """
    The answer says how many places are missing, and only what it names is revealed.
    """
    engine = WorldQueryEngine(world_graph=world_graph, maximum_returned_places=2)

    result = engine.execute_query(query=WorldQuery())

    assert result.text == (
        "kitchen_1: side_table_1 (apple_1, knife_1)\n"
        "bedroom_1: desk_1 (orange_1)\n"
        "More matching places: 1"
    )
    assert engine.revealed_location_identifiers == {
        "kitchen_1",
        "side_table_1",
        "bedroom_1",
        "desk_1",
    }
    assert engine.revealed_object_identifiers == {"apple_1", "knife_1", "orange_1"}


def test_query_without_a_match_reveals_nothing(world_graph: WorldGraph) -> None:
    """
    The answer is a sentence, so that the model does not read an empty turn.
    """
    engine = WorldQueryEngine(world_graph=world_graph)

    result = engine.execute_query(query=WorldQuery(object_name="tomato"))

    assert result.text == "No place matches."
    assert not engine.revealed_location_identifiers
    assert not engine.revealed_object_identifiers
