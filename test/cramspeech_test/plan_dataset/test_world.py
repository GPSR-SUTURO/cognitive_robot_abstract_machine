"""
Asking a world graph what is where.
"""

from __future__ import annotations

import pytest

from cramspeech.plan_dataset.world import (
    BulletListFormatter,
    JsonFormatter,
    LocatedSearch,
    PlaceCapability,
    QuerySignature,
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


# %% search with a location
@pytest.mark.parametrize(
    ("query", "expected_places"),
    [
        (LocatedSearch(query="kitchen"), ["side_table_1", "fridge_1"]),
        (LocatedSearch(query="table"), ["side_table_1", "desk_1"]),
        (LocatedSearch(query="fruit"), ["side_table_1", "desk_1"]),
        (LocatedSearch(query="openable"), ["fridge_1"]),
        (LocatedSearch(query="fruit", location="bedroom"), ["desk_1"]),
        (LocatedSearch(query="apple", location="side table"), ["side_table_1"]),
        (LocatedSearch(query="apple", location="desk"), []),
    ],
)
def test_search_matches_any_name_within_its_location(
    world_graph: WorldGraph, query: LocatedSearch, expected_places: list[str]
) -> None:
    """
    The word may name the room, the place, a visible object or a capability, and the
    location limits the places to a room or place it names.
    """
    result = WorldQueryEngine(world_graph=world_graph).execute_query(query=query)

    assert [match.place.identifier for match in result.matches] == expected_places


@pytest.mark.parametrize(
    ("signature", "arguments"),
    [
        (QuerySignature.QUERY_AND_LOCATION, {"location": "kitchen"}),
        (QuerySignature.QUERY_AND_LOCATION, {"query": "cup", "room": "kitchen"}),
        (QuerySignature.FILTERS, {"query": "cup"}),
        (QuerySignature.FILTERS, {"capability": "flying"}),
    ],
)
def test_arguments_that_make_no_lookup_are_refused(
    signature: QuerySignature, arguments: dict[str, str]
) -> None:
    """
    A required argument may not be missing, and no argument may be unknown or have a
    value outside its enumeration.
    """
    assert signature.lookup_type.from_arguments(arguments=arguments) is None


# %% answer formats
def test_bullet_list_names_one_place_per_line(world_graph: WorldGraph) -> None:
    """
    Each bullet names the room, the place, whether it is open and what is visible.
    """
    engine = WorldQueryEngine(
        world_graph=world_graph,
        response_formatter=BulletListFormatter(),
        maximum_returned_places=2,
    )

    result = engine.execute_query(query=WorldQuery(object_name="object"))

    assert result.text == (
        "- kitchen_1: side_table_1 (apple_1, knife_1)\n"
        "- bedroom_1: desk_1 (orange_1)\n"
        "- 1 more matching places"
    )


def test_json_answer_names_each_place_with_its_room(world_graph: WorldGraph) -> None:
    """
    Each place carries its room, whether it is open if it opens, and its visible
    objects.
    """
    engine = WorldQueryEngine(
        world_graph=world_graph, response_formatter=JsonFormatter()
    )

    result = engine.execute_query(query=WorldQuery(room="kitchen"))

    assert result.text == (
        '{"places": [{"room": "kitchen_1", "place": "side_table_1", '
        '"objects": ["apple_1", "knife_1"]}, {"room": "kitchen_1", "place": '
        '"fridge_1", "open": false, "objects": ["bowl_1"]}]}'
    )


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
