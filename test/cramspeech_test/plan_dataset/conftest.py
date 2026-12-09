"""
The world graph the tests of the plan dataset share.
"""

from __future__ import annotations

import pytest

from cramspeech.plan_dataset.world import (
    ObjectNode,
    PlaceCapability,
    PlaceNode,
    RoomKind,
    RoomNode,
    WorldGraph,
)


# %% world
@pytest.fixture
def world_graph() -> WorldGraph:
    """
    :return: A kitchen and a bedroom that both have a table with fruit, and a fridge
        with an object on top and an object inside.
    """
    surface = frozenset({PlaceCapability.SUPPORTING_SURFACE})
    return WorldGraph(
        world_identifier="two_rooms",
        source_digest="",
        rooms=(
            RoomNode(identifier="kitchen_1", kind=RoomKind.KITCHEN),
            RoomNode(identifier="bedroom_1", kind=RoomKind.BEDROOM),
        ),
        places=(
            PlaceNode(
                identifier="side_table_1",
                label="side table",
                category_labels=("table", "furniture"),
                room_identifier="kitchen_1",
                capabilities=surface,
            ),
            PlaceNode(
                identifier="desk_1",
                label="desk",
                category_labels=("table", "furniture"),
                room_identifier="bedroom_1",
                capabilities=surface,
            ),
            PlaceNode(
                identifier="fridge_1",
                label="fridge",
                category_labels=("cabinet", "furniture"),
                room_identifier="kitchen_1",
                capabilities=surface | {PlaceCapability.OPENABLE},
            ),
        ),
        objects=(
            ObjectNode(
                identifier="apple_1",
                label="apple",
                category_labels=("fruit", "food"),
                place_identifier="side_table_1",
            ),
            ObjectNode(
                identifier="knife_1", label="knife", place_identifier="side_table_1"
            ),
            ObjectNode(
                identifier="orange_1",
                label="orange",
                category_labels=("fruit", "food"),
                place_identifier="desk_1",
            ),
            ObjectNode(identifier="bowl_1", label="bowl", place_identifier="fridge_1"),
            ObjectNode(
                identifier="tomato_1",
                label="tomato",
                category_labels=("fruit", "food"),
                place_identifier="fridge_1",
                is_enclosed=True,
            ),
        ),
    )
