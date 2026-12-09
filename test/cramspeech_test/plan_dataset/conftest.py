"""
The world, the states and the identifiers the tests of the plan dataset share.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from cramspeech.plan_dataset.commands import CommandCatalog
from cramspeech.plan_dataset.domain import (
    ClothingColor,
    ClothingItem,
    GuestName,
    PersonGesture,
    PersonPosture,
    PersonState,
    SymbolicState,
)
from cramspeech.plan_dataset.plan_language import PersonName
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


@pytest.fixture(scope="module")
def catalog() -> CommandCatalog:
    """
    :return: The commands of the command file.
    """
    return CommandCatalog.from_resource()


@pytest.fixture
def command_world() -> WorldGraph:
    """
    :return: A kitchen with a side table, a fridge and a trash can with a bottle in it,
        a bedroom with a desk, and a living room with a sofa and a ball on the floor.
    """
    surface = frozenset({PlaceCapability.SUPPORTING_SURFACE})
    return WorldGraph(
        world_identifier="three_rooms",
        source_digest="",
        rooms=(
            RoomNode(identifier="kitchen_1", kind=RoomKind.KITCHEN),
            RoomNode(identifier="bedroom_1", kind=RoomKind.BEDROOM),
            RoomNode(identifier="living_room_1", kind=RoomKind.LIVING_ROOM),
        ),
        places=(
            PlaceNode(
                identifier="side_table_1",
                label="side table",
                room_identifier="kitchen_1",
                capabilities=surface,
            ),
            PlaceNode(
                identifier="fridge_1",
                label="fridge",
                room_identifier="kitchen_1",
                capabilities=surface | {PlaceCapability.OPENABLE},
            ),
            PlaceNode(
                identifier="trash_can_1",
                label="trash can",
                room_identifier="kitchen_1",
                capabilities=frozenset({PlaceCapability.TRASH_RECEPTACLE}),
            ),
            PlaceNode(
                identifier="desk_1",
                label="desk",
                room_identifier="bedroom_1",
                capabilities=surface,
            ),
            PlaceNode(
                identifier="sofa_1",
                label="sofa",
                room_identifier="living_room_1",
                capabilities=frozenset({PlaceCapability.SEAT}),
            ),
            PlaceNode(
                identifier="floor_1",
                label="floor",
                room_identifier="living_room_1",
                capabilities=frozenset({PlaceCapability.FLOOR}),
            ),
        ),
        objects=(
            ObjectNode(
                identifier="apple_1",
                label="apple",
                category_labels=("fruit",),
                place_identifier="side_table_1",
            ),
            ObjectNode(
                identifier="knife_1",
                label="knife",
                category_labels=("cutlery",),
                place_identifier="side_table_1",
            ),
            ObjectNode(
                identifier="bottle_1",
                label="bottle",
                category_labels=("container",),
                place_identifier="trash_can_1",
            ),
            ObjectNode(
                identifier="tomato_1",
                label="tomato",
                category_labels=("fruit",),
                place_identifier="fridge_1",
                is_enclosed=True,
            ),
            ObjectNode(
                identifier="orange_1",
                label="orange",
                category_labels=("fruit",),
                place_identifier="desk_1",
            ),
            ObjectNode(
                identifier="cup_1",
                label="cup",
                category_labels=("tableware",),
                place_identifier="desk_1",
            ),
            ObjectNode(
                identifier="ball_1",
                label="ball",
                category_labels=("toy",),
                place_identifier="floor_1",
            ),
        ),
    )


# %% states
@pytest.fixture
def start_state(world_graph: WorldGraph) -> SymbolicState:
    """
    :return: The robot in the kitchen and the operator in the bedroom.
    """
    return SymbolicState.from_world_graph(
        world_graph=world_graph,
        robot_location="kitchen_1",
        operator_location="bedroom_1",
    )


@pytest.fixture
def guest_state(start_state: SymbolicState) -> SymbolicState:
    """
    :return: The start with three guests the map does not show: Angel waving at the
        desk in the bedroom, Jane in the open kitchen, and Axel at the kitchen table,
        who walks to the bedroom once met.
    """
    return replace(
        start_state,
        people=(
            *start_state.people,
            PersonState(
                name=GuestName.ANGEL,
                location_identifier="desk_1",
                posture=PersonPosture.STANDING,
                gesture=PersonGesture.WAVING,
                clothing_color=ClothingColor.RED,
                clothing_item=ClothingItem.JACKET,
            ),
            PersonState(
                name=GuestName.JANE,
                location_identifier="kitchen_1",
                posture=PersonPosture.STANDING,
                clothing_color=ClothingColor.ORANGE,
                clothing_item=ClothingItem.COAT,
            ),
            PersonState(
                name=GuestName.AXEL,
                location_identifier="side_table_1",
                posture=PersonPosture.STANDING,
                gesture=PersonGesture.POINTING_LEFT,
                clothing_color=ClothingColor.BLUE,
                clothing_item=ClothingItem.SHIRT,
                location_after_meeting="bedroom_1",
            ),
        ),
    )


# %% identifiers
def reveal_everything(*, world_graph: WorldGraph) -> frozenset[str]:
    """
    :param world_graph: A world.
    :return: Every identifier of the world and the operator.
    """
    return frozenset(
        (
            PersonName.OPERATOR,
            *(room.identifier for room in world_graph.rooms),
            *(place.identifier for place in world_graph.places),
            *(item.identifier for item in world_graph.objects),
        )
    )
