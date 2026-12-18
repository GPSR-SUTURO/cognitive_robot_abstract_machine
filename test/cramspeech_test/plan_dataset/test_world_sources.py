"""
Reading worlds into world graphs.
"""

from __future__ import annotations

import gzip
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from random import Random

import pytest
from cramspeech.inference.exceptions import (
    UnknownRoomKind,
)
from cramspeech.inference.world_reader import (
    HouseholdItemType,
)
from cramspeech.plan_dataset.world_sources import (
    ObjectSpawner,
    ProcthorWorldGraphSource,
)
from cramspeech.planning_core.world import (
    ObjectNode,
    PlaceCapability,
    PlaceNode,
    RoomKind,
    RoomNode,
    WorldGraph,
)
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from typing_extensions import TypeVar

from ..dataset.dataset_files import ProcthorHouseFile

TItem = TypeVar("TItem", bound=HasRootBody)


# %% helpers
def read_houses(*, house_file: Path, directory: Path) -> tuple[WorldGraph, ...]:
    """
    :param house_file: The houses to read.
    :param directory: Where the archive ``train.jsonl.gz`` with the houses is written.
    :return: The world graphs the source reads from the archive.
    """
    archive_path = directory / "train.jsonl.gz"
    archive_path.write_bytes(gzip.compress(house_file.read_bytes()))
    return tuple(
        ProcthorWorldGraphSource(archive_path=archive_path).read_world_graphs()
    )


def house_digest(*, house_index: int) -> str:
    """
    :param house_index: The line of a house in the file with valid houses.
    :return: The digest of the line.
    """
    houses = ProcthorHouseFile.FURNISHED_HOUSE_AND_BOXES.read_bytes().splitlines()
    return sha256(houses[house_index]).hexdigest()


# %% ProcTHOR houses
def test_furnished_house_becomes_a_graph_of_rooms_places_and_objects(
    tmp_path: Path,
) -> None:
    """
    Types that CRAM has a class for take their words, categories and capabilities from
    it.

    Decoration and the toilet are left out together with what is on them.
    """
    furnished_house, _ = read_houses(
        house_file=ProcthorHouseFile.FURNISHED_HOUSE_AND_BOXES, directory=tmp_path
    )

    floor = frozenset({PlaceCapability.FLOOR})
    surface = frozenset({PlaceCapability.SUPPORTING_SURFACE})
    openable = frozenset({PlaceCapability.OPENABLE})
    assert furnished_house == WorldGraph(
        world_identifier="train_00000",
        source_digest=house_digest(house_index=0),
        rooms=(
            RoomNode(identifier="kitchen_1", kind=RoomKind.KITCHEN),
            RoomNode(identifier="living_room_1", kind=RoomKind.LIVING_ROOM),
            RoomNode(identifier="bedroom_1", kind=RoomKind.BEDROOM),
            RoomNode(identifier="bathroom_1", kind=RoomKind.BATHROOM),
        ),
        places=(
            *(
                PlaceNode(
                    identifier=f"floor_{number}",
                    label="floor",
                    room_identifier=room_identifier,
                    capabilities=floor,
                )
                for number, room_identifier in enumerate(
                    ("kitchen_1", "living_room_1", "bedroom_1", "bathroom_1"), start=1
                )
            ),
            PlaceNode(
                identifier="counter_top_1",
                label="counter top",
                category_labels=("furniture",),
                room_identifier="kitchen_1",
                capabilities=surface,
            ),
            PlaceNode(
                identifier="microwave_1",
                label="microwave",
                room_identifier="kitchen_1",
                capabilities=openable,
            ),
            PlaceNode(
                identifier="fridge_1",
                label="fridge",
                category_labels=("cabinet", "furniture"),
                room_identifier="kitchen_1",
                capabilities=openable | surface,
            ),
            PlaceNode(
                identifier="trash_can_1",
                label="trash can",
                category_labels=("furniture",),
                room_identifier="kitchen_1",
                capabilities=frozenset({PlaceCapability.TRASH_RECEPTACLE}),
            ),
            PlaceNode(
                identifier="tv_stand_1",
                label="tv stand",
                category_labels=("furniture",),
                room_identifier="living_room_1",
                capabilities=surface,
            ),
            PlaceNode(
                identifier="television_1",
                label="television",
                category_labels=("furniture",),
                room_identifier="living_room_1",
            ),
            PlaceNode(
                identifier="armchair_1",
                label="armchair",
                category_labels=("chair", "furniture"),
                room_identifier="living_room_1",
                capabilities=frozenset({PlaceCapability.SEAT}),
            ),
            PlaceNode(
                identifier="bed_1",
                label="bed",
                category_labels=("furniture",),
                room_identifier="bedroom_1",
                capabilities=frozenset({PlaceCapability.BED}),
            ),
            PlaceNode(
                identifier="dresser_1",
                label="dresser",
                category_labels=("cabinet", "furniture"),
                room_identifier="bedroom_1",
                capabilities=openable | surface,
            ),
        ),
        objects=(
            ObjectNode(
                identifier="apple_1",
                label="apple",
                category_labels=("fruit", "produce", "food"),
                place_identifier="counter_top_1",
            ),
            ObjectNode(
                identifier="knife_1",
                label="knife",
                category_labels=("cutlery", "tableware"),
                place_identifier="counter_top_1",
            ),
            ObjectNode(
                identifier="knife_2",
                label="knife",
                category_labels=("cutlery", "tableware"),
                place_identifier="counter_top_1",
            ),
            ObjectNode(
                identifier="egg_1", label="egg", place_identifier="counter_top_1"
            ),
            ObjectNode(
                identifier="tomato_1",
                label="tomato",
                category_labels=("fruit", "produce", "food"),
                place_identifier="fridge_1",
                is_enclosed=True,
            ),
            ObjectNode(
                identifier="potato_1",
                label="potato",
                category_labels=("vegetable", "produce", "food"),
                place_identifier="trash_can_1",
            ),
            ObjectNode(
                identifier="remote_control_1",
                label="remote control",
                place_identifier="tv_stand_1",
            ),
            ObjectNode(
                identifier="basketball_1",
                label="basketball",
                place_identifier="floor_2",
            ),
            ObjectNode(identifier="pillow_1", label="pillow", place_identifier="bed_1"),
            ObjectNode(
                identifier="watch_1", label="watch", place_identifier="dresser_1"
            ),
            ObjectNode(
                identifier="cd_1",
                label="cd",
                place_identifier="dresser_1",
                is_enclosed=True,
            ),
        ),
    )


def test_box_is_a_place_only_if_it_holds_an_object(tmp_path: Path) -> None:
    """
    The box with a pencil is a place.

    The box with only decoration and the empty box are objects. The numbers of the
    identifiers start again in each house.
    """
    _, house_with_boxes = read_houses(
        house_file=ProcthorHouseFile.FURNISHED_HOUSE_AND_BOXES, directory=tmp_path
    )

    assert house_with_boxes == WorldGraph(
        world_identifier="train_00001",
        source_digest=house_digest(house_index=1),
        rooms=(RoomNode(identifier="bedroom_1", kind=RoomKind.BEDROOM),),
        places=(
            PlaceNode(
                identifier="floor_1",
                label="floor",
                room_identifier="bedroom_1",
                capabilities=frozenset({PlaceCapability.FLOOR}),
            ),
            PlaceNode(identifier="box_1", label="box", room_identifier="bedroom_1"),
        ),
        objects=(
            ObjectNode(identifier="pencil_1", label="pencil", place_identifier="box_1"),
            ObjectNode(identifier="box_2", label="box", place_identifier="floor_1"),
            ObjectNode(identifier="box_3", label="box", place_identifier="floor_1"),
        ),
    )


def test_room_of_an_unknown_kind_raises(tmp_path: Path) -> None:
    """
    A room that is of no known kind stops the reading instead of being left out.
    """
    with pytest.raises(UnknownRoomKind) as raised:
        read_houses(house_file=ProcthorHouseFile.UNKNOWN_ROOM, directory=tmp_path)

    assert raised.value.type_name == "Observatory"


# %% objects for maps that have none
def test_only_a_map_without_objects_gets_them_in_plain_sight(
    world_graph: WorldGraph,
) -> None:
    """
    Objects go onto the table and the desk, never onto the fridge, which opens.

    A map with objects stays as it is, and a map whose furniture all opens stays empty.
    """
    spawner = ObjectSpawner()
    fridge_only = replace(
        world_graph,
        places=(world_graph.places_by_identifier["fridge_1"],),
        objects=(),
    )

    graph = spawner.spawn_objects(
        world_graph=replace(world_graph, objects=()),
        random_number_generator=Random(0),
    )

    spawned_labels = {
        HouseholdItemType.from_annotation_class(annotation_class=object_class).label
        for object_class in spawner.object_classes
    }
    assert (
        spawner.minimum_object_count
        <= len(graph.objects)
        <= spawner.maximum_object_count
    )
    assert {item.label for item in graph.objects} <= spawned_labels
    assert {item.place_identifier for item in graph.objects} <= {
        "side_table_1",
        "desk_1",
    }
    assert len(graph.objects_by_identifier) == len(graph.objects)
    assert (
        spawner.spawn_objects(
            world_graph=world_graph, random_number_generator=Random(0)
        )
        is world_graph
    )
    assert (
        spawner.spawn_objects(
            world_graph=fridge_only, random_number_generator=Random(0)
        )
        is fridge_only
    )
