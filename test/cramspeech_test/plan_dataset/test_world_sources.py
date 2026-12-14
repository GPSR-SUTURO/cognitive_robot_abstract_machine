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
from cramspeech.plan_dataset.exceptions import (
    UnknownRoomKind,
)
from cramspeech.plan_dataset.world_sources import (
    HouseholdItemType,
    ObjectSpawner,
    ProcthorWorldGraphSource,
    WorldGraphReader,
)
from cramspeech.planning_core.world import (
    HouseholdItemNode,
    ObjectNode,
    PlaceCapability,
    PlaceNode,
    RoomKind,
    RoomNode,
    WorldGraph,
)
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.robot_parts import EndEffector
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Apple,
    Bed,
    Bowl,
    Cabinet,
    CounterTop,
    Cup,
    Door,
    Drawer,
    Floor,
    Handle,
    Kitchen,
    KitchenIsland,
    LivingRoom,
    Milk,
    Oven,
    Shelf,
    Sink,
    Table,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Scale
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
            PlaceNode(
                identifier="floor_1",
                label="floor",
                room_identifier="kitchen_1",
                capabilities=floor,
            ),
            PlaceNode(
                identifier="floor_2",
                label="floor",
                room_identifier="living_room_1",
                capabilities=floor,
            ),
            PlaceNode(
                identifier="floor_3",
                label="floor",
                room_identifier="bedroom_1",
                capabilities=floor,
            ),
            PlaceNode(
                identifier="floor_4",
                label="floor",
                room_identifier="bathroom_1",
                capabilities=floor,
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


# %% CRAM worlds
def add_box(
    *,
    world: World,
    item_class: type[TItem],
    name: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
) -> TItem:
    """
    :param world: The world to add to.
    :param item_class: The class of the new item.
    :param name: The name of the new item.
    :param center: The center of the item in the world, in meters.
    :param size: The outer size of the item, in meters.
    :return: The new item, which is hollow if its class is a case.
    """
    return item_class.create_with_new_body_in_world(
        name=name,
        world=world,
        world_root_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(
            *center, reference_frame=world.root
        ),
        scale=Scale(*size),
    )


def create_furnished_world() -> World:
    """
    :return: A kitchen at negative x and a living room at positive x.

    The kitchen has an island and a cabinet with a drawer, which a counter top with a
    sink covers in part. The living room has a table, an oven in an open shelf and a door.
    """
    world = World.create_with_root_body("root")
    with world.modify_world():
        for room_class, x in ((Kitchen, -2.0), (LivingRoom, 2.0)):
            floor = add_box(
                world=world,
                item_class=Floor,
                name=f"{room_class.__name__}_floor",
                center=(x, 0, -0.01),
                size=(4, 4, 0.02),
            )
            world.add_semantic_annotation(
                room_class(name=PrefixedName(room_class.__name__), floor=floor)
            )
        counter_top = add_box(
            world=world,
            item_class=CounterTop,
            name="counter_top",
            center=(-3, 0, 0.82),
            size=(0.6, 2, 0.04),
        )
        counter_top.add(
            add_box(
                world=world,
                item_class=Sink,
                name="sink",
                center=(-3, 0.7, 0.845),
                size=(0.4, 0.4, 0.01),
            )
        )
        cabinet = add_box(
            world=world,
            item_class=Cabinet,
            name="cabinet",
            center=(-3, 0, 0.4),
            size=(0.6, 3, 0.8),
        )
        drawer = add_box(
            world=world,
            item_class=Drawer,
            name="drawer",
            center=(-3, 0.5, 0.6),
            size=(0.5, 0.8, 0.2),
        )
        cabinet.add(drawer)
        drawer.add(
            add_box(
                world=world,
                item_class=Handle,
                name="handle",
                center=(-2.7, 0.5, 0.6),
                size=(0.05, 0.02, 0.1),
            )
        )
        island = KitchenIsland.create_with_new_body_in_world(
            name="island",
            world=world,
            world_root_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(
                -1, reference_frame=world.root
            ),
        )
        island.add(
            add_box(
                world=world,
                item_class=CounterTop,
                name="island_top",
                center=(-1, 0, 0.82),
                size=(0.6, 1, 0.04),
            )
        )
        add_box(
            world=world,
            item_class=Table,
            name="table",
            center=(2, 0, 0.7),
            size=(1, 1, 0.04),
        )
        add_box(
            world=world,
            item_class=Shelf,
            name="shelf",
            center=(3, 1, 1),
            size=(0.4, 0.8, 2),
        )
        add_box(
            world=world,
            item_class=Oven,
            name="oven",
            center=(3, 1, 1.5),
            size=(0.3, 0.6, 0.4),
        )
        add_box(
            world=world,
            item_class=Door,
            name="door",
            center=(4, -1, 1),
            size=(0.04, 0.9, 2),
        )
        world.add_semantic_annotation(Bed(name=PrefixedName("bed_without_body")))
    return world


def test_rooms_and_furniture_of_a_world_become_places() -> None:
    """
    The drawer and the top of the island belong to their furniture, while the sink is a
    place of its own.

    Furniture without a door or a drawer does not open, and a bed without a body is left
    out. Every world with this content has the same graph.
    """
    graph, graph_of_second_world = (
        WorldGraphReader(world=create_furnished_world()).read_world_graph(
            world_identifier="furnished"
        )
        for _ in range(2)
    )

    surface = frozenset({PlaceCapability.SUPPORTING_SURFACE})
    assert graph == graph_of_second_world
    assert [room.identifier for room in graph.rooms] == ["kitchen_1", "living_room_1"]
    assert {
        place.identifier: (place.room_identifier, place.capabilities)
        for place in graph.places
    } == {
        "floor_1": ("kitchen_1", {PlaceCapability.FLOOR}),
        "floor_2": ("living_room_1", {PlaceCapability.FLOOR}),
        "counter_top_1": ("kitchen_1", surface),
        "sink_1": ("kitchen_1", frozenset()),
        "cabinet_1": ("kitchen_1", surface | {PlaceCapability.OPENABLE}),
        "kitchen_island_1": ("kitchen_1", surface),
        "table_1": ("living_room_1", surface),
        "shelf_1": ("living_room_1", surface),
        "oven_1": ("living_room_1", frozenset()),
    }
    assert not graph.objects


@pytest.mark.parametrize(
    ("center", "expected_place", "is_enclosed"),
    [
        pytest.param((-3, 0.5, 0.6), "cabinet_1", True, id="in a drawer"),
        pytest.param((-3, -0.5, 0.4), "cabinet_1", True, id="under a counter"),
        pytest.param((-3, 1.3, 0.85), "cabinet_1", False, id="on a cabinet"),
        pytest.param((-3, -0.5, 0.89), "counter_top_1", False, id="on a counter"),
        pytest.param((-3, 0.7, 0.9), "sink_1", False, id="in a sink"),
        pytest.param((-1, 0, 0.89), "kitchen_island_1", False, id="on an island"),
        pytest.param((2, 0, 0.77), "table_1", False, id="on a table"),
        pytest.param((2, 0, 0.8), "table_1", False, id="above a table"),
        pytest.param((3, 1, 1), "shelf_1", False, id="in an open shelf"),
        pytest.param((3, 1, 1.5), "oven_1", False, id="in an oven in a shelf"),
        pytest.param((2, 0, 0.05), "floor_2", False, id="under a table"),
        pytest.param((-2, 1, 0.05), "floor_1", False, id="on the floor"),
    ],
)
def test_object_is_at_the_furniture_around_or_below_it(
    center: tuple[float, float, float], expected_place: str, is_enclosed: bool
) -> None:
    """
    Only an object inside furniture that opens is enclosed.
    """
    world = create_furnished_world()
    add_box(
        world=world, item_class=Apple, name="apple", center=center, size=(0.1, 0.1, 0.1)
    )

    graph = WorldGraphReader(world=world).read_world_graph(world_identifier="furnished")

    assert graph.objects == (
        ObjectNode(
            identifier="apple_1",
            label="apple",
            category_labels=("fruit", "produce", "food"),
            place_identifier=expected_place,
            is_enclosed=is_enclosed,
        ),
    )


@pytest.mark.parametrize(
    "apple_height",
    [pytest.param(0.87, id="on a bowl"), pytest.param(0.9, id="above a bowl")],
)
def test_object_is_where_the_object_below_it_is(apple_height: float) -> None:
    """
    The apple touches at most the bowl, and the bowl stands on the table.
    """
    world = create_furnished_world()
    for item_class, height in ((Apple, apple_height), (Bowl, 0.77)):
        add_box(
            world=world,
            item_class=item_class,
            name=item_class.__name__,
            center=(2, 0, height),
            size=(0.1, 0.1, 0.1),
        )

    graph = WorldGraphReader(world=world).read_world_graph(world_identifier="furnished")

    assert [item.place_identifier for item in graph.objects] == ["table_1", "table_1"]


def test_objects_that_overlap_above_a_table_are_at_the_table() -> None:
    """
    Each apple is straight above the other, as when perception sees one apple twice.
    """
    world = create_furnished_world()
    for name, height in (("apple", 0.8), ("same_apple", 0.79)):
        add_box(
            world=world,
            item_class=Apple,
            name=name,
            center=(2, 0, height),
            size=(0.1, 0.1, 0.1),
        )

    graph = WorldGraphReader(world=world).read_world_graph(world_identifier="furnished")

    assert [item.place_identifier for item in graph.objects] == ["table_1", "table_1"]


def test_attached_object_is_at_the_furniture_it_is_attached_to() -> None:
    """
    The attachment counts even if the object touches nothing, but it does not enclose
    the object.
    """
    world = create_furnished_world()
    [cabinet] = [
        annotation
        for annotation in world.get_semantic_annotations_by_type(Cabinet)
        if not isinstance(annotation, Shelf)
    ]
    milk = add_box(
        world=world,
        item_class=Milk,
        name="milk",
        center=(-3, 0, 1.5),
        size=(0.1, 0.1, 0.1),
    )
    with world.modify_world():
        cabinet.add_object(milk)

    graph = WorldGraphReader(world=world).read_world_graph(world_identifier="furnished")

    [item] = graph.objects
    assert item.place_identifier == "cabinet_1"
    assert not item.is_enclosed


@pytest.mark.parametrize(
    ("root_position", "expected_place"),
    [
        pytest.param((2, 0, 2.77), "table_1", id="on a table"),
        pytest.param((3, 1, 3), "shelf_1", id="in a shelf"),
    ],
)
def test_geometry_below_the_root_of_an_object_counts(
    root_position: tuple[float, float, float], expected_place: str
) -> None:
    """
    The root of the milk has no geometry, and its carton is two meters below the root.
    """
    world = create_furnished_world()
    milk = Milk.create_with_new_body_in_world(
        name="milk",
        world=world,
        world_root_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(
            *root_position, reference_frame=world.root
        ),
    )
    Milk.get_default_root_kinematic_structure_entity_specification(
        name="carton", scale=Scale(0.1, 0.1, 0.1)
    ).spawn(
        world,
        parent=milk.root,
        parent_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(
            z=-2, reference_frame=milk.root
        ),
    )

    graph = WorldGraphReader(world=world).read_world_graph(world_identifier="furnished")

    assert [item.place_identifier for item in graph.objects] == [expected_place]


def test_world_without_rooms_is_one_apartment() -> None:
    """
    An object without geometry is at no furniture, so it lies on the floor.
    """
    world = World.create_with_root_body("root")
    Cup.create_with_new_body_in_world(name="cup", world=world)

    graph = WorldGraphReader(world=world).read_world_graph(world_identifier="empty")

    assert graph.rooms == (RoomNode(identifier="apartment_1", kind=RoomKind.APARTMENT),)
    assert [item.place_identifier for item in graph.objects] == ["floor_1"]


# %% held objects
def put_apple_into_a_gripper(*, world: World) -> None:
    """
    Hang a new apple below the tool frame of a gripper, as a pick-up attaches it.

    :param world: A world with a robot.
    """
    gripper = world.get_semantic_annotations_by_type(EndEffector)[0]
    apple = Apple.create_with_new_body_in_world(
        name="apple",
        world=world,
        world_root_T_self=world.compute_forward_kinematics(
            world.root, gripper.tool_frame
        ),
        scale=Scale(0.07, 0.07, 0.07),
    )
    world.move_branch(branch_root=apple.root, new_parent=gripper.tool_frame)


def test_object_in_a_gripper_is_held_at_no_place(pr2_world_copy: World) -> None:
    """
    The apple is held instead of lying on the floor below the robot.
    """
    put_apple_into_a_gripper(world=pr2_world_copy)

    graph = WorldGraphReader(world=pr2_world_copy).read_world_graph(
        world_identifier="pr2"
    )

    apple_type = HouseholdItemType.from_annotation_class(annotation_class=Apple)
    assert graph.objects == ()
    assert graph.held_objects == (
        HouseholdItemNode(
            identifier="apple_1",
            label=apple_type.label,
            category_labels=apple_type.category_labels,
        ),
    )


def test_held_object_changes_the_digest(pr2_world_copy: World) -> None:
    """
    A world in which the robot holds an object is not the same world without it.
    """
    digest_without_apple = (
        WorldGraphReader(world=pr2_world_copy)
        .read_world_graph(world_identifier="pr2")
        .source_digest
    )
    put_apple_into_a_gripper(world=pr2_world_copy)

    graph = WorldGraphReader(world=pr2_world_copy).read_world_graph(
        world_identifier="pr2"
    )

    assert graph.source_digest != digest_without_apple


# %% objects for maps that have none
def test_map_without_objects_gets_objects_in_plain_sight(
    world_graph: WorldGraph,
) -> None:
    """
    Objects go onto the table and the desk, never onto the fridge, which opens.
    """
    spawner = ObjectSpawner()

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


def test_map_with_objects_stays_as_it_is(world_graph: WorldGraph) -> None:
    """
    Only a map without any object gets new ones.
    """
    graph = ObjectSpawner().spawn_objects(
        world_graph=world_graph, random_number_generator=Random(0)
    )

    assert graph is world_graph


def test_map_whose_furniture_all_opens_stays_empty(world_graph: WorldGraph) -> None:
    """
    Objects in a closed fridge would be hidden from the map, so none are put there.
    """
    fridge_only = replace(
        world_graph,
        places=(world_graph.places_by_identifier["fridge_1"],),
        objects=(),
    )

    graph = ObjectSpawner().spawn_objects(
        world_graph=fridge_only, random_number_generator=Random(0)
    )

    assert graph is fridge_only
