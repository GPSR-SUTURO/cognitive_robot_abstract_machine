"""
Reading CRAM worlds into world graphs.
"""

from __future__ import annotations

import pytest
from cramspeech.inference.exceptions import NotExactlyOneRobot
from cramspeech.inference.world_reader import (
    HouseholdItemType,
    WorldGraphReader,
)
from cramspeech.planning_core.world import (
    HouseholdItemNode,
    ObjectNode,
    PlaceCapability,
    RoomKind,
    RoomNode,
)
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix, Vector3
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.minimal_robot import MinimalRobot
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
from semantic_digital_twin.specifications.connections import (
    PrismaticConnectionSpecification,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.degree_of_freedom import (
    DegreeOfFreedomLimits,
)
from semantic_digital_twin.world_description.geometry import Scale
from typing_extensions import TypeVar

TItem = TypeVar("TItem", bound=HasRootBody)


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


def test_identifiers_lead_back_to_what_they_were_read_from() -> None:
    """
    Every identifier of a room, a floor or a piece of furniture leads to the annotation
    it was made from, and every object to its node.
    """
    world = create_furnished_world()
    with world.modify_world():
        apple = add_box(
            world=world,
            item_class=Apple,
            name="apple",
            center=(2, 0, 0.77),
            size=(0.1, 0.1, 0.1),
        )

    read_world = WorldGraphReader(world=world).read_world()

    graph = read_world.to_world_graph(world_identifier="furnished")
    [kitchen] = world.get_semantic_annotations_by_type(Kitchen)
    [island] = world.get_semantic_annotations_by_type(KitchenIsland)
    locations = read_world.locations_by_identifier
    assert locations.keys() == {
        *graph.rooms_by_identifier,
        *graph.places_by_identifier,
    }
    assert locations["kitchen_1"] is kitchen
    assert locations["floor_1"] is kitchen
    assert locations["kitchen_island_1"] is island
    assert read_world.object_nodes == {apple: graph.objects[0]}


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
    "items",
    [
        pytest.param(((Apple, 0.87), (Bowl, 0.77)), id="on a bowl"),
        pytest.param(((Apple, 0.9), (Bowl, 0.77)), id="above a bowl"),
        pytest.param(((Apple, 0.8), (Apple, 0.79)), id="overlapping a second apple"),
    ],
)
def test_object_is_where_the_object_below_it_is(
    items: tuple[tuple[type[HasRootBody], float], ...],
) -> None:
    """
    An object that touches at most another one, or that overlaps it as when perception
    sees one apple twice, is at the table the other one stands on.
    """
    world = create_furnished_world()
    for index, (item_class, height) in enumerate(items):
        add_box(
            world=world,
            item_class=item_class,
            name=f"{item_class.__name__}_{index}",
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


# %% the robot and what stands open
def add_robot(*, world: World, x: float) -> None:
    """
    :param world: The world to add to.
    :param x: Where the new robot stands on the x-axis, in meters.
    """
    body = add_box(
        world=world, item_class=Cup, name="base", center=(x, 1, 0.1), size=(0.1,) * 3
    ).root
    MinimalRobot.from_branch_in_world(branch_root=body)


@pytest.mark.parametrize(
    ("x", "room_identifier"), [(-2.0, "kitchen_1"), (2.0, "living_room_1")]
)
def test_snapshot_says_in_which_room_the_robot_stands(
    x: float, room_identifier: str
) -> None:
    """
    The robot is in the room whose floor is closest to its root.
    """
    world = create_furnished_world()
    add_robot(world=world, x=x)

    snapshot = WorldGraphReader(world=world).read_snapshot(world_identifier="furnished")

    assert snapshot.robot_location == room_identifier


@pytest.mark.parametrize(
    ("limits", "position", "open_containers"),
    [
        ((0.0, 0.4), 0.0, frozenset()),
        ((0.0, 0.4), 0.2, frozenset()),
        ((0.0, 0.4), 0.4, frozenset({"cabinet_1"})),
        ((-0.4, 0.0), 0.0, frozenset()),
        ((-0.4, 0.0), -0.4, frozenset({"cabinet_1"})),
    ],
)
def test_furniture_is_open_only_once_its_drawer_is_almost_fully_out(
    limits: tuple[float, float], position: float, open_containers: frozenset[str]
) -> None:
    """
    A half open drawer still counts as closed, and so does one at position zero,
    whichever way its joint opens.
    """
    world = create_furnished_world()
    add_robot(world=world, x=-2.0)
    [drawer] = world.get_semantic_annotations_by_type(Drawer)
    lower_position, upper_position = limits
    joint = drawer.mount_on_movable_joint(
        PrismaticConnectionSpecification(
            axis=Vector3.X(),
            dof_limits=DegreeOfFreedomLimits.from_position_range_and_speed(
                lower_position=lower_position,
                upper_position=upper_position,
                maximum_speed=1.0,
            ),
        )
    )
    joint.position = position

    snapshot = WorldGraphReader(world=world).read_snapshot(world_identifier="furnished")

    assert snapshot.open_containers == open_containers


@pytest.mark.parametrize("robot_count", [0, 2])
def test_snapshot_needs_exactly_one_robot(robot_count: int) -> None:
    """
    Without a robot, or with several, nothing says whose location the plan starts at.
    """
    world = create_furnished_world()
    for x in range(robot_count):
        add_robot(world=world, x=float(x))

    with pytest.raises(NotExactlyOneRobot):
        WorldGraphReader(world=world).read_snapshot(world_identifier="furnished")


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


def test_object_in_a_gripper_is_held_at_no_place_and_changes_the_digest(
    pr2_world_copy: World,
) -> None:
    """
    The apple is held instead of lying on the floor below the robot, and a world in
    which the robot holds an object is not the same world without it.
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

    apple_type = HouseholdItemType.from_annotation_class(annotation_class=Apple)
    assert graph.objects == ()
    assert graph.held_objects == (
        HouseholdItemNode(
            identifier="apple_1",
            label=apple_type.label,
            category_labels=apple_type.category_labels,
        ),
    )
    assert graph.source_digest != digest_without_apple
