"""
Tests for picking objects up and putting them down on shelf layers and into trash cans
in the kitchen environment.
"""

from __future__ import annotations

# %% Imports

from copy import deepcopy

import numpy as np
import pytest

from coraplex.plans.context_extensions import RobotAccess
from coraplex.robot_plans.generated_commands import (
    ActionMapper,
    ActionType,
    GeneratedCommand,
    PayloadKey,
)
from coraplex.robot_plans.pick_and_place import (
    Extent,
    Footprint,
    LayerFront,
    ManipulationPlanner,
    PlacePosesOnShelfLayers,
)
from cramph.context import StatechartContext
from krrood.entity_query_language.query.match import Match
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.predefined_maps.kitchen_environment import KitchenEnvironment
from semantic_digital_twin.reasoning.predicates import OverFloorPlan
from semantic_digital_twin.reasoning.queries import find_the_room_of_an_object
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bathroom,
    Cupboard,
    LivingRoom,
    Milk,
    ShelfLayer,
    TrashCan,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import (
    Scale,
    VolumetricBoundingBox,
)

from ...plan_running import robot_extensions

# %% Fixtures


@pytest.fixture(scope="module")
def _kitchen_with_hsr_setup(_hsr_world_setup: World) -> World:
    """
    The kitchen environment with the HSR standing in the kitchen and a milk carton far
    outside the rooms.
    """
    world = KitchenEnvironment().create_world()
    world.merge_world_at_pose(
        deepcopy(_hsr_world_setup),
        HomogeneousTransformationMatrix.from_xyz_rpy(x=2.5, y=4.0),
    )
    with world.modify_world():
        Milk.create_with_new_body_in_world(
            world=world,
            name="milk",
            world_root_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(
                x=-20.0, y=-20.0
            ),
            scale=Scale(0.06, 0.09, 0.2),
        )
    return world


@pytest.fixture
def kitchen_with_hsr(_kitchen_with_hsr_setup: World) -> World:
    """
    A copy of the kitchen environment with the HSR and a milk carton.
    """
    return deepcopy(_kitchen_with_hsr_setup)


@pytest.fixture
def context(kitchen_with_hsr: World) -> StatechartContext:
    """
    The context of a plan of the HSR in the kitchen environment.
    """
    [robot] = kitchen_with_hsr.get_semantic_annotations_by_type(HSRB)
    return StatechartContext.with_extensions(
        world=kitchen_with_hsr, extensions=robot_extensions(robot)
    )


@pytest.fixture
def milk(kitchen_with_hsr: World) -> Milk:
    """
    The milk carton of the kitchen.
    """
    [milk] = kitchen_with_hsr.get_semantic_annotations_by_type(Milk)
    return milk


@pytest.fixture
def cupboard_fronts(kitchen_with_hsr: World) -> list[LayerFront]:
    """
    The fronts of the shelf layers of the cupboards of the kitchen.
    """
    return LayerFront.find_in_cabinets(world=kitchen_with_hsr, location_type=Cupboard)


def hold(*, held_object: Milk, robot: HSRB) -> None:
    """
    Hangs ``held_object`` off the tool frame of the arm of ``robot``, where it stands.
    """
    world = robot._world
    with world.modify_world():
        world.move_branch(held_object.root, robot.all_arms[0].end_effector.tool_frame)


# %% The outline of a body on a surface


def test_extents_overlap_within_their_clearance() -> None:
    near = Extent(nearest=0.0, farthest=1.0)
    far = Extent(nearest=1.2, farthest=2.0)

    assert near.overlaps(other=far, clearance=0.3)
    assert not near.overlaps(other=far, clearance=0.1)


def test_footprint_turned_a_quarter_turn_swaps_its_extents() -> None:
    footprint = Footprint.from_bounding_box(
        box=VolumetricBoundingBox(
            min_x=0.0,
            min_y=0.0,
            min_z=0.0,
            max_x=2.0,
            max_y=1.0,
            max_z=1.0,
            origin=HomogeneousTransformationMatrix(),
        )
    )

    turned = footprint.turned_and_moved(yaw=np.pi / 2, position=np.array([5.0, 0.0]))

    along_x = turned.projected_extent(
        direction=np.array([1.0, 0.0]), origin=np.zeros(2)
    )
    along_y = turned.projected_extent(
        direction=np.array([0.0, 1.0]), origin=np.zeros(2)
    )
    assert (along_x.nearest, along_x.farthest) == pytest.approx((4.0, 5.0))
    assert (along_y.nearest, along_y.farthest) == pytest.approx((0.0, 2.0))


def test_footprint_is_contained_only_in_a_box_under_all_its_corners() -> None:
    footprint = Footprint.from_bounding_box(
        box=VolumetricBoundingBox(
            min_x=0.0,
            min_y=0.0,
            min_z=0.0,
            max_x=1.0,
            max_y=1.0,
            max_z=1.0,
            origin=HomogeneousTransformationMatrix(),
        )
    )
    large = VolumetricBoundingBox(
        min_x=-1.0,
        min_y=-1.0,
        min_z=0.0,
        max_x=2.0,
        max_y=2.0,
        max_z=1.0,
        origin=HomogeneousTransformationMatrix(),
    )
    narrow = VolumetricBoundingBox(
        min_x=-1.0,
        min_y=-1.0,
        min_z=0.0,
        max_x=0.5,
        max_y=2.0,
        max_z=1.0,
        origin=HomogeneousTransformationMatrix(),
    )

    assert footprint.is_contained_in(box=large)
    assert not footprint.is_contained_in(box=narrow)


# %% The front of a shelf layer


def test_layer_fronts_of_a_cupboard_are_its_shelf_layers_lowest_first(
    kitchen_with_hsr: World, cupboard_fronts: list[LayerFront]
) -> None:
    cupboards_with_layers = [
        cupboard
        for cupboard in kitchen_with_hsr.get_semantic_annotations_by_type(Cupboard)
        if cupboard.get_objects_of_type(ShelfLayer)
    ]
    expected_layers = [
        layer
        for cupboard in cupboards_with_layers
        for layer in sorted(
            cupboard.get_objects_of_type(ShelfLayer),
            key=lambda layer: float(layer.root.global_pose.z),
        )
    ]

    assert [front.layer for front in cupboard_fronts] == expected_layers


def test_layer_fronts_of_a_shelf_layer_kind_leave_out_layers_outside_cabinets(
    kitchen_with_hsr: World, cupboard_fronts: list[LayerFront]
) -> None:
    """
    Only the shelf layers a cabinet holds have an opening to reach in through.
    """
    fronts = LayerFront.find_in_cabinets(
        world=kitchen_with_hsr, location_type=ShelfLayer
    )

    assert [front.layer for front in fronts] == [
        front.layer for front in cupboard_fronts
    ]


def test_finding_layer_fronts_calculates_their_supporting_surfaces(
    cupboard_fronts: list[LayerFront],
) -> None:
    assert all(front.layer.supporting_surface is not None for front in cupboard_fronts)


def test_standing_pose_before_a_layer_faces_into_the_cabinet(
    kitchen_with_hsr: World, cupboard_fronts: list[LayerFront]
) -> None:
    front = cupboard_fronts[0]
    distance = 0.75
    world_P_middle = kitchen_with_hsr.transform(
        front.middle_pose, kitchen_with_hsr.root
    ).to_np()[:2, 3]
    world_V_opening = kitchen_with_hsr.transform(
        front.cabinet.hole_direction, kitchen_with_hsr.root
    ).to_np()[:2]

    standing_pose = front.compute_standing_pose(distance=distance)

    world_P_standing = np.array([float(standing_pose.x), float(standing_pose.y)])
    assert np.linalg.norm(world_P_standing - world_P_middle) == pytest.approx(distance)
    assert float(standing_pose.yaw) == pytest.approx(
        float(np.arctan2(-world_V_opening[1], -world_V_opening[0]))
    )


# %% Where on shelf layers a held object can be put


def test_place_pose_on_a_shelf_layer_stands_the_object_on_the_layer(
    context: StatechartContext, milk: Milk, cupboard_fronts: list[LayerFront]
) -> None:
    robot = context.require_extension(extension_type=RobotAccess).robot
    hold(held_object=milk, robot=robot)
    front = cupboard_fronts[0]
    poses = PlacePosesOnShelfLayers(
        fronts=[front], held_object=milk, arm=robot.all_arms[0]
    )

    place_pose = next(iter(poses))

    world = context.world
    surface = front.layer.supporting_surface
    surface_P_place = world.transform(place_pose, surface).to_np()[:3, 3]
    held_box = milk.root.collision.as_bounding_box_collection_in_frame(
        milk.root
    ).bounding_box()
    box = front.surface_box
    assert box.min_x <= surface_P_place[0] <= box.max_x
    assert box.min_y <= surface_P_place[1] <= box.max_y
    assert surface_P_place[2] == pytest.approx(box.max_z - held_box.min_z)


def test_place_pose_on_a_shelf_layer_points_the_hand_into_the_cabinet(
    context: StatechartContext, milk: Milk, cupboard_fronts: list[LayerFront]
) -> None:
    robot = context.require_extension(extension_type=RobotAccess).robot
    arm = robot.all_arms[0]
    hold(held_object=milk, robot=robot)
    front = cupboard_fronts[0]
    world = context.world
    world_V_opening = world.transform(front.cabinet.hole_direction, world.root).to_np()[
        :2
    ]
    approach_x, approach_y = arm.end_effector.held_body_T_grasp.to_np()[:2, 0]

    place_pose = next(
        iter(PlacePosesOnShelfLayers(fronts=[front], held_object=milk, arm=arm))
    )

    hand_yaw = float(place_pose.yaw) + float(np.arctan2(approach_y, approach_x))
    inward_yaw = float(np.arctan2(-world_V_opening[1], -world_V_opening[0]))
    assert np.cos(hand_yaw - inward_yaw) == pytest.approx(1.0)


def test_object_held_by_contact_alone_is_turned_like_an_attached_one(
    context: StatechartContext, milk: Milk, cupboard_fronts: list[LayerFront]
) -> None:
    """
    In a physical simulation the fingers hold the object by friction, without it hanging
    off the tool frame.
    """
    robot = context.require_extension(extension_type=RobotAccess).robot
    arm = robot.all_arms[0]
    poses = PlacePosesOnShelfLayers(
        fronts=cupboard_fronts[:1], held_object=milk, arm=arm
    )
    assert arm.end_effector.held_body is None

    place_pose_held_by_contact = next(iter(poses))
    hold(held_object=milk, robot=robot)
    place_pose_attached = next(iter(poses))

    assert float(place_pose_held_by_contact.yaw) == pytest.approx(
        float(place_pose_attached.yaw)
    )


# %% Mapping a placing to the kind of place it names


def test_placing_in_a_cupboard_stands_before_its_lowest_shelf_layer(
    context: StatechartContext, milk: Milk, cupboard_fronts: list[LayerFront]
) -> None:
    [cupboard, *_] = context.world.get_semantic_annotations_by_type(Cupboard)

    placing = ActionMapper(context=context).create_placing(
        named_object=milk, location_type=Cupboard, location=cupboard
    )

    expected = cupboard_fronts[0].compute_standing_pose(
        distance=ManipulationPlanner.shelf_standing_distance
    )
    assert (
        float(placing.standing_pose.x),
        float(placing.standing_pose.y),
        float(placing.standing_pose.yaw),
    ) == pytest.approx((float(expected.x), float(expected.y), float(expected.yaw)))


def test_placing_in_a_cupboard_tries_poses_on_its_shelf_layers(
    context: StatechartContext, milk: Milk
) -> None:
    [cupboard, *_] = context.world.get_semantic_annotations_by_type(Cupboard)

    placing = ActionMapper(context=context).create_placing(
        named_object=milk, location_type=Cupboard, location=cupboard
    )

    assert isinstance(placing.manipulation, Match)


def test_dropping_into_a_trash_can_lets_go_above_its_rim(
    context: StatechartContext, milk: Milk
) -> None:
    world = context.world
    [trash_can, *_] = world.get_semantic_annotations_by_type(TrashCan)

    placing = ActionMapper(context=context).create_placing(
        named_object=milk, location_type=TrashCan, location=trash_can
    )

    trash_can_box = trash_can.root.collision.as_bounding_box_collection_in_frame(
        trash_can.root
    ).bounding_box()
    held_box = milk.root.collision.as_bounding_box_collection_in_frame(
        milk.root
    ).bounding_box()
    trash_can_P_drop = world.transform(
        placing.manipulated_location, trash_can.root
    ).to_np()[:3, 3]
    assert trash_can_P_drop == pytest.approx(
        [
            0.0,
            0.0,
            trash_can_box.max_z - held_box.min_z + ManipulationPlanner.drop_clearance,
        ]
    )


# %% Placing in the room an instruction names


def place_step(location: str) -> dict[str, str]:
    """
    :param location: The place the step names.
    :return: A step that puts the milk down there.
    """
    return {
        PayloadKey.ACTION: ActionType.PLACE,
        PayloadKey.OBJECT: "milk",
        PayloadKey.LOCATION: location,
    }


def navigate_step(location: str) -> dict[str, str]:
    """
    :param location: The place the step names.
    :return: A step that drives there.
    """
    return {PayloadKey.ACTION: ActionType.NAVIGATE, PayloadKey.LOCATION: location}


@pytest.mark.parametrize(
    "steps, instruction",
    [
        (
            [navigate_step("cupboard"), place_step("cupboard")],
            "place the milk on the cupboard in the living room",
        ),
        (
            [navigate_step("living room"), place_step("cupboard")],
            "go to the living room and place the milk on the cupboard",
        ),
        (
            [navigate_step("living room"), place_step("living room cupboard")],
            "place the milk on the living room cupboard",
        ),
    ],
)
def test_placing_stays_in_the_named_room_that_lacks_the_furniture(
    context: StatechartContext, steps: list[dict[str, str]], instruction: str
) -> None:
    """
    The living room has no cupboard, so the milk is put down on another surface there,
    not on a cupboard of another room.
    """
    [living_room] = context.world.get_semantic_annotations_by_type(LivingRoom)

    command = GeneratedCommand.from_json(
        {PayloadKey.PLANS: [steps]}, instruction, context
    )

    driving, placing = command.plans[0].actions
    assert driving.location is living_room
    assert placing.location is living_room
    assert OverFloorPlan(
        pose=placing.action.manipulated_location, floor=living_room.floor.root
    )()


def test_placing_on_furniture_of_the_named_room_takes_the_one_there(
    context: StatechartContext, cupboard_fronts: list[LayerFront]
) -> None:
    """
    Of the cupboards of the kitchen environment, the one in the named room is taken.
    """
    cupboard = cupboard_fronts[0].cabinet
    room = find_the_room_of_an_object(cupboard)

    command = GeneratedCommand.from_json(
        {PayloadKey.PLANS: [[navigate_step("cupboard"), place_step("cupboard")]]},
        "place the milk on the cupboard in the bathroom",
        context,
    )

    driving, placing = command.plans[0].actions
    assert isinstance(room, Bathroom)
    assert driving.location is cupboard
    assert placing.location is cupboard
    assert isinstance(placing.action.manipulation, Match)
