"""
Tests for the scene and the simulation of the GPSR demonstration.
"""

from __future__ import annotations

# %% Imports
import importlib.util
import sys
from copy import deepcopy
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from types import ModuleType

import mujoco
import numpy
import pytest
from typing_extensions import Iterator

from coraplex.demonstrations import RobotDemonstration
from coraplex.robot_plans.exceptions import NoPersonFound
from coraplex.perception import CameraFrameCapture
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import RealRobotPlanExecutor
from coraplex.plans.plan_transformation import PlanRewriting
from coraplex.robot_plans.actions.composite.exceptions import NoFreeSpotInFrontOfPerson
from coraplex.robot_plans.actions.composite.searching import FindPersonAction
from coraplex.robot_plans.actions.core.talking import TalkingAction
from coraplex.robot_plans.generated_commands import (
    ActionType,
    GeneratedCommand,
    PayloadKey,
    PersonDetection,
    WorldReferenceResolver,
)
from coraplex.robot_plans.plan_transformations import DetectWithRoboKudo
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramspeech.inference.plan import InstructionPlans
from cramspeech.inference.plan_model import PlanModel
from cramspeech.speech_recognizer import SpeechRecognizer
from cramspeech.transcription import Transcript
from krrood.adapters.json_serializer import from_json, to_json
from robokudo.analysis_engine_process import (
    AnalysisEngineModule,
    AnalysisEngineProcess,
)
from robokudo.io.simulated_camera import RoboKudoSimulatedPerception
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.collision_checking.gripped_object_rules import (
    AllowCollisionWithGrippedObjects,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.predefined_maps.kitchen_environment import KitchenEnvironment
from semantic_digital_twin.reasoning.queries import (
    find_objects_in_room,
    find_the_room_of_an_object,
)
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.semantic_annotations.mixins import IsPerceivable
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Door,
    Handle,
    Human,
    Kitchen,
    LivingRoom,
    Room,
    ShelfLayer,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
)
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

from ..plan_running import robot_extensions, run_plan


# %% Fixtures


@pytest.fixture(scope="module")
def gpsr_demo() -> Iterator[ModuleType]:
    """
    The GPSR demonstration, loaded from its directory and importable by its name while
    the tests of this module run, so that copies of its worlds find its classes.
    """
    folder = Path(__file__).parents[2] / "coraplex" / "demos" / "coraplex_gpsr_demo"
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(folder))
        specification = importlib.util.spec_from_file_location(
            "gpsr_demo", folder / "demo.py"
        )
        module = importlib.util.module_from_spec(specification)
        patch.setitem(sys.modules, specification.name, module)
        specification.loader.exec_module(module)
        yield module


@pytest.fixture
def falling_box_world() -> World:
    """
    A world whose only link is a 10 cm box hanging free one metre above the root.
    """
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName("root"))
        world.add_body(root)
        box = Body(name=PrefixedName("box"))
        geometry = ShapeCollection(
            [Box(scale=Scale(0.1, 0.1, 0.1))], reference_frame=box
        )
        box.collision, box.visual = geometry, geometry
        world.add_connection(
            Connection6DoF.create_with_dofs(
                world=world,
                parent=root,
                child=box,
                parent_T_connection_expression=HomogeneousTransformationMatrix.from_xyz_rpy(
                    z=1.0, reference_frame=root
                ),
            )
        )
    return world


@pytest.fixture
def falling_box_simulation(
    gpsr_demo: ModuleType, falling_box_world: World
) -> Iterator[MujocoSim]:
    """
    A started, stepped and headless simulation of a box falling from one metre.
    """
    simulation = gpsr_demo.OncePerCallSyncedMujocoSim(
        world=falling_box_world, headless=True
    )
    simulation.start_stepped_simulation()
    yield simulation
    simulation.stop_simulation()


# %% Syncing once per call


def test_stepping_keeps_the_synchronizers_rate(
    falling_box_simulation: MujocoSim,
) -> None:
    """
    Stepping leaves the rate the synchronizer copies the physics into the world at as it
    was.
    """
    rate_before = 30.0
    falling_box_simulation.synchronizer.sync_rate_hz = rate_before

    falling_box_simulation.step_simulation(timedelta(milliseconds=100))

    assert falling_box_simulation.synchronizer.sync_rate_hz == rate_before


def test_stepping_shorter_than_half_a_physics_step_advances_no_time(
    falling_box_simulation: MujocoSim,
) -> None:
    """
    A duration that rounds to no physics step advances the simulation by none, as
    :meth:`MujocoSim.step_simulation` does.
    """
    step_size = falling_box_simulation.simulator.step_size
    time_before = falling_box_simulation.simulator.current_simulation_time

    falling_box_simulation.step_simulation(timedelta(seconds=step_size / 4))

    assert falling_box_simulation.simulator.current_simulation_time == time_before


def test_the_world_holds_the_physics_after_a_call(
    falling_box_simulation: MujocoSim, falling_box_world: World
) -> None:
    """
    After a call, the world holds where the physics moved the box to.
    """
    falling_box_simulation.step_simulation(timedelta(milliseconds=300))

    simulated_height = falling_box_simulation.simulator.get_body_position(
        body_name="box"
    ).result[2]
    world_height = float(falling_box_world.get_body_by_name("box").global_pose.z)
    assert world_height == pytest.approx(simulated_height)


# %% Setting up the demonstration


def test_demonstration_needs_a_plan(gpsr_demo: ModuleType) -> None:
    """
    A demonstration cannot be set up without the plan it carries out.
    """
    with pytest.raises(TypeError):
        gpsr_demo.GeneratedCommandDemonstration()


def test_demonstration_needs_the_spoken_instruction(gpsr_demo: ModuleType) -> None:
    """
    A demonstration cannot be set up without the instruction its plan was written for.
    """
    with pytest.raises(TypeError):
        gpsr_demo.GeneratedCommandDemonstration(json_plan='{"plans": []}')


# %% Receiving the instruction


@pytest.fixture
def instruction_point_demonstration(gpsr_demo: ModuleType) -> RobotDemonstration:
    """
    The demonstration that hears its instruction at the instruction point, whose plan
    model is never asked.
    """
    return gpsr_demo.InstructionPointDemonstration(
        plan_model=PlanModel(model_path=Path("no_model.gguf")), headless=True
    )


def test_the_robot_asks_for_the_instruction_once_it_is_at_the_instruction_point(
    instruction_point_demonstration: RobotDemonstration, demonstration_world: World
) -> None:
    """
    The robot drives to the person first and then asks what it can help them with.
    """
    [robot] = demonstration_world.get_semantic_annotations_by_type(HSRB)
    context = StatechartContext.with_extensions(
        world=demonstration_world, extensions=[RobotAccess(robot=robot)]
    )

    statechart = instruction_point_demonstration.build_instruction_request(context)

    [request] = statechart.top_level_nodes
    assert isinstance(request, Sequence)
    driving, asking = request.nodes
    assert isinstance(driving, FindPersonAction)
    assert isinstance(asking, TalkingAction)
    assert asking.speaking_text == instruction_point_demonstration.instruction_question


def test_the_robot_listens_only_after_it_has_finished_asking(
    gpsr_demo: ModuleType,
    instruction_point_demonstration: RobotDemonstration,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    The microphone is opened once the question is spoken, so the robot does not take its
    own question for the instruction.
    """
    events = []
    heard = Transcript(text="bring me the milk")

    def hear(recognizer: SpeechRecognizer, *, timeout: float) -> Transcript:
        events.append(timeout)
        return heard

    monkeypatch.setattr(gpsr_demo.time, "sleep", events.append)
    monkeypatch.setattr(gpsr_demo.SpeechRecognizer, "hear_next_utterance", hear)

    instruction = instruction_point_demonstration.receive_instruction()

    assert instruction == heard.text
    assert events == [
        instruction_point_demonstration.question_duration,
        instruction_point_demonstration.listening_timeout,
    ]


# %% Debugging without the drive and the microphone


@pytest.fixture
def debug_demonstration(
    gpsr_demo: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> RobotDemonstration:
    """
    The demonstration the main function sets up to debug a typed command, not run yet.
    """
    run_demonstrations = []
    monkeypatch.setattr(
        gpsr_demo.InstructionPointDemonstration,
        "run",
        lambda demonstration: run_demonstrations.append(demonstration),
    )
    gpsr_demo.main(
        headless=True,
        perceives=False,
        debug=True,
        debug_command="bring me the milk",
    )
    [demonstration] = run_demonstrations
    return demonstration


def test_debugging_receives_the_typed_command(
    debug_demonstration: RobotDemonstration,
) -> None:
    """
    The instruction is the command given to the main function, not a spoken one.
    """
    assert debug_demonstration.receive_instruction() == "bring me the milk"


def test_debugging_starts_the_robot_at_the_instruction_point(
    gpsr_demo: ModuleType, debug_demonstration: RobotDemonstration
) -> None:
    """
    The robot starts at the nearest place in front of the person, facing them.
    """
    world = debug_demonstration.build_simulated_world()

    [robot] = world.get_semantic_annotations_by_type(HSRB)
    person = world.get_semantic_annotation_by_name(gpsr_demo.SceneName.PERSON)
    person_T_robot = world.transform(robot.root.global_pose, person.root)
    expected = HomogeneousTransformationMatrix.from_xyz_rpy(
        x=FindPersonAction.minimum_viewing_distance, yaw=numpy.pi
    ).to_np()
    actual = person_T_robot.to_np()
    assert actual[:2, 3] == pytest.approx(expected[:2, 3], abs=1e-6)
    assert actual[:3, :3] == pytest.approx(expected[:3, :3], abs=1e-6)


@pytest.mark.parametrize("starts_at_instruction_point", [True, False])
def test_the_robot_requests_its_instruction_unless_it_starts_at_the_instruction_point(
    instruction_point_demonstration: RobotDemonstration,
    monkeypatch: pytest.MonkeyPatch,
    starts_at_instruction_point: bool,
) -> None:
    """
    Only a robot that does not start at the instruction point drives there and asks
    before it carries out the command.
    """
    demonstration = instruction_point_demonstration
    demonstration.starts_at_instruction_point = starts_at_instruction_point
    demonstration.written_instruction = "bring me the milk"
    executed = []
    monkeypatch.setattr(
        demonstration,
        "execute_statechart",
        lambda world, build_statechart: executed.append(build_statechart),
    )
    monkeypatch.setattr(
        PlanModel,
        "write_plans",
        lambda model, *, instruction: InstructionPlans(plans=[]),
    )

    demonstration.perform_plan(World())

    assert (demonstration.build_instruction_request in executed) is (
        not starts_at_instruction_point
    )
    assert demonstration.instruction == demonstration.written_instruction


# %% The scene of the demonstration


@pytest.fixture(scope="module")
def demonstration(gpsr_demo: ModuleType) -> RobotDemonstration:
    """
    The demonstration of a command without plans, run without a viewer or perception.
    """
    return gpsr_demo.GeneratedCommandDemonstration(
        json_plan='{"plans": []}', instruction="", headless=True
    )


@pytest.fixture(scope="module")
def demonstration_world(demonstration: RobotDemonstration) -> World:
    """
    The kitchen of the demonstration with the milk, the person and the HSR in it.
    """
    return demonstration.build_simulated_world()


def test_the_scene_is_specified_by_the_kitchen_of_the_demonstration(
    demonstration: RobotDemonstration,
) -> None:
    """
    The scene starts from the kitchen whose measurements place the person.
    """
    assert (
        demonstration.scene_specification().world_source
        is demonstration.kitchen_environment
    )


def test_milk_stands_at_the_front_edge_of_the_counter_top(
    gpsr_demo: ModuleType,
    demonstration_world: World,
) -> None:
    """
    The milk stands on the counter top, flush with the edge nearer to the robot.
    """
    root = demonstration_world.root
    milk_box = (
        demonstration_world.get_body_by_name(gpsr_demo.SceneName.MILK)
        .collision.as_bounding_box_collection_in_frame(root)
        .bounding_box()
    )
    counter_box = (
        demonstration_world.get_body_by_name(gpsr_demo.SceneName.COUNTER_TOP)
        .collision.as_bounding_box_collection_in_frame(root)
        .bounding_box()
    )
    front_edge_y = min(counter_box.min_y, counter_box.max_y, key=abs)
    assert milk_box.min_z == pytest.approx(counter_box.max_z)
    assert front_edge_y in (
        pytest.approx(milk_box.min_y),
        pytest.approx(milk_box.max_y),
    )


def test_person_stands_with_their_back_at_the_distance_from_the_window_sill(
    gpsr_demo: ModuleType, demonstration: RobotDemonstration, demonstration_world: World
) -> None:
    """
    The person's back keeps :attr:`person_distance_to_window` from the window sill.
    """
    human_box = (
        demonstration_world.get_body_by_name(gpsr_demo.SceneName.HUMAN)
        .collision.as_bounding_box_collection_in_frame(demonstration_world.root)
        .bounding_box()
    )
    window_wall = demonstration.kitchen_environment.measurements.window_wall
    assert human_box.max_x == pytest.approx(
        window_wall.sill_front_x - demonstration.person_distance_to_window
    )


def test_the_person_is_a_human_named_as_the_command_names_them(
    gpsr_demo: ModuleType,
    demonstration_world: World,
) -> None:
    """
    The person is a human the command can name with ``"person"``.
    """
    person = demonstration_world.get_semantic_annotation_by_name(
        gpsr_demo.SceneName.PERSON
    )
    assert isinstance(person, Human)


def test_every_name_in_the_scene_is_read_back_without_the_demonstration(
    demonstration_world: World,
) -> None:
    """
    A process that cannot import the demonstration, such as Giskard's, reads back from
    JSON the name of every part and semantic annotation of the scene.
    """
    names = [
        entity.name
        for entity in [
            *demonstration_world.kinematic_structure_entities,
            *demonstration_world.semantic_annotations,
        ]
    ]

    assert [from_json(to_json(name)) for name in names] == names


def test_nobody_stands_in_the_living_room(demonstration_world: World) -> None:
    """
    The only person of the scene stands in the kitchen, none in the living room.
    """
    assert (
        find_objects_in_room(
            object_type=Human, room_type=LivingRoom, world=demonstration_world
        )
        == []
    )


def test_a_person_in_no_named_room_is_the_one_in_the_kitchen(
    gpsr_demo: ModuleType, demonstration_world: World
) -> None:
    """
    A command that names no room still leads to the person in the kitchen.
    """
    person = WorldReferenceResolver(world=demonstration_world).resolve_person(
        gpsr_demo.SceneName.PERSON, None
    )
    assert person is demonstration_world.get_semantic_annotation_by_name(
        gpsr_demo.SceneName.PERSON
    )


def test_asking_a_person_in_the_living_room_finds_nobody(
    demonstration: RobotDemonstration, demonstration_world: World
) -> None:
    """
    A plan that drives to the living room and then finds a person, the way the plan
    model writes it, fails to find anyone there.
    """
    context = StatechartContext.with_extensions(
        world=demonstration_world,
        extensions=demonstration.build_context_extensions(demonstration_world),
    )
    plan = [
        {PayloadKey.ACTION: ActionType.NAVIGATE, PayloadKey.LOCATION: "living room"},
        {PayloadKey.ACTION: ActionType.FIND, PayloadKey.PERSON: "person"},
    ]

    with pytest.raises(NoPersonFound):
        GeneratedCommand.from_json(
            {PayloadKey.PLANS: [plan]}, "ask the person in the living room", context
        )


def test_the_instruction_point_lies_in_front_of_the_person_in_the_kitchen(
    gpsr_demo: ModuleType, demonstration: RobotDemonstration, demonstration_world: World
) -> None:
    """
    The robot returns to the person in the kitchen to receive and report on its
    instructions.
    """
    giver = demonstration_world.get_semantic_annotation_by_name(
        gpsr_demo.SceneName.PERSON
    )

    returning = demonstration.return_to_instruction_giver(world=demonstration_world)

    assert returning.person is giver
    assert isinstance(returning.location, Kitchen)


def test_every_room_holds_an_object(demonstration_world: World) -> None:
    """
    The objects are spread over every room.
    """
    rooms_with_objects = {
        type(find_the_room_of_an_object(graspable))
        for graspable in demonstration_world.get_semantic_annotations_by_type(
            IsPerceivable
        )
    }
    assert rooms_with_objects == {
        type(room)
        for room in demonstration_world.get_semantic_annotations_by_type(Room)
    }


def test_the_cupboard_is_open_and_keeps_its_shelf_layers(
    gpsr_demo: ModuleType, demonstration_world: World
) -> None:
    """
    Neither the scene nor a copy of it holds the cupboard's doors and their handles,
    while the shelf layers behind them stay.
    """
    [kitchen_cupboard, *cupboards] = [
        world.get_semantic_annotation_by_name(gpsr_demo.SceneName.CUPBOARD)
        for world in (
            KitchenEnvironment().create_world(),
            demonstration_world,
            deepcopy(demonstration_world),
        )
    ]
    removed_names = {
        part.root.name
        for door in kitchen_cupboard.doors
        for part in (door, door.handle)
    }
    assert removed_names
    for cupboard in cupboards:
        assert cupboard.doors == []
        assert removed_names.isdisjoint(body.name for body in cupboard._world.bodies)
        assert removed_names.isdisjoint(
            annotation.root.name
            for annotation in cupboard._world.get_semantic_annotations_by_type(
                (Door, Handle)
            )
        )
        assert [layer.name for layer in cupboard.get_objects_of_type(ShelfLayer)] == [
            layer.name for layer in kitchen_cupboard.get_objects_of_type(ShelfLayer)
        ]


def test_objects_are_perceivable_and_stand_on_their_surfaces(
    demonstration: RobotDemonstration, demonstration_world: World
) -> None:
    """
    Every placed object is of a perceivable kind and stands within its surface.
    """
    root = demonstration_world.root
    assert demonstration.placed_objects
    for placed_object in demonstration.placed_objects:
        annotation = demonstration_world.get_semantic_annotation_by_name(
            placed_object.object_name
        )
        assert type(annotation) is placed_object.annotation_type
        assert isinstance(annotation, IsPerceivable)
        object_box, surface_box = (
            body.collision.as_bounding_box_collection_in_frame(root).bounding_box()
            for body in (
                annotation.root,
                demonstration_world.get_body_by_name(placed_object.surface_name),
            )
        )
        assert object_box.min_z == pytest.approx(surface_box.max_z)
        assert surface_box.min_x <= object_box.min_x
        assert object_box.max_x <= surface_box.max_x
        assert surface_box.min_y <= object_box.min_y
        assert object_box.max_y <= surface_box.max_y


def test_objects_stay_where_they_are_in_the_simulation(
    demonstration: RobotDemonstration,
) -> None:
    """
    The scene can be simulated, and no placed object slides or falls off its surface.
    """
    world = demonstration.build_simulated_world()
    poses = {
        placed_object.object_name: world.get_body_by_name(
            placed_object.object_name
        ).global_pose
        for placed_object in demonstration.placed_objects
    }
    positions_before = {
        name: (float(pose.x), float(pose.y), float(pose.z))
        for name, pose in poses.items()
    }
    simulation = demonstration.build_simulation(world)
    simulation.start_stepped_simulation()
    simulation.step_simulation(timedelta(seconds=1))
    simulation.stop_simulation()

    for name, position_before in positions_before.items():
        pose = world.get_body_by_name(name).global_pose
        assert (float(pose.x), float(pose.y), float(pose.z)) == pytest.approx(
            position_before, abs=0.03
        )


def test_the_simulation_uses_the_fast_implicit_integrator_and_a_sparse_jacobian(
    demonstration: RobotDemonstration, falling_box_world: World
) -> None:
    """
    The demonstration steps its physics with the solver options that are fast for a
    scene of many joints and contacts.
    """
    simulation = demonstration.build_simulation(falling_box_world)
    options = simulation.simulator._mj_model.opt
    assert options.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    assert options.jacobian == mujoco.mjtJacobian.mjJAC_SPARSE


def test_robot_keeps_clear_of_objects_it_does_not_grip(
    gpsr_demo: ModuleType, demonstration_world: World
) -> None:
    """
    No object is exempt from collision avoidance by its name: until the robot grips the
    milk, it keeps clear of it like of the counter top.
    """
    collision_manager = demonstration_world.collision_manager
    collision_manager.update_collision_matrix()
    bodies_kept_clear_of_milk, bodies_kept_clear_of_counter_top = (
        {
            checked_body
            for check in collision_manager.collision_matrix.collision_checks
            if body in check.bodies()
            for checked_body in check.bodies()
            if checked_body is not body
        }
        for body in (
            demonstration_world.get_body_by_name(gpsr_demo.SceneName.MILK),
            demonstration_world.get_body_by_name(gpsr_demo.SceneName.COUNTER_TOP),
        )
    )
    assert bodies_kept_clear_of_counter_top
    assert bodies_kept_clear_of_milk == bodies_kept_clear_of_counter_top


def test_robot_may_touch_whatever_object_it_grips(demonstration_world: World) -> None:
    """
    The demonstration lets the robot touch the objects it grips, whichever they are.
    """
    [robot] = demonstration_world.get_semantic_annotations_by_type(HSRB)
    assert (
        AllowCollisionWithGrippedObjects(robot=robot)
        in demonstration_world.collision_manager.ignore_collision_rules
    )


def test_context_without_perception_gives_the_plan_its_robot(
    demonstration: RobotDemonstration, demonstration_world: World
) -> None:
    """
    Without perception, the plan's context only gives access to the robot.
    """
    [robot] = demonstration_world.get_semantic_annotations_by_type(HSRB)
    [extension] = demonstration.build_context_extensions(demonstration_world)
    assert isinstance(extension, RobotAccess)
    assert extension.robot is robot


# %% Finding the person in the scene


@pytest.fixture
def fresh_demonstration_world(demonstration: RobotDemonstration) -> World:
    """
    A kitchen of the demonstration of its own, which a test may change.
    """
    return demonstration.build_simulated_world()


@pytest.fixture
def finding_the_person(
    gpsr_demo: ModuleType, fresh_demonstration_world: World
) -> FindPersonAction:
    """
    A search for the person of the demonstration by its HSR.
    """
    return FindPersonAction(
        person=fresh_demonstration_world.get_semantic_annotation_by_name(
            gpsr_demo.SceneName.PERSON
        ),
        obstacle_clearance=0.0,
    )


def viewing_pose_the_robot_stands_at(
    finding: FindPersonAction, robot: AbstractRobot
) -> int:
    """
    :param finding: A finding the robot has carried out.
    :param robot: The robot.
    :return: The index in :meth:`FindPersonAction.viewing_poses` of the pose the robot
        stands at.
    """
    world = robot._world
    robot_position = robot.root.global_pose.position.to_np()[:2]
    distances = [
        numpy.linalg.norm(
            world.transform(viewing_pose.pose, world.root).position.to_np()[:2]
            - robot_position
        )
        for viewing_pose in finding.viewing_poses()
    ]
    nearest = int(numpy.argmin(distances))
    assert distances[nearest] < finding.viewing_distance_step / 2
    return nearest


def test_the_hsr_stands_at_the_minimum_viewing_distance_in_front_of_the_person(
    fresh_demonstration_world: World, finding_the_person: FindPersonAction
) -> None:
    """
    With nothing in the way, the HSR stands :attr:`minimum_viewing_distance` in front of
    the person in the kitchen.
    """
    [robot] = fresh_demonstration_world.get_semantic_annotations_by_type(HSRB)

    run_plan(finding_the_person, robot_extensions(robot))

    assert viewing_pose_the_robot_stands_at(finding_the_person, robot) == 0


def place_obstacle_in_front_of(
    *, person: Human, distance: float, depth: float, world: World
) -> None:
    """
    Put a box 10 cm wide and 30 cm high into `world`, centred `distance` in front of
    `person`.

    :param person: The person the box stands in front of.
    :param distance: How far in front of the person the centre of the box stands, in m.
    :param depth: How far the box reaches along the person's line of sight, in m.
    :param world: The world to put the box into.
    """
    obstacle = Body(
        name=PrefixedName("obstacle"),
        collision=ShapeCollection([Box(scale=Scale(depth, 0.1, 0.3))]),
    )
    with world.modify_world():
        world.add_connection(
            FixedConnection(
                parent=world.root,
                child=obstacle,
                parent_T_connection_expression=world.transform(
                    HomogeneousTransformationMatrix.from_xyz_rpy(
                        x=distance, reference_frame=person.root
                    ),
                    world.root,
                ),
            )
        )


def test_the_hsr_stands_farther_away_when_the_nearest_spot_is_blocked(
    fresh_demonstration_world: World, finding_the_person: FindPersonAction
) -> None:
    """
    A small object on the spot at the minimum viewing distance makes the HSR stand at a
    farther one of the viewing poses in front of the person in the kitchen.
    """
    [robot] = fresh_demonstration_world.get_semantic_annotations_by_type(HSRB)
    place_obstacle_in_front_of(
        person=finding_the_person.person,
        distance=finding_the_person.minimum_viewing_distance,
        depth=0.1,
        world=fresh_demonstration_world,
    )

    run_plan(finding_the_person, robot_extensions(robot))

    assert viewing_pose_the_robot_stands_at(finding_the_person, robot) > 0


def test_finding_the_person_fails_when_every_spot_in_front_of_them_is_blocked(
    fresh_demonstration_world: World, finding_the_person: FindPersonAction
) -> None:
    """
    An object covering every viewing distance in front of the person makes finding them
    fail, naming the finding that found no spot.
    """
    [robot] = fresh_demonstration_world.get_semantic_annotations_by_type(HSRB)
    place_obstacle_in_front_of(
        person=finding_the_person.person,
        distance=(
            finding_the_person.minimum_viewing_distance
            + finding_the_person.maximum_viewing_distance
        )
        / 2,
        depth=finding_the_person.maximum_viewing_distance
        - finding_the_person.minimum_viewing_distance,
        world=fresh_demonstration_world,
    )

    with pytest.raises(NoFreeSpotInFrontOfPerson) as raised:
        run_plan(finding_the_person, robot_extensions(robot))

    assert raised.value.finding is finding_the_person


# %% Perceiving on the real robot


@dataclass
class RecordingAnalysisEngine(AnalysisEngineProcess):
    """
    An analysis engine that records being started and stopped instead of running
    RoboKudo.
    """

    analysis_engine: str = "human_detection"
    """
    The pipeline RoboKudo would run.
    """

    starts: int = 0
    """
    How often the engine was started.
    """

    stops: int = 0
    """
    How often the engine was stopped.
    """

    def start(self, timeout: timedelta = timedelta(minutes=2)) -> None:
        self.starts += 1

    def stop(self) -> None:
        self.stops += 1


@pytest.fixture
def analysis_engine() -> RecordingAnalysisEngine:
    """
    A recording analysis engine, neither started nor stopped yet.
    """
    return RecordingAnalysisEngine()


@pytest.fixture
def real_robot_demonstration(
    gpsr_demo: ModuleType, analysis_engine: RecordingAnalysisEngine
) -> RobotDemonstration:
    """
    The demonstration of a command without plans on the real robot, with perception.
    """
    return gpsr_demo.GeneratedCommandDemonstration(
        json_plan='{"plans": []}',
        instruction="",
        executor_type=RealRobotPlanExecutor,
        analysis_engine=analysis_engine,
    )


def test_real_robot_run_starts_the_analysis_engine_on_the_real_camera(
    real_robot_demonstration: RobotDemonstration,
    analysis_engine: RecordingAnalysisEngine,
    demonstration_world: World,
) -> None:
    """
    Without a simulation, the analysis engine is started on its own, to look through the
    real head camera.
    """
    real_robot_demonstration.start_simulation(demonstration_world)

    assert analysis_engine.starts == 1
    assert real_robot_demonstration.started_perception is analysis_engine


def test_real_robot_context_lets_the_plan_detect_people_without_capturing_frames(
    real_robot_demonstration: RobotDemonstration,
    analysis_engine: RecordingAnalysisEngine,
    demonstration_world: World,
) -> None:
    """
    On the real robot the plan's context gives access to the robot and to detecting
    people, and captures no simulated camera frame.
    """
    real_robot_demonstration.start_simulation(demonstration_world)

    [robot_access, person_detection, plan_rewriting] = (
        real_robot_demonstration.build_context_extensions(demonstration_world)
    )

    assert isinstance(robot_access, RobotAccess)
    assert isinstance(person_detection, PersonDetection)
    assert person_detection.query is real_robot_demonstration.query
    assert isinstance(plan_rewriting, PlanRewriting)


def test_perceiving_lets_the_plan_detect_what_it_searches_for_with_robokudo(
    real_robot_demonstration: RobotDemonstration, demonstration_world: World
) -> None:
    """
    With perception, every detection of the plan, such as those of a search for an
    object, asks RoboKudo instead of the world model.
    """
    [plan_rewriting] = [
        extension
        for extension in real_robot_demonstration.build_context_extensions(
            demonstration_world
        )
        if isinstance(extension, PlanRewriting)
    ]

    assert [
        type(transformation) for transformation in plan_rewriting.transformations
    ] == [DetectWithRoboKudo]


def test_perceiving_starts_the_engine_that_detects_humans_and_objects(
    gpsr_demo: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    One RoboKudo answers the plan, so the demonstration starts the engine that detects
    both the persons the plan finds and the objects it searches for.
    """
    run_demonstrations = []
    monkeypatch.setattr(
        gpsr_demo.InstructionPointDemonstration,
        "run",
        lambda demonstration: run_demonstrations.append(demonstration),
    )

    gpsr_demo.main(uses_real_robot=True, perceives=True, instruction="")

    [demonstration] = run_demonstrations
    assert (
        demonstration.analysis_engine.analysis_engine
        == AnalysisEngineModule.HUMAN_AND_OBJECT_DETECTION
    )


def test_tearing_down_a_real_robot_run_stops_the_analysis_engine(
    real_robot_demonstration: RobotDemonstration,
    analysis_engine: RecordingAnalysisEngine,
    demonstration_world: World,
) -> None:
    """
    Tearing down stops the analysis engine the run started, once.
    """
    real_robot_demonstration.start_simulation(demonstration_world)

    real_robot_demonstration.tear_down()

    assert analysis_engine.stops == 1
    assert real_robot_demonstration.started_perception is None


def test_tearing_down_before_perception_started_stops_nothing(
    real_robot_demonstration: RobotDemonstration,
    analysis_engine: RecordingAnalysisEngine,
) -> None:
    """
    A run that failed before its perception started has no analysis engine to stop.
    """
    real_robot_demonstration.tear_down()

    assert analysis_engine.stops == 0


# %% Perceiving in simulation


@pytest.fixture
def simulated_demonstration(
    gpsr_demo: ModuleType, analysis_engine: RecordingAnalysisEngine
) -> RobotDemonstration:
    """
    The demonstration of a command without plans in MuJoCo, with perception.
    """
    return gpsr_demo.GeneratedCommandDemonstration(
        json_plan='{"plans": []}',
        instruction="",
        analysis_engine=analysis_engine,
    )


def test_simulated_run_perceives_through_the_simulated_head_camera(
    simulated_demonstration: RobotDemonstration,
    analysis_engine: RecordingAnalysisEngine,
) -> None:
    """
    In a physically simulated run, the analysis engine runs inside the simulated
    perception of the demonstration, which starts and stops it.
    """
    assert isinstance(
        simulated_demonstration.simulated_perception, RoboKudoSimulatedPerception
    )
    assert (
        simulated_demonstration.simulated_perception.analysis_engine is analysis_engine
    )


def test_capturing_frames_survives_rebinding_to_a_world_copy(
    simulated_demonstration: RobotDemonstration, demonstration_world: World
) -> None:
    """
    A statement trial rebinds the context extensions to a copy of the world; the frame
    capture of the copy captures through the same simulated perception.
    """
    perception = simulated_demonstration.simulated_perception
    capture = CameraFrameCapture(capture_frame=perception.capture_frame)

    rebound = demonstration_world.rebind_world_entities(capture)

    assert rebound.capture_frame.__self__ is perception
