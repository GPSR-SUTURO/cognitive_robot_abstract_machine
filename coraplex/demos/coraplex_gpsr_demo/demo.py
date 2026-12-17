"""
The HSR carries out the instructions of an operator in a kitchen; see the README for how
to run it.
"""

from __future__ import annotations

# %% import
import logging
from contextlib import closing
from dataclasses import dataclass, field, replace
from datetime import timedelta
from pathlib import Path

import coraplex
import numpy
from coraplex.demonstrations import RobotDemonstration
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import (
    DriveFacingTheWayToTheGoal,
    KinematicallySimulatedPlanExecutor,
    PlanExecutor,
)
from coraplex.plans.plan_transformation import PlanRewriting, PlanTransformation
from coraplex.robot_plans.plan_transformations import (
    GetReadyToDriveToPickUp,
    LiftHandAboveSupportBeforePickUp,
)
from cramph.composites import Sequence
from cramph.context import ContextExtension, StatechartContext
from cramph.executor import Pacer, SimulationPacer
from cramph.statechart import Statechart
from coraplex.robot_plans.task_definitions import Command
from coraplex.robot_plans.transformation_by_room import RoomVisitPlanner
from cramspeech.inference.plan_model import PlanModel
from cramspeech.planning_core.conversation import InstructionPlanner
from cramspeech.planning_core.exceptions import PlanLanguageError
from cramspeech.planning_core.plan_language import (
    NavigateToPersonStep,
    PersonName,
    PlanStep,
    SayStep,
    SayToken,
)
from cramspeech.speech_recognizer import SpeechRecognizer
from huggingface_hub import hf_hub_download
from krrood.patterns.called_positionally import called_positionally
from krrood.patterns.path_enumeration import PathEnumeration
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix,
)
from semantic_digital_twin.adapters.package_resolver import SearchPathFileResolver
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionBetweenGroups,
)
from semantic_digital_twin.predefined_maps.kitchen_environment import KitchenEnvironment
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.semantic_annotations.mixins import (
    IsGraspable,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bowl,
    Cereal,
    Cup,
    Floor,
    Human,
    Milk,
)
from semantic_digital_twin.specifications.connections import (
    Connection6DoFSpecification,
)
from semantic_digital_twin.specifications.semantic_annotations import (
    SemanticAnnotationWithRootSpecification,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.world_entity import SemanticAnnotation
from step_mapper import NamedWorld, StayInRoom, StepMapper
from typing_extensions import Iterable

logger = logging.getLogger(__name__)


# %% the scene


class SceneFile(PathEnumeration):
    """
    The meshes of the objects and the model of the operator.
    """

    OBJECTS = Path(coraplex.__file__).parents[2] / "resources" / "objects"
    """
    The directory of the models.
    """

    BOWL = OBJECTS / "bowl.stl"
    """
    A bowl.
    """

    CEREAL = OBJECTS / "cereal_box.glb"
    """
    A box of corn flakes.
    """

    CUP = OBJECTS / "jeroen_cup.stl"
    """
    A cup.
    """

    MILK = OBJECTS / "milk_carton.glb"
    """
    A milk carton.
    """

    SPOON = OBJECTS / "spoon.stl"
    """
    A spoon.
    """

    HUMAN = OBJECTS / "human" / "human.urdf"
    """
    The rigid human, whose meshes lie beside it.
    """

    def object_specification(
        self,
        *,
        annotation_type: type[SemanticAnnotation],
        origin: HomogeneousTransformationMatrix | None = None,
    ) -> SemanticAnnotationWithRootSpecification:
        """
        :param origin: Where the mesh lies in the frame of the object, whose origin has
            to be in the middle of the object, since RoboKudo reports the middle.
        :return: The specification of a loose object of the kind with this mesh, named
            after the member.
        """
        name = self._name_.lower()
        return annotation_type.get_annotation_specification(
            name=name,
            root_specification=BodySpecification.mesh(
                name,
                str(self),
                origin=origin,
                connection_specification=Connection6DoFSpecification(),
            ),
        )


# %% driving in simulation
@dataclass(kw_only=True)
class DrivingPlanExecutor(KinematicallySimulatedPlanExecutor):
    """
    Performs plans in a simulation without physics in which the base drives to its goals
    instead of jumping there, at the speed limits of the robot in real time.
    """

    plan_adaptations: list[PlanTransformation] = field(
        default_factory=lambda: [DriveFacingTheWayToTheGoal()]
    )
    """
    Lets the base turn towards each goal before it drives there.
    """

    pacer: Pacer = field(default_factory=SimulationPacer)
    """
    Lets a simulated second take a second.
    """


# %% the demonstration


@dataclass(kw_only=True)
class GpsrDemonstration(RobotDemonstration):
    """
    The HSR carries out the instructions of an operator.
    """

    plan_model: InstructionPlanner
    """
    Writes the plan for an instruction.
    """

    robot_start: HomogeneousTransformationMatrix = field(
        default_factory=HomogeneousTransformationMatrix.from_xyz_rpy
    )
    """
    Where the HSR starts: in the kitchen, away from the operator.
    """

    operator_pose: HomogeneousTransformationMatrix = field(
        default_factory=lambda: HomogeneousTransformationMatrix.from_xyz_rpy(
            x=4.63, y=-1.135, yaw=numpy.pi
        )
    )
    """
    Where the operator stands, with the x axis pointing where they look.
    """

    objects: dict[str, list[SemanticAnnotationWithRootSpecification]] = field(
        default_factory=lambda: {
            "desk": [
                SceneFile.CUP.object_specification(
                    annotation_type=Cup,
                    origin=HomogeneousTransformationMatrix.from_xyz_rpy(z=-0.08),
                )
            ],
            "cooking_table": [
                SceneFile.BOWL.object_specification(annotation_type=Bowl),
                SceneFile.MILK.object_specification(annotation_type=Milk),
                SceneFile.CEREAL.object_specification(annotation_type=Cereal),
            ],
        }
    )
    """
    The objects in the scene, by the name of the surface they are spread along.
    """

    written_instructions: Iterable[str] | None = None
    """
    What the operator asks for, None to listen with the recognizer instead.
    """

    recognizer: SpeechRecognizer | None = None
    """
    Hears the operator when there are no :attr:`written_instructions`.
    """

    mapper_type: type[StepMapper] = StepMapper
    """
    Turns the steps of the plans into actions.
    """

    question: str = "What can I do for you?"
    """
    What the robot asks the operator before it listens.
    """

    listening_timeout: float = 60.0
    """
    Seconds of silence after the question until the demonstration ends.
    """

    pause_after_instructions: float = 5.0
    """
    Seconds of silence after an instruction until the robot stops waiting for another
    one and starts.
    """

    collision_avoidance: bool = True
    """
    Whether the motions of the robot keep clear of the furniture.
    """

    executor_type: type[PlanExecutor] = DrivingPlanExecutor
    """
    Performs the plans, which decides whether the robot is simulated.
    """

    used_robot: type[AbstractRobot] = HSRB
    """
    The robot of the demonstration.
    """

    ros_node_name: str = "gpsr_demo"
    """
    The name of the ROS node of this demonstration.
    """

    simulation_time_per_action: timedelta | None = timedelta(seconds=120)
    """
    Long enough for a drive from one end of the kitchen to the other, which is a single
    action.
    """

    # %% scene

    def scene_specification(self) -> WorldSpecification:
        return WorldSpecification(world_source=KitchenEnvironment())

    def robot_specification(self) -> RobotSpecification:
        return RobotSpecification(
            semantic_annotation_type=self.used_robot,
            odometry_T_robot_start=self.robot_start,
        )

    @called_positionally
    def is_scene_populated(self, world: World) -> bool:
        return bool(world.get_semantic_annotations_by_type(Human))

    @called_positionally
    def populate_scene(self, world: World) -> None:
        """
        Spread the objects of each surface evenly along its longer side and add the
        operator.

        :param world: The world to add the objects and the operator to.
        """
        for surface_name, specifications in self.objects.items():
            surface_box = (
                world.get_body_by_name(surface_name)
                .collision.as_bounding_box_collection_in_frame(world.root)
                .bounding_box()
            )
            middle = surface_box.center
            length_x, length_y = surface_box.scale.x, surface_box.scale.y
            for number, specification in enumerate(specifications, start=1):
                placed = specification.spawn(world)
                object_box = placed.root.collision.as_bounding_box_collection_in_frame(
                    placed.root
                ).bounding_box()
                offset = number / (len(specifications) + 1) - 0.5
                placed.root.parent_connection.origin = (
                    HomogeneousTransformationMatrix.from_xyz_rpy(
                        x=middle.x + (offset * length_x if length_x > length_y else 0),
                        y=middle.y + (offset * length_y if length_x <= length_y else 0),
                        z=surface_box.max_z - object_box.min_z,
                        reference_frame=world.root,
                    )
                )
        operator_world = URDFParser.from_file(
            str(SceneFile.HUMAN),
            path_resolver=SearchPathFileResolver(
                root_directories=[str(SceneFile.HUMAN.parent)]
            ),
        ).create_world()
        operator_root = operator_world.root
        world.merge_world(
            operator_world,
            root_connection=FixedConnection(
                parent=world.root,
                child=operator_root,
                parent_T_connection_expression=self.operator_pose,
            ),
        )
        with world.modify_world():
            world.add_semantic_annotation(Human(root=operator_root))

    @called_positionally
    def build_context_extensions(self, world: World) -> list[ContextExtension]:
        [robot] = world.get_semantic_annotations_by_type(self.used_robot)
        return [
            RobotAccess(robot=robot),
            PlanRewriting(
                transformations=[
                    GetReadyToDriveToPickUp(),
                    LiftHandAboveSupportBeforePickUp(),
                ]
            ),
        ]

    def acquire_world(self) -> World:
        """
        Differs from :meth:`RobotDemonstration.acquire_world` in letting the robot be
        close to the floors it stands on, and its wrists to the objects its hands grasp.
        """
        world = super().acquire_world()
        [robot] = world.get_semantic_annotations_by_type(self.used_robot)
        with world.modify_world():
            world.collision_manager.add_ignore_collision_rule(
                AllowCollisionBetweenGroups(
                    body_group_a=robot.bodies_with_collision,
                    body_group_b=[
                        floor.root
                        for floor in world.get_semantic_annotations_by_type(Floor)
                    ],
                )
            )
            world.collision_manager.add_ignore_collision_rule(
                AllowCollisionBetweenGroups(
                    body_group_a=[
                        arm.end_effector.root.parent_connection.parent
                        for arm in robot.all_arms
                    ],
                    body_group_b=[
                        graspable.root
                        for graspable in world.get_semantic_annotations_by_type(
                            IsGraspable
                        )
                    ],
                )
            )
        return world

    # %% instructions

    @called_positionally
    def build_statechart(self, context: StatechartContext) -> Statechart:
        """
        :return: An empty statechart, since each step of a plan gets a statechart of its
            own in :meth:`perform_step`.
        """
        return Statechart(context=context)

    @called_positionally
    def perform_plan(self, world: World) -> None:
        """
        Drive to the operator and carry out what they ask for, by voice again and again
        until they say nothing more.
        """
        self.drive_to_operator(world=world)
        if self.recognizer is None:
            self.perform_instructions(
                instructions=self.written_instructions, world=world
            )
            return
        while instructions := self.hear_instructions(world=world):
            self.perform_instructions(instructions=instructions, world=world)
            self.drive_to_operator(world=world)

    def drive_to_operator(self, *, world: World) -> None:
        """
        Drive to the front of the operator, from wherever the robot is.
        """
        self.perform_step(
            step=NavigateToPersonStep(person=PersonName.OPERATOR),
            mapper=self.create_mapper(world=world),
            world=world,
        )

    def create_mapper(self, *, world: World) -> StepMapper:
        """:return: The mapper of steps to actions for the world as it is now."""
        [robot] = world.get_semantic_annotations_by_type(self.used_robot)
        [operator] = world.get_semantic_annotations_by_type(Human)
        named_world = NamedWorld.from_world(
            world=world, world_identifier=self.ros_node_name
        )
        return self.mapper_type(
            named_world=named_world,
            robot=robot,
            operator=operator,
            location_identifier=named_world.snapshot.robot_location,
        )

    def hear_instructions(self, *, world: World) -> list[str]:
        """
        Ask the operator what to do and listen until they pause after their last
        instruction. The microphone is closed while the robot speaks and acts.

        :return: The instructions in spoken order, none if the operator said nothing.
        """
        mapper = self.create_mapper(world=world)
        self.recognizer.transcriber.hotwords = mapper.named_world.vocabulary
        self.perform_step(step=SayStep(text=self.question), mapper=mapper, world=world)
        silence = 0.0
        while silence < self.listening_timeout:
            with closing(
                self.recognizer.hear_utterances_until_quiet(
                    timeout=self.pause_after_instructions
                )
            ) as transcripts:
                instructions = [heard.text for heard in transcripts if heard.text]
            if instructions:
                return instructions
            silence += self.pause_after_instructions
        return []

    def perform_instructions(
        self, *, instructions: Iterable[str], world: World
    ) -> None:
        """
        Carry out the instructions together, in as few room visits as possible.

        .. warning:: The order of the rooms does not consider that the robot can hold
            only one object at a time.
        """
        commands = [
            command
            for instruction in instructions
            for command in self.plan_commands(instruction=instruction, world=world)
        ]
        if not commands:
            return
        for room_visit in RoomVisitPlanner().transform_plan_by_rooms(commands):
            logger.info("Room visit: %s", room_visit.room.__name__)
            for stay in room_visit.steps:
                self.perform_stay(stay=stay, world=world)

    def plan_commands(self, *, instruction: str, world: World) -> list[Command]:
        """
        Have the plan model plan the instruction in the world as it is now, and tell the
        operator if the robot cannot carry out a command.

        :return: The commands the robot can carry out, split into stays in rooms.
        """
        logger.info("Instruction: %s", instruction)
        mapper = self.create_mapper(world=world)
        conversation = self.plan_model.plan_instruction(
            instruction=instruction, snapshot=mapper.named_world.snapshot
        )
        if isinstance(conversation, PlanLanguageError):
            logger.warning("The plan model wrote no plan: %s", conversation)
            self.refuse(reason=SayToken.CANNOT_DO, mapper=mapper, world=world)
            return []
        plan = conversation.plan_turn.plan
        logger.info("Plan:\n%s", plan.to_python_text())
        commands = []
        for command in plan.commands:
            unsupported_steps = mapper.find_unsupported_steps(command=command)
            if unsupported_steps:
                logger.warning(
                    "No action for: %s",
                    ", ".join(step.render_call() for step in unsupported_steps),
                )
                self.refuse(reason=SayToken.CANNOT_DO, mapper=mapper, world=world)
                continue
            commands.append(
                mapper.split_by_room(command=command, instruction=instruction)
            )
            mapper = replace(
                mapper,
                location_identifier=mapper.find_locations(command=command)[-1],
            )
        return commands

    def perform_stay(self, *, stay: StayInRoom, world: World) -> None:
        """
        Carry out the steps of the stay.

        If a step cannot be carried out the robot tells the operator and leaves out the
        rest of the command.
        """
        mapper = stay.mapper
        for step in stay.plan_steps:
            if mapper.gave_up:
                return
            mapper.named_world = NamedWorld.from_world(
                world=world, world_identifier=self.ros_node_name
            )
            refusal = mapper.find_refusal(step=step)
            if refusal is None and not self.perform_step(
                step=step, mapper=mapper, world=world
            ):
                refusal = SayToken.CANNOT_DO
            if refusal is not None:
                logger.warning("Gave up at: %s", step.render_call())
                mapper.gave_up = True
                self.refuse(reason=refusal, mapper=mapper, world=world)

    def refuse(self, *, reason: SayToken, mapper: StepMapper, world: World) -> None:
        """
        Tell the operator what the robot cannot do, where it is.
        """
        self.perform_step(step=SayStep(text=reason), mapper=mapper, world=world)

    def perform_step(self, *, step: PlanStep, mapper: StepMapper, world: World) -> bool:
        """
        Carry out one step in a statechart of its own, made for the world as it is now.

        :return: Whether the step succeeded.
        """
        logger.info("Step: %s", step.render_call())

        executor = self.create_executor(world)
        statechart = Statechart(context=executor.context)
        statechart.add_node(
            node=Sequence(
                nodes=mapper.create_actions(step=step, context=executor.context)
            )
        )
        executor.compile(statechart=statechart)
        outcome = executor.attempt()
        executor.close()
        if not outcome.succeeded:
            logger.warning("The step failed: %s", outcome.failure)
        return outcome.succeeded


# %% running it
def load_plan_model(*, model_path: Path | None) -> PlanModel:
    """
    :param model_path: The GGUF file of the model, None to download it.
    :return: The model that writes the plans.
    """
    return PlanModel(
        model_path=model_path
        or Path(
            hf_hub_download(
                repo_id="wijan/better-plan-v2", filename="plan_model_q4_k_m.gguf"
            )
        )
    )


def main(
    instructions: Iterable[str] | None = None,
    plan_model_path: Path | None = None,
) -> World:
    """
    Run the demonstration in simulation.

    :param instructions: What the operator asks for, None to hear it from the
        microphone.
    :param plan_model_path: The GGUF file of the plan model, None to download it.
    :return: The world the instructions were carried out in.
    """
    logging.getLogger().setLevel(logging.INFO)
    return GpsrDemonstration(
        plan_model=load_plan_model(model_path=plan_model_path),
        written_instructions=instructions,
        recognizer=SpeechRecognizer() if instructions is None else None,
    ).run()


if __name__ == "__main__":
    main()
