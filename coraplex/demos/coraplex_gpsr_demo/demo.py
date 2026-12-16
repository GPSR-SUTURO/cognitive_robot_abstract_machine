"""
The HSR takes instructions from an operator and carries them out in a home: the plan
model writes a plan for each instruction, and every step of it is turned into actions
when the robot gets to it.

Run it from this folder::

    python demo.py --scene kitchen --instruction "Bring me the milk."
    python demo.py --scene house-1 --plan-only   # type instructions, only see the plans
"""

from __future__ import annotations

# %% import
import logging
from argparse import ArgumentParser, BooleanOptionalAction
from dataclasses import dataclass, field
from pathlib import Path

from coraplex.demonstrations import RobotDemonstration
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.plan_transformation import PlanRewriting
from coraplex.robot_plans.plan_transformations import (
    GetReadyToDriveToPickUp,
    LiftHandAboveSupportBeforePickUp,
)
from cramph.composites import Sequence
from cramph.context import ContextExtension, StatechartContext
from cramph.statechart import Statechart
from cramspeech.inference.plan_model import PlanModel
from cramspeech.inference.world_reader import WorldGraphReader
from cramspeech.piper import Speaker
from cramspeech.planning_core.conversation import InstructionPlanner
from cramspeech.planning_core.exceptions import PlanLanguageError
from cramspeech.planning_core.plan_language import (
    CommandPlan,
    InstructionPlan,
    NavigateToPersonStep,
    PersonName,
    PlanStep,
    SayStep,
    SayToken,
)
from cramspeech.speech_recognizer import SpeechRecognizer
from krrood.patterns.called_positionally import called_positionally
from krrood_spatial_math.spatial_types import Pose2D
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionBetweenGroups,
)
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.semantic_annotations.semantic_annotations import Floor, Human
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World
from typing_extensions import Iterable, Iterator

from scenes import GpsrScene, SceneName
from step_mapping import NamedWorld, StepMapper

logger = logging.getLogger(__name__)


# %% instructions
def read_typed_instructions() -> Iterator[str]:
    """
    :return: What the operator types, one instruction per line, until an empty line.
    """
    while instruction := input("Instruction: ").strip():
        yield instruction


def hear_instructions(*, recognizer: SpeechRecognizer, timeout: float) -> Iterator[str]:
    """
    :param recognizer: Hears the operator.
    :param timeout: How long to wait for each instruction, in seconds.
    :return: What the operator says, one instruction per utterance.
    :raises NothingHeard: When the operator stays silent.
    """
    while True:
        yield recognizer.hear_next_utterance(timeout=timeout).text


# %% demonstration
@dataclass(kw_only=True)
class GpsrDemonstration(RobotDemonstration):
    """
    The HSR carries out the instructions of an operator in one of the scenes, as plans
    of the plan model, and says what it cannot do.
    """

    scene: GpsrScene
    """
    The home the robot is in.
    """

    collision_avoidance: bool = True
    """
    Whether the motions of the robot keep clear of the furniture.
    """

    plan_model: InstructionPlanner
    """
    Writes the plan for an instruction.
    """

    instructions: Iterable[str]
    """
    What the operator asks for, each read once the robot is done with the one before.
    """

    only_plans: bool = False
    """
    Whether the robot only says what it would do, instead of doing it.
    """

    speaker: Speaker | None = None
    """
    Speaks the sentences of the robot, None to only log them.
    """

    used_robot: type[AbstractRobot] = HSRB
    """
    The robot of the demonstration.
    """

    ros_node_name: str = "gpsr_demo"
    """
    The name of the ROS node of this demonstration.
    """

    spoken_sentences: list[str] = field(init=False, default_factory=list)
    """
    Everything the robot said so far.
    """

    plans: list[InstructionPlan | PlanLanguageError] = field(
        init=False, default_factory=list
    )
    """
    What the plan model wrote for each instruction so far.
    """

    completed_steps: list[PlanStep] = field(init=False, default_factory=list)
    """
    Every step of a plan the robot carried out so far.
    """

    # %% scene

    def scene_specification(self) -> WorldSpecification:
        return WorldSpecification(world_source=self.scene.world_source)

    def robot_specification(self) -> RobotSpecification:
        return RobotSpecification(
            semantic_annotation_type=self.used_robot,
            odometry_T_robot_start=self.scene.robot_start,
        )

    @called_positionally
    def is_scene_populated(self, world: World) -> bool:
        return bool(world.get_semantic_annotations_by_type(Human))

    @called_positionally
    def populate_scene(self, world: World) -> None:
        """
        Differs from :meth:`RobotDemonstration.populate_scene` in adding the loose
        objects of :attr:`scene` and the operator.

        :param world: The world to add them to.
        """
        self.scene.populate(world=world)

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
        Carry out :attr:`instructions` one after the other.

        :param world: The world the robot is in.
        """
        for instruction in self.instructions:
            self.perform_instruction(instruction=instruction, world=world)

    def perform_instruction(self, *, instruction: str, world: World) -> None:
        """
        Have the plan model plan the instruction in the world as it is now, and carry
        out each of its commands.

        :param instruction: What the operator said.
        :param world: The world the robot is in.
        """
        logger.info("Instruction: %s", instruction)
        [robot] = world.get_semantic_annotations_by_type(self.used_robot)
        reader = WorldGraphReader(world=world)
        read_world = reader.read_world()
        snapshot = reader.create_snapshot(
            read_world=read_world, world_identifier=self.ros_node_name
        )
        conversation = self.plan_model.plan_instruction(
            instruction=instruction, snapshot=snapshot
        )
        mapper = StepMapper(
            named_world=NamedWorld(read_world=read_world, graph=snapshot.world_graph),
            robot=robot,
            operator_pose=Pose2D.from_pose(robot.root.global_pose),
            operator_location_identifier=snapshot.robot_location,
            location_identifier=snapshot.robot_location,
            speak=self.say,
        )
        if isinstance(conversation, PlanLanguageError):
            self.plans.append(conversation)
            logger.warning("The plan model wrote no plan: %s", conversation)
            self.perform_step(
                step=SayStep(text=SayToken.CANNOT_DO), mapper=mapper, world=world
            )
            return
        plan = conversation.plan_turn.plan
        self.plans.append(plan)
        logger.info("Plan:\n%s", plan.to_python_text())
        if self.only_plans:
            return
        for command in plan.commands:
            self.perform_command(command=command, mapper=mapper, world=world)

    def perform_command(
        self, *, command: CommandPlan, mapper: StepMapper, world: World
    ) -> None:
        """
        Carry out the plan of one command.

        If the robot cannot carry out all of its steps it starts none, and if a step
        fails it leaves out the rest; either way it tells the operator.

        :param command: The plan.
        :param mapper: Maps the steps to actions.
        :param world: The world the robot is in.
        """
        unsupported_steps = mapper.find_unsupported_steps(command=command)
        if unsupported_steps:
            logger.warning(
                "No action for: %s",
                ", ".join(step.render_call() for step in unsupported_steps),
            )
            self.report_refusal(refusal=SayToken.CANNOT_DO, mapper=mapper, world=world)
            return
        for step in command.steps:
            refusal = mapper.find_refusal(step=step)
            if refusal is None and not self.perform_step(
                step=step, mapper=mapper, world=world
            ):
                refusal = SayToken.CANNOT_DO
            if refusal is not None:
                logger.warning("Gave up at: %s", step.render_call())
                self.report_refusal(refusal=refusal, mapper=mapper, world=world)
                return
            self.completed_steps.append(step)

    def report_refusal(
        self, *, refusal: SayToken, mapper: StepMapper, world: World
    ) -> None:
        """
        Return to the operator and say what went wrong.

        :param refusal: What to say.
        :param mapper: Maps the steps to actions.
        :param world: The world the robot is in.
        """
        for step in (
            NavigateToPersonStep(person=PersonName.OPERATOR),
            SayStep(text=refusal),
        ):
            self.perform_step(step=step, mapper=mapper, world=world)

    def perform_step(self, *, step: PlanStep, mapper: StepMapper, world: World) -> bool:
        """
        Carry out one step in a statechart of its own, made for the world as it is now.

        :param step: The step.
        :param mapper: Maps the step to actions.
        :param world: The world the robot is in.
        :return: Whether the step succeeded.
        """
        logger.info("Step: %s", step.render_call())

        def build_step(context: StatechartContext) -> Statechart:
            """
            :param context: The context of the executor of the step.
            :return: The actions of the step, one after the other.
            """
            statechart = Statechart(context=context)
            statechart.add_node(
                node=Sequence(nodes=mapper.create_actions(step=step, context=context))
            )
            return statechart

        outcome = self.attempt_statechart(world=world, build_statechart=build_step)
        if not outcome.succeeded:
            logger.warning("The step failed: %s", outcome.failure)
        return outcome.succeeded

    @called_positionally
    def say(self, text: str) -> None:
        """
        Say a sentence to the operator.

        :param text: The sentence.
        """
        logger.info("Robot: %s", text)
        self.spoken_sentences.append(text)
        if self.speaker is not None:
            self.speaker.say(text=text)


# %% command line
def main() -> None:
    """
    Run the demonstration as the command line asks.
    """
    logging.basicConfig(format="%(message)s")
    logger.setLevel(logging.INFO)
    parser = ArgumentParser(description="The HSR carries out spoken instructions.")
    parser.add_argument(
        "--scene",
        type=SceneName,
        choices=list(SceneName),
        default=SceneName.KITCHEN,
        help="the home the robot is in",
    )
    parser.add_argument(
        "--instruction",
        action="append",
        help="an instruction, can be given several times; asked for if left out",
    )
    parser.add_argument(
        "--listen",
        action="store_true",
        help="hear the instructions with the microphone",
    )
    parser.add_argument(
        "--speak", action=BooleanOptionalAction, help="speak on the loudspeaker"
    )
    parser.add_argument(
        "--plan-only", action="store_true", help="show the plans without acting"
    )
    parser.add_argument(
        "--model",
        type=Path,
        help="the GGUF file of the plan model, downloaded if left out",
    )
    arguments = parser.parse_args()
    if arguments.listen:
        instructions = hear_instructions(recognizer=SpeechRecognizer(), timeout=60.0)
    else:
        instructions = arguments.instruction or read_typed_instructions()
    GpsrDemonstration(
        scene=arguments.scene.create_scene(),
        plan_model=(
            PlanModel.from_hugging_face()
            if arguments.model is None
            else PlanModel(model_path=arguments.model)
        ),
        instructions=instructions,
        only_plans=arguments.plan_only,
        speaker=Speaker() if arguments.speak else None,
    ).run()


if __name__ == "__main__":
    main()
