"""
The real HSR carries out the instructions of an operator in the kitchen lab.
"""

from __future__ import annotations

# %% import
import logging
from argparse import BooleanOptionalAction
from dataclasses import dataclass, field

from coraplex.datastructures.enums import PerceptionSource
from coraplex.plans.executors import PlanExecutor
from coraplex.plans.plan_transformation import (
    ConfigurationTransformation,
    PlanRewriting,
    PlanTransformation,
)
from coraplex.pumas_navigation import PumasNavigateAction, PumasPlanExecutor
from coraplex.robot_plans.actions.core.navigation import PathPlanningNavigateAction
from coraplex.robot_plans.actions.core.robot_body import (
    MoveManipulatorAction,
    ParkArmsAction,
    SetGripperAction,
)
from coraplex.robot_plans.actions.core.misc import Perceives
from cramph.composites import Sequence
from cramph.context import ContextExtension, StatechartContext
from cramph.monitors import CountSeconds
from cramph.node import StatechartNode
from cramph.world_modification_nodes import MoveBranch
from cramspeech.planning_core.plan_language import GiveStep
from cramspeech.speech_recognizer import SpeechRecognizer
from demo import (
    GpsrDemonstration,
    Say,
    StepMapper,
    create_argument_parser,
    load_plan_model,
)
from giskardpy.motion_statechart.ros2_nodes.topics import PublishOnStart
from krrood.patterns.called_positionally import called_positionally
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from robokudo.analysis_engine_process import AnalysisEngineModule, AnalysisEngineProcess
from rosidl_runtime_py.utilities import get_message
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.world import World


# %% adapting plans to the HSR
@dataclass(kw_only=True)
class PlanPathsWithPumas(PlanTransformation[PathPlanningNavigateAction]):
    """
    Lets Pumas plan and drive the path of every path-planned drive.
    """

    @called_positionally
    def is_applicable(self, plan_node: PathPlanningNavigateAction) -> bool:
        return True

    @called_positionally
    def apply(self, plan_node: PathPlanningNavigateAction) -> None:
        plan_node.statechart.replace(
            node=plan_node,
            replacement=PumasNavigateAction(
                planar_goal_pose=plan_node.planar_goal_pose
            ),
        )


@dataclass(kw_only=True)
class SpeakWithTheVoiceOfTheHSR(PlanTransformation[Say]):
    """
    Lets the speech engine of the HSR say every sentence, and waits until it is spoken.

    .. note:: Giskard publishes the sentence, so it needs ``tmc_voice_msgs`` as well.
    """

    speech_delay: float = 1.0
    """
    How long to wait before and after sending a sentence, for the speech engine to
    connect and to start, in seconds.
    """

    seconds_per_word: float = 0.45
    """
    How long the speech engine takes to speak a word.
    """

    @called_positionally
    def is_applicable(self, plan_node: Say) -> bool:
        return True

    @called_positionally
    def apply(self, plan_node: Say) -> None:
        voice = get_message("tmc_voice_msgs/msg/Voice")
        word_count = len(plan_node.text.split())
        plan_node.statechart.replace(
            node=plan_node,
            replacement=Sequence(
                nodes=[
                    CountSeconds(seconds=self.speech_delay),
                    PublishOnStart(
                        topic_name="/talk_request",
                        msg=voice(language=voice.ENGLISH, sentence=plan_node.text),
                    ),
                    CountSeconds(
                        seconds=self.speech_delay + self.seconds_per_word * word_count
                    ),
                ]
            ),
        )


@dataclass(kw_only=True)
class DetectInTheWorldModel(ConfigurationTransformation[Perceives]):
    """
    Trusts the world model about where the objects are, instead of asking RoboKudo.
    """

    @called_positionally
    def is_applicable(self, plan_node: Perceives) -> bool:
        return True

    @called_positionally
    def apply(self, plan_node: Perceives) -> None:
        plan_node.perception_source = PerceptionSource.WORLD_MODEL


@dataclass(kw_only=True)
class HSRPlanExecutor(PumasPlanExecutor):
    """
    Performs plans on the real HSR, which Pumas drives and whose speech engine speaks.
    """

    def __post_init__(self) -> None:
        """
        Add the adaptations to the HSR before the executor is set up.
        """
        self.plan_adaptations = [
            *self.plan_adaptations,
            PlanPathsWithPumas(),
            SpeakWithTheVoiceOfTheHSR(),
        ]
        super().__post_init__()


# %% mapping
@dataclass(kw_only=True)
class HSRStepMapper(StepMapper):
    """
    Turns plan steps into actions of the real HSR.

    .. warning:: Giskard runs the actions in a process of its own, so it knows only
        those of CRAM, not classes of this demonstration.
    """

    driving_clearance: float = 0.25
    """
    How far the base keeps from obstacles beyond its radius while it drives, in meters.
    """

    standing_clearance: float = 0.3
    """
    How far the base keeps from obstacles where it stops, more than it keeps driving.
    """

    seconds_to_take_hold: int = 5
    """
    How long the robot holds an object out after it asked the operator to take it.
    """

    def create_hand_over(
        self, *, step: GiveStep, context: StatechartContext
    ) -> list[StatechartNode]:
        """
        :return: The drive to the operator, holding the object out to them, asking them
            to take it, and letting go after a while.

        .. warning:: The robot does not feel whether the operator took hold of it.
        """
        given_object = self.held_object
        label = self.named_world.item_nodes[given_object].label
        hand = self.arm.end_effector
        object_T_hand = context.world.compute_forward_kinematics(
            given_object.root, hand.tool_frame
        )
        root_T_hand = self.choose_hand_over_pose().homogeneous_matrix @ object_T_hand
        return [
            *self.create_drive_to_operator(step=step, context=context),
            MoveManipulatorAction(arm=self.arm, goal_pose=root_T_hand.pose),
            Say(
                text=f"Please take the {label}. "
                f"I let go in {self.seconds_to_take_hold} seconds."
            ),
            CountSeconds(seconds=self.seconds_to_take_hold),
            SetGripperAction(
                gripper_configuration=hand.default_configuration(GripperState.OPEN)
            ),
            MoveBranch(branch_root=given_object.root, new_parent=context.world.root),
            ParkArmsAction(arms=self.robot.all_arms),
        ]


# %% demonstration
@dataclass(kw_only=True)
class RealGpsrDemonstration(GpsrDemonstration):
    """
    The real HSR carries out the instructions of an operator.

    The operator and the objects are where the scene says.
    """

    executor_type: type[PlanExecutor] = HSRPlanExecutor
    """
    Performs the plans on the robot.
    """

    mapper_type: type[StepMapper] = HSRStepMapper
    """
    Turns the steps of the plans into actions of the HSR.
    """

    scene_joints_movable: bool = False
    """
    Whether the robot expects the doors and drawers of the kitchen to move.
    """

    map_T_scene: HomogeneousTransformationMatrix = field(
        default_factory=lambda: HomogeneousTransformationMatrix.from_xyz_rpy(
            x=0.44, y=0.14, yaw=-0.058
        )
    )
    """
    Where the kitchen lies on the laser map ``apartment_master1``.
    """

    perception: AnalysisEngineProcess | None = field(
        default_factory=lambda: AnalysisEngineProcess(
            analysis_engine=AnalysisEngineModule.OBJECT_DETECTION
        )
    )
    """
    Finds the objects with the head camera, None to trust the scene.
    """

    @called_positionally
    def build_context_extensions(self, world: World) -> list[ContextExtension]:
        """
        Differs from :meth:`GpsrDemonstration.build_context_extensions` in trusting the
        world model about the objects if there is no :attr:`perception`.
        """
        extensions = super().build_context_extensions(world)
        if self.perception is None:
            [rewriting] = [
                extension
                for extension in extensions
                if isinstance(extension, PlanRewriting)
            ]
            rewriting.transformations.append(DetectInTheWorldModel())
        return extensions

    @called_positionally
    def start_simulation(self, world: World) -> None:
        """
        Start :attr:`perception` instead of a simulation.
        """
        if self.perception is not None:
            self.perception.start()

    def tear_down(self) -> None:
        """
        Differs from :meth:`RobotDemonstration.tear_down` in also stopping
        :attr:`perception`.
        """
        if self.perception is not None:
            self.perception.stop()
        super().tear_down()


# %% command line
def main() -> None:
    """
    Run the demonstration on the real HSR as the command line asks.
    """
    logging.getLogger().setLevel(logging.INFO)
    parser = create_argument_parser(
        description="The real HSR carries out spoken instructions. Needs AMCL and Pumas "
        "on the map apartment_master1, and a freshly started Giskard."
    )
    parser.add_argument(
        "--perceive",
        action=BooleanOptionalAction,
        default=True,
        help="find the objects with RoboKudo instead of trusting the scene",
    )
    arguments = parser.parse_args()
    demonstration = RealGpsrDemonstration(
        scene=arguments.scene.create_scene(),
        plan_model=load_plan_model(model_path=arguments.model),
        written_instructions=arguments.instruction,
        recognizer=None if arguments.instruction else SpeechRecognizer(),
    )
    if not arguments.perceive:
        demonstration.perception = None
    demonstration.run()


if __name__ == "__main__":
    main()
