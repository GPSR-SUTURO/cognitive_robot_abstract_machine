"""
The real HSR carries out the instructions of an operator in the kitchen lab; see the
README for how to run it.
"""

from __future__ import annotations

# %% import
import logging
from dataclasses import dataclass, field
from pathlib import Path

from typing_extensions import Iterable

from coraplex.datastructures.enums import PerceptionSource
from coraplex.plans.executors import PlanExecutor
from coraplex.plans.plan_transformation import (
    ConfigurationTransformation,
    PlanRewriting,
)
from coraplex.pumas_navigation import PumasPlanExecutor
from coraplex.robot_plans.actions.core.robot_body import (
    MoveManipulatorAction,
    ParkArmsAction,
    SetGripperAction,
)
from coraplex.robot_plans.actions.core.misc import Perceives
from coraplex.robot_plans.actions.core.speech import TalkAction
from cramph.context import ContextExtension, StatechartContext
from cramph.monitors import CountSeconds
from cramph.node import StatechartNode
from cramph.world_modification_nodes import MoveBranch
from cramspeech.planning_core.plan_language import GiveStep
from cramspeech.speech_recognizer import SpeechRecognizer
from demo import (
    GpsrDemonstration,
    load_plan_model,
)
from krrood.patterns.called_positionally import called_positionally
from robokudo.analysis_engine_process import AnalysisEngineModule, AnalysisEngineProcess
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.world import World
from step_mapper import StepMapper


# %% adapting plans to the HSR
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


# %% turning plan steps into actions of the HSR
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
            TalkAction(
                sentence=f"Please take the {label}. "
                f"I let go in {self.seconds_to_take_hold} seconds."
            ),
            CountSeconds(seconds=self.seconds_to_take_hold),
            SetGripperAction(
                gripper_configuration=hand.default_configuration(GripperState.OPEN)
            ),
            MoveBranch(branch_root=given_object.root, new_parent=context.world.root),
            ParkArmsAction(arms=self.robot.all_arms),
        ]


# %% the demonstration
@dataclass(kw_only=True)
class RealGpsrDemonstration(GpsrDemonstration):
    """
    The real HSR carries out the instructions of an operator.

    The operator and the objects have to be where :attr:`operator_pose` and
    :attr:`objects` say.
    """

    executor_type: type[PlanExecutor] = PumasPlanExecutor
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


# %% running it
def main(
    instructions: Iterable[str] | None = None,
    plan_model_path: Path | None = None,
    perceives: bool = True,
) -> World:
    """
    Run the demonstration on the real HSR.

    :param instructions: What the operator asks for, None to hear it from the
        microphone.
    :param plan_model_path: The GGUF file of the plan model, None to download it.
    :param perceives: Whether RoboKudo finds the objects, rather than the scene.
    :return: The world the instructions were carried out in.
    """
    logging.getLogger().setLevel(logging.INFO)
    demonstration = RealGpsrDemonstration(
        plan_model=load_plan_model(model_path=plan_model_path),
        written_instructions=instructions,
        recognizer=SpeechRecognizer() if instructions is None else None,
    )
    if not perceives:
        demonstration.perception = None
    return demonstration.run()


if __name__ == "__main__":
    main()
