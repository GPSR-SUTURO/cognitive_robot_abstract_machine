"""
The HSR tidies up in the lab: it puts the cereal on the cupboard's second last layer as
:mod:`demo_lab_cereal_to_shelf` does, drops the chips from the dining table into the
trash can, and brings the milk from the cupboard to the table.

Run it from this folder::

    python demo_lab_tidy_up.py
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from coraplex.plans.executors import PhysicallySimulatedPlanExecutor
from coraplex.querying.grasp_closeness import GraspsByCloseness
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction, ParkArmsAction
from chips_disposal import ChipsDisposingDemonstration
from demo_lab_cereal_to_shelf import DynamicLabCerealShelvingDemonstration
from helper_methods import (
    GraspApproach,
    SceneBody,
    SpotOnSurface,
)
from krrood_spatial_math.spatial_types import (
    Point3,
    Pose,
    Pose2D,
)
from semantic_digital_twin.datastructures.definitions import TorsoState
from typing_extensions import TYPE_CHECKING

if TYPE_CHECKING:
    from coraplex.plans.executors import PlanExecutor
    from cramph.node import StatechartNode
    from helper_methods import LayerFront
    from krrood.entity_query_language.query.match import Match
    from semantic_digital_twin.robots.robot_parts import Arm
    from semantic_digital_twin.world import World

# %% the demonstration


@dataclass(kw_only=True)
class LabTidyUpDemonstration(
    ChipsDisposingDemonstration, DynamicLabCerealShelvingDemonstration
):
    """
    The HSR tidies up in the lab: after putting the cereal on the shelf as
    :class:`~demo_lab_cereal_to_shelf.DynamicLabCerealShelvingDemonstration` does, it
    drops the chips into the trash can as
    :class:`~chips_disposal.ChipsDisposingDemonstration` does, passing the middle wall,
    and brings the milk from the shelf to the table.
    """

    ros_node_name: str = "hsr_lab_tidy_up_demo"
    """
    Name of the node this demonstration registers.
    """

    milk_target: SpotOnSurface = field(
        default_factory=lambda: SpotOnSurface(x=0.0, y=-0.425, yaw=np.pi / 2)
    )
    """
    Where the milk is set down on the dining table: where the cereal stood.

    Its yaw is the way the robot faces the table there; the milk is turned to suit the
    hand.
    """

    middle_wall_passage: Point3 = field(
        default_factory=lambda: Point3(x=-0.2, y=-2.705, z=0.0)
    )
    """
    Where the robot passes the free end of the wall between the dining table and the
    trash can, on its way to the trash can and back to the cupboard, in the frame of the
    dining table's body; only its horizontal position counts.
    """

    def create_steps(self, *, world: World, arm: Arm) -> list[StatechartNode | Match]:
        """
        Differs from :meth:`chips_disposal.ChipsDisposingDemonstration.create_steps` in
        going on, if there is milk on the layer, to bring it to the table.
        """
        steps = super().create_steps(world=world, arm=arm)
        if self.milk_on_layer is not None:
            steps.extend(
                self.create_milk_fetching_steps(
                    world=world, front=self.find_layer_front(world=world), arm=arm
                )
            )
        return steps

    def create_trash_can_route(
        self, *, world: World, dropping_pose: Pose2D
    ) -> list[StatechartNode]:
        """
        Differs from
        :meth:`chips_disposal.ChipsDisposingDemonstration.create_trash_can_route` in
        passing the free end of the middle wall first.
        """
        return [
            NavigateAction(
                planar_goal_pose=self.compute_passage_pose(
                    world=world, next_stop=dropping_pose
                )
            ),
            NavigateAction(planar_goal_pose=dropping_pose),
        ]

    def create_milk_fetching_steps(
        self, *, world: World, front: LayerFront, arm: Arm
    ) -> list[StatechartNode]:
        """
        :param world: The world the plan is built in.
        :param front: The front of the layer the milk stands on.
        :param arm: The arm that carries the milk.
        :return: The steps driving back past the middle wall to the cupboard, taking the
            milk from the layer by the grasp closest to where the robot stands there, and
            setting it down on the dining table at :attr:`milk_target`.
        """
        milk = world.get_semantic_annotation_by_name(SceneBody.MILK)
        lining_up_pose = front.compute_standing_pose(
            distance=self.shelf_lining_up_distance
        )
        shelf_standing_pose = front.compute_standing_pose(
            distance=self.shelf_standing_distance
        )
        [grasp] = GraspsByCloseness(
            graspable=milk, standing_position=shelf_standing_pose, number_of_grasps=1
        )()
        table = world.get_semantic_annotation_by_name(SceneBody.DINING_TABLE).root
        setting_down_pose = self.compute_reaching_pose(
            target_pose=world.transform(
                Pose.from_xyz_rpy(
                    x=self.milk_target.x,
                    y=self.milk_target.y,
                    yaw=self.milk_target.yaw,
                    reference_frame=table,
                ),
                world.root,
            )
        )
        milk_on_table = replace(
            self.milk_target,
            yaw=GraspApproach(grasp=grasp).compute_object_yaw(
                approach_yaw=self.milk_target.yaw
            ),
        ).compute_resting_pose(surface=table, body=milk.root)
        return [
            NavigateAction(
                planar_goal_pose=self.compute_passage_pose(
                    world=world, next_stop=lining_up_pose
                )
            ),
            NavigateAction(planar_goal_pose=lining_up_pose),
            NavigateAction(planar_goal_pose=shelf_standing_pose),
            PickUpAction(grasp_candidate=grasp, arm=arm),
            ParkArmsAction(arms=[arm]),
            NavigateAction(planar_goal_pose=lining_up_pose),
            NavigateAction(planar_goal_pose=setting_down_pose),
            MoveTorsoAction(torso_state=TorsoState.HIGH),
            PlaceAction(
                arm=arm,
                graspable=milk,
                goal_pose=world.transform(milk_on_table, world.root),
            ),
            ParkArmsAction(arms=[arm]),
            MoveTorsoAction(torso_state=TorsoState.LOW),
        ]

    def compute_passage_pose(self, *, world: World, next_stop: Pose2D) -> Pose2D:
        """
        :param world: The world the plan is built in.
        :param next_stop: Where the robot drives on to, in the world frame.
        :return: Where the robot's base passes :attr:`middle_wall_passage`, facing
            ``next_stop``, in the world frame.
        """
        table = world.get_semantic_annotation_by_name(SceneBody.DINING_TABLE).root
        passage_x, passage_y = (
            table.global_pose.homogeneous_matrix @ self.middle_wall_passage
        ).to_np()[:2]
        next_x, next_y = float(next_stop.x), float(next_stop.y)
        return Pose2D.from_xy_yaw(
            x=float(passage_x),
            y=float(passage_y),
            yaw=float(np.arctan2(next_y - passage_y, next_x - passage_x)),
            reference_frame=next_stop.reference_frame,
        )


def main(
    executor_type: type[PlanExecutor] = PhysicallySimulatedPlanExecutor,
    collision_avoidance: bool = True,
    debug: bool = False,
    headless: bool = False,
) -> World:
    """
    Run the demonstration.

    :param executor_type: The executor running the plan, which decides whether it drives
        the real robot or simulates it.
    :param collision_avoidance: Whether the statechart avoids collisions.
    :param debug: Whether to run in debug mode, publishing every copy of the world a
        candidate is tried in.
    :param headless: Whether the physics runs without a viewer.
    :return: The world the demonstration tidied up.
    """
    return LabTidyUpDemonstration(
        executor_type=executor_type,
        collision_avoidance=collision_avoidance,
        debug=debug,
        headless=headless,
    ).run()


if __name__ == "__main__":
    main()
