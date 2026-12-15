"""
The HSR takes a dishwasher tab from a counter with a grasp from above and carries it to
a table in MuJoCo.

Run it from this folder::

    python demo_dishwasher_tab.py
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np

from coraplex.querying.grasp_closeness import GraspsByCloseness
from demo import CarriedObject, MilkTransportDemonstration, SceneBody, SceneFile
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix,
    Pose,
    Pose2D,
)
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    DishwasherTab,
)
from semantic_digital_twin.world import World
from typing_extensions import TYPE_CHECKING

if TYPE_CHECKING:
    from semantic_digital_twin.robots.robot_parts import AbstractRobot

# %% the demonstration


@dataclass(kw_only=True)
class DishwasherTabTransportDemonstration(MilkTransportDemonstration):
    """
    The HSR takes the dishwasher tab lying on the counter in front of it from above and
    carries it to the table behind it.
    """

    ros_node_name: str = "hsr_dishwasher_tab_transport_demo"

    carried_objects: list[CarriedObject] = field(
        default_factory=lambda: [
            CarriedObject(
                name=SceneBody.DISHWASHER_TAB,
                annotation_type=DishwasherTab,
                mesh_file=SceneFile.DISHWASHER_TAB,
            )
        ]
    )
    """
    The dishwasher tab, lying on the counter.
    """

    minimum_approach_tilt: float = 0.6
    """
    The smallest angle off vertical, in radians, at which the hand comes down onto an
    object from above.
    """

    gripper_clearance: float = 0.003
    """
    How far above the surface an object stands on the closed gripper stays at the grasp,
    in meters.
    """

    def _compute_grasp(
        self, *, standing_pose: Pose2D, graspable: IsGraspable
    ) -> GraspCandidate:
        """
        :param standing_pose: Where the robot stands to take ``graspable``.
        :param graspable: An object lying flat.
        :return: The grasp of ``graspable`` closest to the robot standing there, tilted
            as :meth:`_tilt_grasp_pose` does and turned about its approach axis the way
            the hand reaches with the smaller turn of its wrist, at the height where the
            closed gripper stays :attr:`gripper_clearance` above the bottom of
            ``graspable``.
        """
        world = graspable.root._world
        [robot] = world.get_semantic_annotations_by_type(self.used_robot)
        [arm] = robot.all_arms
        [closest] = GraspsByCloseness(
            graspable=graspable, standing_position=standing_pose, number_of_grasps=1
        )()
        grasp_pose = min(
            (
                self._tilt_grasp_pose(grasp_pose=pose, standing_pose=standing_pose)
                for pose in (
                    closest.grasp_pose,
                    (
                        closest.grasp_pose.homogeneous_matrix
                        @ HomogeneousTransformationMatrix.from_xyz_rpy(roll=np.pi)
                    ).pose,
                )
            ),
            key=lambda pose: self._compute_wrist_turn(
                grasp_pose=pose, standing_pose=standing_pose, robot=robot
            ),
        )
        bottom_height = (
            graspable.root.collision.as_bounding_box_collection_in_frame(graspable.root)
            .bounding_box()
            .min_z
        )
        gripper_gap = (
            arm.end_effector.lowest_height_when_closed(grasp_pose=grasp_pose)
            - bottom_height
        )
        grasp_pose.z = grasp_pose.z + self.gripper_clearance - gripper_gap
        return GraspCandidate(graspable=graspable, grasp_pose=grasp_pose)

    def _tilt_grasp_pose(self, *, grasp_pose: Pose, standing_pose: Pose2D) -> Pose:
        """
        :param grasp_pose: A grasp from above, in the frame of the object it is on.
        :param standing_pose: Where the robot stands while it takes the grasp.
        :return: A copy of ``grasp_pose``, turned about its closing axis to lean away
            from ``standing_pose`` by :attr:`minimum_approach_tilt` off vertical where
            it came down steeper than that.
        """
        object_T_grasp = grasp_pose.to_np()
        off_vertical = float(np.arccos(np.clip(-object_T_grasp[2, 0], -1.0, 1.0)))
        if off_vertical >= self.minimum_approach_tilt:
            return deepcopy(grasp_pose)
        world = grasp_pose.reference_frame._world
        object_V_away_from_standing = (
            object_T_grasp[:3, 3]
            - world.transform(standing_pose.pose, grasp_pose.reference_frame).to_np()[
                :3, 3
            ]
        )
        tilt = self.minimum_approach_tilt - off_vertical
        tilted_poses = [
            (
                grasp_pose.homogeneous_matrix
                @ HomogeneousTransformationMatrix.from_xyz_rpy(pitch=direction * tilt)
            ).pose
            for direction in (1.0, -1.0)
        ]
        return max(
            tilted_poses,
            key=lambda pose: float(pose.to_np()[:3, 0] @ object_V_away_from_standing),
        )

    def _compute_wrist_turn(
        self, *, grasp_pose: Pose, standing_pose: Pose2D, robot: AbstractRobot
    ) -> float:
        """
        :param grasp_pose: A grasp, in the frame of the object it is on.
        :param standing_pose: Where the robot stands while it takes the grasp.
        :param robot: The robot, with a single arm.
        :return: The angle, in radians, by which the robot's tool frame turns relative
            to the robot's base from how it stands now to how ``grasp_pose`` needs it,
            with the robot standing at ``standing_pose``.
        """
        world = robot._world
        [arm] = robot.all_arms
        gripper = arm.end_effector
        base_R_tool_now = world.compute_forward_kinematics_np(
            robot.root, gripper.tool_frame
        )[:3, :3]
        world_T_standing = world.transform(standing_pose.pose, world.root).to_np()
        world_T_tool_goal = world.transform(
            gripper.tool_frame_goal_for_grasp(grasp_pose), world.root
        ).to_np()
        base_R_tool_goal = (np.linalg.inv(world_T_standing) @ world_T_tool_goal)[:3, :3]
        cosine = (np.trace(base_R_tool_now.T @ base_R_tool_goal) - 1.0) / 2.0
        return float(np.arccos(np.clip(cosine, -1.0, 1.0)))


def main(headless: bool = False) -> World:
    """
    Run the demonstration.

    :param headless: Whether the physics runs without a viewer.
    :return: The world the dishwasher tab was carried in.
    """
    return DishwasherTabTransportDemonstration(headless=headless).run()


if __name__ == "__main__":
    main()
