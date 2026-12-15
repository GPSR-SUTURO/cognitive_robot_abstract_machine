"""
Throwing away a chips can that stands on the dining table, after putting the cereal on
the shelf as :mod:`demo_lab_cereal_to_shelf` does.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from coraplex.querying.grasp_closeness import GraspsByCloseness
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction, ParkArmsAction
from demo_lab_cereal_to_shelf import LabCerealShelvingDemonstration
from helper_methods import (
    CylinderSize,
    GraspApproach,
    SceneBody,
    SpotOnSurface,
    TidyUpBody,
)
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix,
    Pose,
)
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.semantic_annotations.semantic_annotations import Pringles
from semantic_digital_twin.specifications.connections import (
    Connection6DoFSpecification,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from typing_extensions import TYPE_CHECKING

if TYPE_CHECKING:
    from cramph.node import StatechartNode
    from krrood_spatial_math.spatial_types import Pose2D
    from krrood.entity_query_language.query.match import Match
    from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
    from semantic_digital_twin.robots.robot_parts import Arm
    from semantic_digital_twin.semantic_annotations.semantic_annotations import TrashCan
    from semantic_digital_twin.world import World

# %% the demonstration


@dataclass(kw_only=True)
class ChipsDisposingDemonstration(LabCerealShelvingDemonstration):
    """
    Puts the cereal on the shelf as
    :class:`~demo_lab_cereal_to_shelf.LabCerealShelvingDemonstration` does, then drops
    a chips can from the dining table into the trash can.
    """

    chips_start: SpotOnSurface = field(
        default_factory=lambda: SpotOnSurface(x=0.2, y=-0.425, yaw=np.pi / 2)
    )
    """
    Where the chips stand on the dining table before the plan begins: beside the cereal,
    at the same short edge.
    """

    chips_size: CylinderSize = field(
        default_factory=lambda: CylinderSize(diameter=0.075, height=0.23)
    )
    """
    The size of the chips can, about that of a Pringles can.
    """

    chips_spawn_clearance: float = 0.005
    """
    How far above the dining table the chips start, in meters: physics pushes a cylinder
    that starts flush on a box out sideways, so they settle onto it instead.
    """

    trash_approach_yaw: float = np.pi / 2
    """
    Which way the robot faces the trash can to drop the chips into it, as a yaw in the
    trash can's frame: from the room's side, the only one with room for the base where
    the lab puts the trash can.
    """

    drop_clearance: float = 0.05
    """
    How far above the trash can's rim the bottom of the chips is when they are let go,
    in meters.
    """

    def populate_scene(self, world: World) -> None:
        """
        Differs from
        :meth:`~demo_lab_cereal_to_shelf.LabCerealShelvingDemonstration.populate_scene`
        in also standing the chips on the dining table.
        """
        super().populate_scene(world)
        table = world.get_semantic_annotation_by_name(SceneBody.DINING_TABLE).root
        self.chips_start.spawn_object(
            specification=Pringles.get_annotation_specification(
                name=TidyUpBody.CHIPS,
                root_specification=BodySpecification.cylinder(
                    TidyUpBody.CHIPS,
                    width=self.chips_size.diameter,
                    height=self.chips_size.height,
                    connection_specification=Connection6DoFSpecification(),
                ),
            ),
            surface=table,
            clearance=self.chips_spawn_clearance,
        )

    def create_steps(self, *, world: World, arm: Arm) -> list[StatechartNode | Match]:
        """
        Differs from
        :meth:`~demo_lab_cereal_to_shelf.LabCerealShelvingDemonstration.create_steps` in
        going on to drop the chips into the trash can.
        """
        return [
            *super().create_steps(world=world, arm=arm),
            *self.create_chips_disposal_steps(world=world, arm=arm),
        ]

    def create_chips_disposal_steps(
        self, *, world: World, arm: Arm
    ) -> list[StatechartNode]:
        """
        :param world: The world the plan is built in.
        :param arm: The arm that carries the chips.
        :return: The steps taking the chips from the table by the grasp closest to where
            the robot stands there, driving to the trash can by
            :meth:`create_trash_can_route` and letting go of the chips over its opening.
        """
        chips = world.get_semantic_annotation_by_name(TidyUpBody.CHIPS)
        taking_pose = self.compute_reaching_pose(target_pose=chips.root.global_pose)
        [grasp] = GraspsByCloseness(
            graspable=chips, standing_position=taking_pose, number_of_grasps=1
        )()
        trash_can = world.get_semantic_annotation_by_name(TidyUpBody.TRASH_CAN)
        dropping_pose = self.compute_reaching_pose(
            target_pose=world.transform(
                Pose.from_xyz_rpy(
                    yaw=self.trash_approach_yaw, reference_frame=trash_can.root
                ),
                world.root,
            )
        )
        return [
            *self.create_taking_steps(standing_pose=taking_pose, grasp=grasp, arm=arm),
            *self.create_trash_can_route(world=world, dropping_pose=dropping_pose),
            MoveTorsoAction(torso_state=TorsoState.HIGH),
            PlaceAction(
                arm=arm,
                graspable=chips,
                goal_pose=self.compute_drop_pose(trash_can=trash_can, grasp=grasp),
            ),
            ParkArmsAction(arms=[arm]),
            MoveTorsoAction(torso_state=TorsoState.LOW),
        ]

    def compute_drop_pose(self, *, trash_can: TrashCan, grasp: GraspCandidate) -> Pose:
        """
        :param trash_can: The trash can the held object is dropped into.
        :param grasp: The grasp the object is held by.
        :return: Where the object is let go of, in the world frame: upright over the
            middle of the opening with its lowest point :attr:`drop_clearance` above the
            rim, and turned so that the hand holding it points along
            :attr:`trash_approach_yaw`.
        """
        world = trash_can._world
        over_the_opening = SpotOnSurface(
            x=0.0,
            y=0.0,
            yaw=GraspApproach(grasp=grasp).compute_object_yaw(
                approach_yaw=self.trash_approach_yaw
            ),
        )
        on_the_rim = over_the_opening.compute_resting_pose(
            surface=trash_can.root, body=grasp.graspable.root
        )
        return world.transform(
            (
                HomogeneousTransformationMatrix.from_xyz_rpy(
                    z=self.drop_clearance, reference_frame=trash_can.root
                )
                @ on_the_rim.homogeneous_matrix
            ).pose,
            world.root,
        )

    def create_trash_can_route(
        self, *, world: World, dropping_pose: Pose2D
    ) -> list[StatechartNode]:
        """
        :param world: The world the plan is built in.
        :param dropping_pose: Where the robot's base stands to drop the chips, in the
            world frame.
        :return: The steps driving from the dining table to ``dropping_pose``: straight
            there.
        """
        return [NavigateAction(planar_goal_pose=dropping_pose)]
