"""
The HSR puts the cereal on the cupboard's second last layer as
:mod:`demo_lab_cereal_to_shelf_static` does, at fixed poses, then throws the chips from
the dining table into a trash can standing right behind where it takes the cereal.

Run it from this folder::

    python demo_lab_cereal_and_chips_static.py
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from chips_disposal import ChipsDisposingDemonstration
from coraplex.plans.executors import PhysicallySimulatedPlanExecutor
from demo_lab_cereal_to_shelf_static import StaticLabCerealShelvingDemonstration
from helper_methods import SceneBody, TidyUpBody
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.world_description.connections import FixedConnection
from typing_extensions import TYPE_CHECKING

if TYPE_CHECKING:
    from coraplex.plans.executors import PlanExecutor
    from semantic_digital_twin.world import World

# %% the demonstration


@dataclass(kw_only=True)
class StaticLabCerealAndChipsDemonstration(
    StaticLabCerealShelvingDemonstration, ChipsDisposingDemonstration
):
    """
    Puts the cereal on the layer as
    :class:`~demo_lab_cereal_to_shelf_static.StaticLabCerealShelvingDemonstration` does,
    then drops the chips into the trash can as
    :class:`~chips_disposal.ChipsDisposingDemonstration` does, the trash can moved
    :attr:`trash_can_distance` behind where the robot stands to take the cereal.
    """

    ros_node_name: str = "hsr_lab_cereal_and_chips_static_demo"
    """
    Name of the node this demonstration registers.
    """

    trash_can_distance: float = 0.7
    """
    How far behind the middle of the robot's base, standing where it takes the cereal,
    the middle of the trash can stands, in meters.
    """

    trash_approach_yaw: float = np.pi
    """
    Which way the robot faces the trash can to drop the chips into it, as a yaw in the
    trash can's frame, which faces the way the robot does while taking the cereal: from
    the dining table's side.
    """

    def populate_scene(self, world: World) -> None:
        """
        Differs from :meth:`chips_disposal.ChipsDisposingDemonstration.populate_scene`
        in also moving the trash can :attr:`trash_can_distance` behind where the robot
        stands to take the cereal, at the height the lab gives it.
        """
        super().populate_scene(world)
        cereal = world.get_semantic_annotation_by_name(SceneBody.CEREAL)
        taking_pose = self.compute_reaching_pose(target_pose=cereal.root.global_pose)
        trash_can = world.get_semantic_annotation_by_name(TidyUpBody.TRASH_CAN).root
        height = float(trash_can.global_pose.to_np()[2, 3])
        with world.modify_world():
            world.remove_connection(trash_can.parent_connection)
            world.add_connection(
                FixedConnection(
                    parent=world.root,
                    child=trash_can,
                    parent_T_connection_expression=taking_pose.homogeneous_matrix
                    @ HomogeneousTransformationMatrix.from_xyz_rpy(
                        x=-self.trash_can_distance, z=height
                    ),
                )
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
    :param collision_avoidance: Whether the statechart avoids collisions, letting the
        HSR touch the cereal, the chips and the floors.
    :param debug: Whether to run in debug mode, publishing every copy of the world a
        candidate is tried in.
    :param headless: Whether the physics runs without a viewer.
    :return: The world the cereal was put away and the chips thrown away in.
    """
    return StaticLabCerealAndChipsDemonstration(
        executor_type=executor_type,
        collision_avoidance=collision_avoidance,
        debug=debug,
        headless=headless,
    ).run()


if __name__ == "__main__":
    main()
