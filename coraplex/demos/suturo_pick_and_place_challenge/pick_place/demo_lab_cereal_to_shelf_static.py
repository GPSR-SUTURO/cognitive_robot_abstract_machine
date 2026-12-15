"""
The HSR takes a cereal box from the dining table and puts it on the second last layer of
the cupboard across the room, as :mod:`demo_lab_cereal_to_shelf` does, but at a fixed
place pose and from fixed standing poses instead of choosing them itself.

Run it from this folder::

    python demo_lab_cereal_to_shelf_static.py
"""

from __future__ import annotations

from dataclasses import dataclass, field

from coraplex.plans.executors import PhysicallySimulatedPlanExecutor
from coraplex.robot_plans.actions.core.placing import PlaceAction
from demo_lab_cereal_to_shelf import LabCerealShelvingDemonstration
from helper_methods import FixedPose, SpotOnSurface
from typing_extensions import TYPE_CHECKING

if TYPE_CHECKING:
    from coraplex.plans.executors import PlanExecutor
    from krrood_spatial_math.spatial_types import Pose2D
    from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
    from semantic_digital_twin.robots.robot_parts import Arm
    from semantic_digital_twin.world import World

# %% the demonstration


@dataclass(kw_only=True)
class StaticLabCerealShelvingDemonstration(LabCerealShelvingDemonstration):
    """
    Puts the cereal on the layer as
    :class:`~demo_lab_cereal_to_shelf.LabCerealShelvingDemonstration` does, driving to
    and setting the cereal down at the fixed poses of its fields.

    .. warning::
        The poses fit only the default scene and the grasp the cereal is taken by there;
        moving the cupboard or the cereal does not move them.
    """

    ros_node_name: str = "hsr_lab_cereal_shelving_static_demo"
    """
    Name of the node this demonstration registers.
    """

    milk_on_layer: SpotOnSurface | None = None
    """
    Where a milk carton stands on the layer, see
    :attr:`~demo_lab_cereal_to_shelf.LabCerealShelvingDemonstration.milk_on_layer`; left
    out here, so the cereal goes where the milk would stand.
    """

    shelf_lining_up_pose: FixedPose = field(
        default_factory=lambda: FixedPose(x=3.15, y=4.72)
    )
    """
    Where the robot's base lines up with the cupboard's opening.
    """

    shelf_standing_pose: FixedPose = field(
        default_factory=lambda: FixedPose(x=3.6, y=4.72)
    )
    """
    Where the robot's base stands to put the cereal on the layer.
    """

    cereal_place_pose: FixedPose = field(
        default_factory=lambda: FixedPose(x=4.4495, y=4.7205, z=0.6544)
    )
    """
    Where the cereal is let go of on the layer: where the milk would stand, straight
    ahead of the robot, 3 cm above resting on the layer so the hand does not press it
    into the layer, and turned so the hand holding it points into the cupboard.
    """

    def compute_shelf_lining_up_pose(self, *, world: World) -> Pose2D:
        return self.shelf_lining_up_pose.to_planar_pose(world=world)

    def compute_shelf_standing_pose(self, *, world: World) -> Pose2D:
        return self.shelf_standing_pose.to_planar_pose(world=world)

    def create_cereal_placing_step(
        self, *, world: World, grasp: GraspCandidate, arm: Arm
    ) -> PlaceAction:
        return PlaceAction(
            arm=arm,
            graspable=grasp.graspable,
            goal_pose=self.cereal_place_pose.to_pose(world=world),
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
        HSR touch the cereal and the floors.
    :param debug: Whether to run in debug mode, publishing every copy of the world a
        candidate is tried in.
    :param headless: Whether the physics runs without a viewer.
    :return: The world the cereal was put away in.
    """
    return StaticLabCerealShelvingDemonstration(
        executor_type=executor_type,
        collision_avoidance=collision_avoidance,
        debug=debug,
        headless=headless,
    ).run()


if __name__ == "__main__":
    main()
