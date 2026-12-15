"""
The HSR takes a cereal box from the dining table and puts it on the second last layer of
the cupboard across the room. :class:`DynamicLabCerealShelvingDemonstration`, which this
file runs, chooses itself where on the layer the box goes.

Run it from this folder::

    python demo_lab_cereal_to_shelf.py
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass, field, replace

import mujoco
import numpy as np
from coraplex.demonstrations import RobotDemonstration
from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
from coraplex.plans.executors import (
    KinematicallySimulatedPlanExecutor,
    PhysicallySimulatedPlanExecutor,
)
from coraplex.querying.grasp_closeness import GraspsByCloseness
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction, ParkArmsAction
from cramph.composites import Sequence
from cramph.statechart import Statechart
from krrood.entity_query_language.factories import a, variable
from helper_methods import (
    LayerFront,
    PlacePosesOnShelfLayer,
    SceneBody,
    SceneFile,
    SpotOnSurface,
)
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix,
    Pose,
    Pose2D,
)
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionBetweenGroups,
    AvoidExternalCollisions,
)
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.predefined_maps.kitchen_environment import KitchenEnvironment
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Cereal,
    Floor,
    Food,
    Milk,
    ShelfLayer,
)
from semantic_digital_twin.specifications.connections import (
    Connection6DoFSpecification,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World
from typing_extensions import TYPE_CHECKING

if TYPE_CHECKING:
    from coraplex.plans.executors import PlanExecutor
    from cramph.context import ContextExtension, StatechartContext
    from cramph.node import StatechartNode
    from krrood.entity_query_language.query.match import Match
    from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
    from semantic_digital_twin.robots.robot_parts import AbstractRobot, Arm
    from semantic_digital_twin.semantic_annotations.semantic_annotations import Cabinet

# %% the demonstration


@dataclass(kw_only=True)
class LabCerealShelvingDemonstration(RobotDemonstration):
    """
    The HSR takes the cereal from the dining table, carries it to the cupboard across
    the room and sets it down on the cupboard's second last layer.

    Where the robot stands at the cupboard and where the cereal goes on the layer is
    left to the subclass.
    """

    used_robot: type[AbstractRobot] = HSRB
    """
    The robot that puts the cereal away.
    """

    ros_node_name: str = "hsr_lab_cereal_shelving_demo"
    """
    Name of the node this demonstration registers.
    """

    executor_type: type[PlanExecutor] = KinematicallySimulatedPlanExecutor
    """
    The executor running the plan.
    """

    collision_avoidance: bool = True
    """
    Whether collision avoidance is added to every motion state chart of this run.
    """

    scene_joints_movable: bool = False
    """
    Whether the joints of the scene can move, see
    :attr:`RobotDemonstration.scene_joints_movable`.

    Held still, the cupboard's doors stay as wide open as :meth:`populate_scene` leaves
    them.
    """

    robot_start: HomogeneousTransformationMatrix = field(
        default_factory=lambda: HomogeneousTransformationMatrix.from_xyz_rpy(
            x=3.5, y=4.0, yaw=np.pi / 2
        )
    )
    """
    Where the HSR stands in the kitchen before the plan begins: in the room between the
    dining table and the cupboard.
    """

    cereal_start: SpotOnSurface = field(
        default_factory=lambda: SpotOnSurface(x=0.0, y=-0.425, yaw=np.pi / 2)
    )
    """
    Where the cereal stands on the dining table before the plan begins: in the middle of
    the short edge facing the room, its narrow side towards that edge.
    """

    milk_on_layer: SpotOnSurface | None = field(
        default_factory=lambda: SpotOnSurface(x=-0.1, y=0.0, yaw=0.0)
    )
    """
    Where a milk carton stands on the layer the cereal is put on, taking up the middle
    of its front; ``None`` leaves the layer empty.
    """

    target_layer_index: int = -2
    """
    Which of the cupboard's layers, ordered from the bottom up, the cereal is put on,
    counted as a Python list is indexed: -2 is the second last.
    """

    standing_distance: float = 0.7
    """
    How far the robot's base stands from what it reaches for in front of it, in meters.
    """

    friction_cone: mujoco.mjtCone = mujoco.mjtCone.mjCONE_ELLIPTIC
    """
    The friction cone the contacts use: the elliptic cone is the exact one, where the
    default pyramid only approximates it and lets a held box creep between the fingers.
    """

    impedance_ratio: float = 2.0
    """
    How much harder sliding is than pressing in: MuJoCo's own guidance for grasping with
    an elliptic cone.
    """

    no_slip_iterations: int = 10
    """
    Passes spent removing the slip soft contacts leave, so a held box stays where the
    fingers hold it.
    """

    integrator: mujoco.mjtIntegrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    """
    The numerical integrator the physics steps with.
    """

    constraint_jacobian: mujoco.mjtJacobian = mujoco.mjtJacobian.mjJAC_SPARSE
    """
    Whether the physics keeps the constraint Jacobian sparse or dense.
    """

    external_collision_distance_factor: float = 0.5
    """
    The share of the HSR's own buffer zone and violated distances to everything around
    it that the robot keeps in this demonstration; its distances to itself stay as they
    are.
    """

    def scene_specification(self) -> WorldSpecification:
        return WorldSpecification(world_source=KitchenEnvironment())

    def robot_specification(self) -> RobotSpecification:
        return RobotSpecification(
            semantic_annotation_type=self.used_robot,
            odometry_T_robot_start=self.robot_start,
        )

    def is_scene_populated(self, world: World) -> bool:
        return world.is_kinematic_structure_entity_in_world_by_name(SceneBody.CEREAL)

    def populate_scene(self, world: World) -> None:
        """
        Stand the cereal on the dining table, open the cupboard's doors wide, and stand
        the milk on the target layer, both free to be picked up, see
        :meth:`RobotDemonstration.populate_scene`.
        """
        table = world.get_semantic_annotation_by_name(SceneBody.DINING_TABLE).root
        self.cereal_start.spawn_object(
            specification=Cereal.get_annotation_specification(
                name=SceneBody.CEREAL,
                root_specification=BodySpecification.mesh(
                    SceneBody.CEREAL,
                    str(SceneFile.CEREAL),
                    connection_specification=Connection6DoFSpecification(),
                ),
            ),
            surface=table,
        )
        cupboard = world.get_semantic_annotation_by_name(SceneBody.CUPBOARD)
        for door in cupboard.doors:
            # The kitchen builds its doors closed, at zero.
            limits = door.movable_joint.dof.limits
            door.movable_joint.position = max(
                limits.lower.position, limits.upper.position, key=abs
            )
        layer = self.find_target_layer(cabinet=cupboard)
        with world.modify_world():
            layer.calculate_supporting_surface()
        if self.milk_on_layer is None:
            return
        milk = self.milk_on_layer.spawn_object(
            specification=Milk.get_annotation_specification(
                name=SceneBody.MILK,
                root_specification=BodySpecification.mesh(
                    SceneBody.MILK,
                    str(SceneFile.MILK),
                    connection_specification=Connection6DoFSpecification(),
                ),
            ),
            surface=layer.root,
        )
        with world.modify_world():
            layer.add_object(milk)
            # Physics only lets a body hanging from the world's root move freely.
            world.move_branch(milk.root, world.root)

    def acquire_world(self) -> World:
        """
        Obtain the world as :meth:`RobotDemonstration.acquire_world` does, in which the
        whole HSR may touch the food throughout the run, as physics never counts a
        carried object as held, so avoiding the one in the hand would push the base away
        from it, the whole HSR may touch the kitchen's floors, and the HSR keeps
        :attr:`external_collision_distance_factor` of its distances to everything else.
        """
        world = super().acquire_world()
        [robot] = world.get_semantic_annotations_by_type(self.used_robot)
        with world.modify_world():
            world.collision_manager.add_ignore_collision_rule(
                AllowCollisionBetweenGroups(
                    body_group_a=robot.bodies_with_collision,
                    body_group_b=[
                        food.root
                        for food in world.get_semantic_annotations_by_type(Food)
                    ],
                )
            )
            world.collision_manager.add_ignore_collision_rule(
                AllowCollisionBetweenGroups(
                    body_group_a=robot.bodies_with_collision,
                    body_group_b=[
                        floor.root
                        for floor in world.get_semantic_annotations_by_type(Floor)
                    ],
                )
            )
            external_rules = [
                rule
                for rule in world.collision_manager.default_rules
                if isinstance(rule, AvoidExternalCollisions) and rule.robot is robot
            ]
            for rule in external_rules:
                world.collision_manager.add_default_rule(
                    replace(
                        rule,
                        buffer_zone_distance=rule.buffer_zone_distance
                        * self.external_collision_distance_factor,
                        violated_distance=rule.violated_distance
                        * self.external_collision_distance_factor,
                    )
                )
        return world

    def build_simulation(self, world: World) -> MujocoSim:
        """
        Build the physics of :meth:`RobotDemonstration.build_simulation` with the
        contacts of :attr:`friction_cone`, :attr:`impedance_ratio` and
        :attr:`no_slip_iterations`, stepping with :attr:`integrator` and
        :attr:`constraint_jacobian`.
        """
        return MujocoSim(
            world=world,
            headless=self.headless,
            cone=self.friction_cone,
            impratio=self.impedance_ratio,
            noslip_iterations=self.no_slip_iterations,
            integrator=self.integrator,
            jacobian=self.constraint_jacobian,
        )

    def build_context_extensions(self, world: World) -> list[ContextExtension]:
        return [
            RobotAccess(
                robot=world.get_semantic_annotations_by_type(self.used_robot)[0]
            )
        ]

    def build_statechart(self, context: StatechartContext) -> Statechart:
        """
        Run the steps of :meth:`create_steps` one after the other, see
        :meth:`RobotDemonstration.build_statechart`.
        """
        [arm] = context.require_extension(extension_type=RobotAccess).robot.all_arms
        statechart = Statechart(context=context)
        statechart.add_node(
            node=Sequence(nodes=self.create_steps(world=context.world, arm=arm))
        )
        return statechart

    def create_steps(self, *, world: World, arm: Arm) -> list[StatechartNode | Match]:
        """
        :param world: The world the plan is built in.
        :param arm: The arm that carries the objects.
        :return: The steps of the plan, in order: parking the arm and putting the cereal
            on the shelf.
        """
        return [
            ParkArmsAction(arms=[arm]),
            *self.create_cereal_shelving_steps(world=world, arm=arm),
        ]

    def create_cereal_shelving_steps(
        self, *, world: World, arm: Arm
    ) -> list[StatechartNode | Match]:
        """
        :param world: The world the plan is built in.
        :param arm: The arm that carries the cereal.
        :return: The steps taking the cereal from the table by the grasp closest to where
            the robot stands there, lining up with the cupboard, setting the cereal down
            by :meth:`create_cereal_placing_step`, and backing away from the cupboard.
        """
        cereal = world.get_semantic_annotation_by_name(SceneBody.CEREAL)
        taking_pose = self.compute_reaching_pose(target_pose=cereal.root.global_pose)
        [grasp] = GraspsByCloseness(
            graspable=cereal, standing_position=taking_pose, number_of_grasps=1
        )()
        lining_up_pose = self.compute_shelf_lining_up_pose(world=world)
        return [
            *self.create_taking_steps(standing_pose=taking_pose, grasp=grasp, arm=arm),
            NavigateAction(planar_goal_pose=lining_up_pose),
            NavigateAction(
                planar_goal_pose=self.compute_shelf_standing_pose(world=world)
            ),
            self.create_cereal_placing_step(world=world, grasp=grasp, arm=arm),
            ParkArmsAction(arms=[arm]),
            NavigateAction(planar_goal_pose=lining_up_pose),
        ]

    @abstractmethod
    def compute_shelf_lining_up_pose(self, *, world: World) -> Pose2D:
        """
        :param world: The world the plan is built in.
        :return: Where the robot's base lines up with the cupboard's opening, before
            driving in to put the cereal on the layer and after backing away again.
        """

    @abstractmethod
    def compute_shelf_standing_pose(self, *, world: World) -> Pose2D:
        """
        :param world: The world the plan is built in.
        :return: Where the robot's base stands to put the cereal on the layer.
        """

    @abstractmethod
    def create_cereal_placing_step(
        self, *, world: World, grasp: GraspCandidate, arm: Arm
    ) -> StatechartNode | Match:
        """
        :param world: The world the plan is built in.
        :param grasp: The grasp the cereal is held by.
        :param arm: The arm that holds the cereal.
        :return: The step setting the cereal down on the layer.
        """

    def create_taking_steps(
        self, *, standing_pose: Pose2D, grasp: GraspCandidate, arm: Arm
    ) -> list[StatechartNode]:
        """
        :param standing_pose: Where the robot's base stands at the table.
        :param grasp: The grasp the object is taken by.
        :param arm: The arm that takes the object.
        :return: The steps driving to ``standing_pose``, taking the object with the torso
            raised, and parking the arm with the torso lowered to carry it.
        """
        return [
            NavigateAction(planar_goal_pose=standing_pose),
            MoveTorsoAction(torso_state=TorsoState.HIGH),
            PickUpAction(grasp_candidate=grasp, arm=arm),
            ParkArmsAction(arms=[arm]),
            MoveTorsoAction(torso_state=TorsoState.LOW),
        ]

    def find_target_layer(self, *, cabinet: Cabinet) -> ShelfLayer:
        """
        :param cabinet: The cabinet whose layers are searched.
        :return: The layer of ``cabinet`` at :attr:`target_layer_index`, the layers
            ordered from the bottom up.
        """
        layers = sorted(
            cabinet.get_objects_of_type(ShelfLayer),
            key=lambda layer: float(layer.root.global_pose.z),
        )
        return layers[self.target_layer_index]

    def compute_reaching_pose(self, *, target_pose: Pose) -> Pose2D:
        """
        :param target_pose: What the robot reaches for, in the world frame.
        :return: Where the robot's base stands on the floor to reach ``target_pose``,
            :attr:`standing_distance` behind it along its x axis and facing along that
            axis.
        """
        return Pose2D.from_pose(
            (
                target_pose.homogeneous_matrix
                @ HomogeneousTransformationMatrix.from_xyz_rpy(
                    x=-self.standing_distance
                )
            ).pose
        )


@dataclass(kw_only=True)
class DynamicLabCerealShelvingDemonstration(LabCerealShelvingDemonstration):
    """
    Puts the cereal on the layer as :class:`LabCerealShelvingDemonstration` does,
    standing before the middle of the layer's front edge and setting the cereal down
    wherever there is room for it that the hand reaches through the opening.
    """

    shelf_standing_distance: float = 0.75
    """
    How far before the front edge of the layer the robot's base stands to put the cereal
    on it, in meters: far enough that the cereal in the parked hand stays in front of
    the open doors, which physics does not let collision avoidance see it hit.
    """

    shelf_lining_up_distance: float = 1.2
    """
    How far before the front edge of the layer the robot's base lines up with the
    opening, to drive in between the open doors from straight ahead, in meters.
    """

    candidates_to_try: int = 5
    """
    How many place poses are tried before the plan gives up.
    """

    def build_context_extensions(self, world: World) -> list[ContextExtension]:
        """
        Extends :meth:`LabCerealShelvingDemonstration.build_context_extensions` by a
        grounding that tries at most :attr:`candidates_to_try` candidates.
        """
        return [
            *super().build_context_extensions(world),
            StatementGrounding(candidates_to_try=self.candidates_to_try),
        ]

    def find_layer_front(self, *, world: World) -> LayerFront:
        """
        :param world: The world the plan is built in.
        :return: The front of the cupboard's layer at :attr:`target_layer_index`.
        """
        cupboard = world.get_semantic_annotation_by_name(SceneBody.CUPBOARD)
        return LayerFront(
            layer=self.find_target_layer(cabinet=cupboard), cabinet=cupboard
        )

    def compute_shelf_lining_up_pose(self, *, world: World) -> Pose2D:
        return self.find_layer_front(world=world).compute_standing_pose(
            distance=self.shelf_lining_up_distance
        )

    def compute_shelf_standing_pose(self, *, world: World) -> Pose2D:
        return self.find_layer_front(world=world).compute_standing_pose(
            distance=self.shelf_standing_distance
        )

    def create_cereal_placing_step(
        self, *, world: World, grasp: GraspCandidate, arm: Arm
    ) -> Match:
        """
        Sets the cereal down at the first of the :class:`PlacePosesOnShelfLayer` that
        succeeds, see :meth:`LabCerealShelvingDemonstration.create_cereal_placing_step`.
        """
        return a(PlaceAction)(
            arm=arm,
            graspable=grasp.graspable,
            goal_pose=variable(
                Pose,
                domain=PlacePosesOnShelfLayer(
                    front=self.find_layer_front(world=world), grasp=grasp
                ),
            ),
        )


def main(
    executor_type: type[PlanExecutor] = PhysicallySimulatedPlanExecutor,
    collision_avoidance: bool = False,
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
    :return: The world the cereal was put away in.
    """
    return DynamicLabCerealShelvingDemonstration(
        executor_type=executor_type,
        collision_avoidance=collision_avoidance,
        debug=debug,
        headless=headless,
    ).run()


if __name__ == "__main__":
    main()
