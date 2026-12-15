"""
Picking objects up and putting them down for the steps of a plan: from where the robot
reaches them, on a shelf layer through the opening of the cabinet holding it, and into a
trash can.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

import numpy as np
from typing_extensions import TYPE_CHECKING, Iterable

from coraplex.locations.locations import ReachabilityLocation
from coraplex.plans.context_extensions import RobotAccess
from coraplex.querying.grasp_closeness import GraspsByCloseness
from coraplex.robot_plans.actions.composite.transporting import (
    ManipulationAtStandingPoseAction,
    MoveAndPickUpAction,
    MoveAndPlaceAction,
)
from coraplex.robot_plans.actions.core.placing import YawKeepingPlaceAction
from coraplex.robot_plans.exceptions import NoGraspFitsGripper, NoStandingPoseOnFloor
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix,
    Pose,
    Pose2D,
)
from semantic_digital_twin.reasoning.predicates import OverFloorPlan
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Cabinet,
    Floor,
    ShelfLayer,
)

if TYPE_CHECKING:
    from cramph.context import StatechartContext
    from numpy.typing import NDArray
    from semantic_digital_twin.robots.robot_parts import Arm
    from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
    from semantic_digital_twin.semantic_annotations.semantic_annotations import (
        TrashCan,
    )
    from semantic_digital_twin.world import World
    from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox
    from semantic_digital_twin.world_description.world_entity import (
        SemanticAnnotation,
    )
    from typing_extensions import Iterator


# %% The outline of a body on a surface


@dataclass(kw_only=True)
class Extent:
    """
    The stretch something covers along one horizontal direction.
    """

    nearest: float
    """
    The smallest distance it reaches along the direction, in meters.
    """

    farthest: float
    """
    The largest distance it reaches along the direction, in meters.
    """

    def overlaps(self, *, other: Extent, clearance: float) -> bool:
        """
        :param other: Another stretch along the same direction.
        :param clearance: How far this stretch is widened on both sides, in meters.
        :return: Whether the widened stretch and ``other`` share a part.
        """
        return (
            self.nearest - clearance < other.farthest
            and other.nearest < self.farthest + clearance
        )


@dataclass(kw_only=True)
class Footprint:
    """
    The outline of a body seen from above: the corners of its bounding box, in the frame
    of the surface it stands on.
    """

    corners: NDArray[np.float64]
    """
    The four corners, one per row, as their x and y.
    """

    @classmethod
    def from_bounding_box(cls, *, box: VolumetricBoundingBox) -> Footprint:
        """
        :param box: A bounding box, in the frame the footprint is given in.
        :return: The outline of ``box`` seen from above.
        """
        return cls(
            corners=np.array(
                [
                    [box.min_x, box.min_y],
                    [box.min_x, box.max_y],
                    [box.max_x, box.min_y],
                    [box.max_x, box.max_y],
                ],
                dtype=float,
            )
        )

    def turned_and_moved(
        self, *, yaw: float, position: NDArray[np.float64]
    ) -> Footprint:
        """
        :param yaw: How far the outline is turned about its origin.
        :param position: Where the origin of the outline is put.
        :return: This outline, turned by ``yaw`` and moved to ``position``.
        """
        cosine, sine = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[cosine, -sine], [sine, cosine]])
        return Footprint(corners=self.corners @ rotation.T + position)

    def projected_extent(
        self, *, direction: NDArray[np.float64], origin: NDArray[np.float64]
    ) -> Extent:
        """
        :param direction: A horizontal unit vector.
        :param origin: The point the distances along ``direction`` are measured from.
        :return: The stretch this outline covers along ``direction``.
        """
        distances = (self.corners - origin) @ direction
        return Extent(nearest=float(distances.min()), farthest=float(distances.max()))

    def is_contained_in(self, *, box: VolumetricBoundingBox) -> bool:
        """
        :param box: A bounding box in the frame of this outline.
        :return: Whether every corner of this outline lies over ``box``.
        """
        x, y = self.corners.T
        return bool(
            np.all(
                (box.min_x <= x)
                & (x <= box.max_x)
                & (box.min_y <= y)
                & (y <= box.max_y)
            )
        )


# %% The front of a shelf layer


@dataclass(kw_only=True)
class LayerFront:
    """
    The front of a shelf layer in a cabinet, the edge of the layer the cabinet's opening
    exposes, in the frame of the layer's supporting surface.

    The layer's supporting surface has to be calculated beforehand.
    """

    layer: ShelfLayer
    """
    The layer things are put on.
    """

    cabinet: Cabinet
    """
    The cabinet holding :attr:`layer`, whose opening the hand reaches in through.
    """

    @classmethod
    def find_in_cabinets(
        cls, *, world: World, location_type: type[SemanticAnnotation]
    ) -> list[LayerFront]:
        """
        Calculates the supporting surface of each of these layers that lacks one.

        :param world: The world holding the cabinets.
        :param location_type: The kind of place a step names.
        :return: The fronts of the shelf layers of the cabinets of ``location_type``, or
            of the shelf layers of that kind a cabinet holds; cabinet by cabinet, each
            one's layers from the lowest up.
        """
        fronts = [
            cls(layer=layer, cabinet=cabinet)
            for cabinet in world.get_semantic_annotations_by_type(Cabinet)
            for layer in sorted(
                cabinet.get_objects_of_type(ShelfLayer),
                key=lambda layer: float(layer.root.global_pose.z),
            )
            if isinstance(cabinet, location_type) or isinstance(layer, location_type)
        ]
        layers_without_surface = [
            front.layer for front in fronts if front.layer.supporting_surface is None
        ]
        if layers_without_surface:
            with world.modify_world():
                for layer in layers_without_surface:
                    layer.calculate_supporting_surface()
        return fronts

    @property
    def surface_box(self) -> VolumetricBoundingBox:
        """
        The bounding box of the layer's supporting surface, in its own frame.
        """
        surface = self.layer.supporting_surface
        return surface.area.as_bounding_box_collection_in_frame(surface).bounding_box()

    @property
    def inward_direction(self) -> NDArray[np.float64]:
        """
        The horizontal unit vector from the opening into the cabinet.
        """
        world = self.layer._world
        opening = world.transform(
            self.cabinet.hole_direction, self.layer.supporting_surface
        ).to_np()[:2]
        return -opening / np.linalg.norm(opening)

    @property
    def sideways_direction(self) -> NDArray[np.float64]:
        """
        The horizontal unit vector along the front edge.
        """
        inward_x, inward_y = self.inward_direction
        return np.array([-inward_y, inward_x])

    @property
    def middle(self) -> NDArray[np.float64]:
        """
        The middle of the front edge.
        """
        box = self.surface_box
        center = np.array([(box.min_x + box.max_x) / 2, (box.min_y + box.max_y) / 2])
        depth = Footprint.from_bounding_box(box=box).projected_extent(
            direction=self.inward_direction, origin=center
        )
        return center + depth.nearest * self.inward_direction

    @property
    def middle_pose(self) -> Pose:
        """
        The middle of the front edge, on top of the layer's supporting surface.
        """
        x, y = self.middle
        return Pose.from_xyz_rpy(
            x=x,
            y=y,
            z=self.surface_box.max_z,
            reference_frame=self.layer.supporting_surface,
        )

    def compute_standing_pose(self, *, distance: float) -> Pose2D:
        """
        :param distance: How far the robot's base stands before the front edge, in
            meters.
        :return: Where the robot's base stands on the floor, ``distance`` before the
            middle of the front edge and facing into the cabinet, in the world frame.
        """
        surface = self.layer.supporting_surface
        world = surface._world
        x, y = self.middle - distance * self.inward_direction
        inward_x, inward_y = self.inward_direction
        return Pose2D.from_pose(
            world.transform(
                Pose.from_xyz_rpy(
                    x=x,
                    y=y,
                    yaw=float(np.arctan2(inward_y, inward_x)),
                    reference_frame=surface,
                ),
                world.root,
            )
        )


# %% Where on shelf layers a held object can be put


@dataclass(kw_only=True)
class PlacePosesOnShelfLayers(Iterable[Pose]):
    """
    The poses at which a held object can be let go of over shelf layers: over free space
    of a layer and wholly over it, :attr:`release_height` above it, turned so that the
    hand holding it points into the cabinet, and reached through the opening without
    passing over anything on the layer.

    The layers are taken in the order of :attr:`fronts`, and on each layer the pose
    nearest the middle of its front edge comes first.
    """

    fronts: list[LayerFront]
    """
    The fronts of the layers the object is put on.
    """

    held_object: IsGraspable
    """
    The object put down.
    """

    arm: Arm
    """
    The arm holding :attr:`held_object`, whose grasp on it decides how it is turned.
    """

    release_height: float
    """
    How far above the layer the lowest point of the object is let go, in meters.
    """

    finger_clearance: float = 0.03
    """
    How much room the way in keeps free to either side of the object, for the fingers
    holding it, in meters.
    """

    number_of_samples: int = 2000
    """
    How many points of a layer's free surface are sampled at most.
    """

    def __iter__(self) -> Iterator[Pose]:
        """
        :return: The place poses, read from the grasp :attr:`arm` has on
            :attr:`held_object` when the first one is asked for.

        .. warning::
            Must stay a generator, so nothing is sampled before the first ``next``:
            EQL's ``variable`` calls :func:`iter` on its domain while the plan is built,
            before the object is picked up.
        """
        for front in self.fronts:
            yield from self.place_poses_on(front=front)

    def place_poses_on(self, *, front: LayerFront) -> Iterator[Pose]:
        """
        :param front: The front of the layer the object is put on.
        :return: The place poses on the layer of ``front``, the one nearest the middle
            of its front edge first, in the world frame.
        """
        layer = front.layer
        surface = layer.supporting_surface
        world = surface._world
        held_body = self.held_object.root
        held_box = held_body.collision.as_bounding_box_collection_in_frame(
            held_body
        ).bounding_box()
        held_footprint = Footprint.from_bounding_box(box=held_box)
        yaw = self.compute_held_object_yaw(front=front)
        occupants = [
            Footprint.from_bounding_box(
                box=occupant.root.collision.as_bounding_box_collection_in_frame(
                    surface
                ).bounding_box()
            )
            for occupant in layer.objects
        ]
        free_points = layer.sample_points_from_surface(
            body_to_sample_for=self.held_object, amount=self.number_of_samples
        )
        positions = sorted(
            (point.to_np()[:2] for point in free_points),
            key=lambda position: float(np.linalg.norm(position - front.middle)),
        )
        for position in positions:
            footprint = held_footprint.turned_and_moved(yaw=yaw, position=position)
            if not footprint.is_contained_in(
                box=front.surface_box
            ) or self.is_way_in_blocked(
                front=front, footprint=footprint, occupants=occupants
            ):
                continue
            yield world.transform(
                Pose.from_xyz_rpy(
                    x=position[0],
                    y=position[1],
                    z=front.surface_box.max_z - held_box.min_z + self.release_height,
                    yaw=yaw,
                    reference_frame=surface,
                ),
                world.root,
            )

    def compute_held_object_yaw(self, *, front: LayerFront) -> float:
        """
        :param front: The front of the layer the object is put on.
        :return: How the held object is turned about the vertical of the layer's
            supporting surface for the hand holding it, as it holds it now, to point into
            the cabinet.
        """
        inward_x, inward_y = front.inward_direction
        approach_x, approach_y = self.arm.end_effector.held_body_T_grasp.to_np()[:2, 0]
        return float(
            np.arctan2(inward_y, inward_x) - np.arctan2(approach_y, approach_x)
        )

    def is_way_in_blocked(
        self,
        *,
        front: LayerFront,
        footprint: Footprint,
        occupants: list[Footprint],
    ) -> bool:
        """
        :param front: The front of the layer the object is put on.
        :param footprint: Where the object would stand on the layer.
        :param occupants: Where everything already on the layer stands.
        :return: Whether an occupant stands between ``footprint`` and the front edge,
            within :attr:`finger_clearance` of the way the object is carried in.
        """
        middle = front.middle
        sideways = footprint.projected_extent(
            direction=front.sideways_direction, origin=middle
        )
        depth = footprint.projected_extent(
            direction=front.inward_direction, origin=middle
        )
        return any(
            sideways.overlaps(
                other=occupant.projected_extent(
                    direction=front.sideways_direction, origin=middle
                ),
                clearance=self.finger_clearance,
            )
            and occupant.projected_extent(
                direction=front.inward_direction, origin=middle
            ).nearest
            < depth.nearest
            for occupant in occupants
        )


# %% Manipulating at a reachable standing pose


@dataclass(kw_only=True)
class ManipulationPlanner:
    """
    Plans picking objects up and putting them down from where the robot of a plan can
    reach them, with the robot's first arm.
    """

    context: StatechartContext
    """
    The context of the plan, whose robot manipulates the objects.
    """

    obstacle_clearance: float
    """
    How much further than its radius the base keeps away from the furniture on the way
    to an object, in meters.
    """

    shelf_standing_distance: float = 0.75
    """
    How far before the front edge of a shelf layer the robot's base stands to put an
    object on it, in meters: far enough that the object in the parked hand stays in
    front of the open doors, which physics does not let collision avoidance see it hit.
    """

    release_height: float = 0.02
    """
    How far above where a placed object would rest its lowest point is let go, in
    meters, so that the object touching down early does not stop the hand short of the
    pose at which the gripper opens.
    """

    @property
    def arm(self) -> Arm:
        """
        :return: The arm the robot manipulates with: its first one.
        """
        return self.context.require_extension(
            extension_type=RobotAccess
        ).robot.all_arms[0]

    def pick_up(self, graspable: IsGraspable) -> ManipulationAtStandingPoseAction:
        """
        :param graspable: The object to pick up.
        :return: A pick-up that drives to the standing pose closest to the object the
            reachability costmap offers, and takes the object by the grasp closest to the
            robot standing there that the gripper opens wide enough for.
        :raises NoGraspFitsGripper: If every grasp is wider than the gripper opens.
        """
        arm = self.arm
        standing_pose = self.standing_pose_on_floor(
            ReachabilityLocation(
                target_pose=Pose(reference_frame=graspable.root),
                arm=arm,
                context=self.context,
                obstacle_clearance=self.obstacle_clearance,
            )
        )
        grasps_closest_first = GraspsByCloseness(
            graspable=graspable, standing_position=standing_pose, number_of_grasps=None
        )()
        fitting_grasp = next(
            (
                grasp
                for grasp in grasps_closest_first
                if grasp.width_along_closing_axis
                <= arm.end_effector.separation_when_open
            ),
            None,
        )
        if fitting_grasp is None:
            raise NoGraspFitsGripper(graspable=graspable, gripper=arm.end_effector)
        return ManipulationAtStandingPoseAction(
            standing_pose=standing_pose,
            manipulated_location=Pose(reference_frame=graspable.root),
            manipulation=MoveAndPickUpAction.from_standing_position(
                standing_position=standing_pose, grasp=fitting_grasp, arm=arm
            ),
            arm=arm,
            manipulated_object=graspable,
            obstacle_clearance=self.obstacle_clearance,
        )

    def place(
        self, held_object: IsGraspable, target_location: Pose
    ) -> ManipulationAtStandingPoseAction:
        """
        :param held_object: The object to put down, held by :attr:`arm`.
        :param target_location: Where the object is to rest.
        :return: A placing that carries the object to the standing pose closest to
            ``target_location`` the reachability costmap offers and lets go of it
            :attr:`release_height` above there, turned as it is held.
        """
        arm = self.arm
        standing_pose = self.standing_pose_on_floor(
            ReachabilityLocation(
                target_pose=target_location,
                arm=arm,
                context=self.context,
                obstacle_clearance=self.obstacle_clearance,
            )
        )
        world = self.context.world
        release_pose = (
            HomogeneousTransformationMatrix.from_xyz_rpy(
                z=self.release_height, reference_frame=world.root
            )
            @ world.transform(target_location, world.root).homogeneous_matrix
        ).pose
        return ManipulationAtStandingPoseAction(
            standing_pose=standing_pose,
            manipulated_location=target_location,
            manipulation=MoveAndPlaceAction.from_standing_position(
                standing_position=standing_pose,
                graspable=held_object,
                goal_pose=release_pose,
                arm=arm,
                place_type=YawKeepingPlaceAction,
            ),
            arm=arm,
            manipulated_object=held_object,
            obstacle_clearance=self.obstacle_clearance,
        )

    def place_on_shelf_layers(
        self, held_object: IsGraspable, fronts: list[LayerFront]
    ) -> ManipulationAtStandingPoseAction:
        """
        :param held_object: The object to put down, held by :attr:`arm`.
        :param fronts: The fronts of shelf layers of one cabinet, the layer to try first
            first.
        :return: A placing that carries the object to :attr:`shelf_standing_distance`
            before the front of the first layer, facing into the cabinet, and sets it
            down at the first of the :class:`PlacePosesOnShelfLayers` that succeeds.
        """
        arm = self.arm
        first_front = fronts[0]
        standing_pose = first_front.compute_standing_pose(
            distance=self.shelf_standing_distance
        )
        front_middle = first_front.middle_pose
        return ManipulationAtStandingPoseAction(
            standing_pose=standing_pose,
            manipulated_location=front_middle,
            manipulation=MoveAndPlaceAction.from_standing_position_and_goal_poses(
                standing_position=standing_pose,
                graspable=held_object,
                goal_poses=PlacePosesOnShelfLayers(
                    fronts=fronts,
                    held_object=held_object,
                    arm=arm,
                    release_height=self.release_height,
                ),
                look_target=front_middle,
                arm=arm,
            ),
            arm=arm,
            manipulated_object=held_object,
            obstacle_clearance=self.obstacle_clearance,
        )

    def drop_into_trash_can(
        self, held_object: IsGraspable, trash_can: TrashCan
    ) -> ManipulationAtStandingPoseAction:
        """
        :param held_object: The object to drop, held by :attr:`arm`.
        :param trash_can: The trash can to drop it into.
        :return: A placing, as :meth:`place` plans it, for the object to rest upright
            on the rim over the middle of the opening of ``trash_can``, so it is let go
            :attr:`release_height` above the rim.
        """
        world = self.context.world
        trash_can_box = trash_can.root.collision.as_bounding_box_collection_in_frame(
            trash_can.root
        ).bounding_box()
        held_box = held_object.root.collision.as_bounding_box_collection_in_frame(
            held_object.root
        ).bounding_box()
        resting_on_rim = world.transform(
            Pose.from_xyz_rpy(
                z=trash_can_box.max_z - held_box.min_z,
                reference_frame=trash_can.root,
            ),
            world.root,
        )
        return self.place(held_object, resting_on_rim)

    def standing_pose_on_floor(self, location: ReachabilityLocation) -> Pose2D:
        """
        :param location: Where the robot can stand to reach its target.
        :return: Of the candidates of ``location`` that lie over a floor, the one closest
            to the target, so the arm reaches straight for it.
        :raises NoStandingPoseOnFloor: If no candidate lies over a floor.
        """
        world = self.context.world
        floors = world.get_semantic_annotations_by_type(Floor)
        candidates_over_floor = [
            candidate
            for candidate in location
            if any(
                OverFloorPlan(pose=candidate.pose, floor=floor.root)()
                for floor in floors
            )
        ]
        if not candidates_over_floor:
            raise NoStandingPoseOnFloor(target_pose=location.target_pose)
        world_P_target = world.transform(location.target_pose, world.root).position
        return min(
            candidates_over_floor,
            key=lambda candidate: np.linalg.norm(
                world.transform(candidate.pose, world.root).position.to_np()[:2]
                - world_P_target.to_np()[:2]
            ),
        )
