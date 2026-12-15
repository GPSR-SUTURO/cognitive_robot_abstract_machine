"""
What the lab demonstrations of this folder share: the files and names of their scene,
fixed poses, where objects stand on surfaces, and where on a shelf layer a held object
can be set down.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from enum import StrEnum
from pathlib import Path

import numpy as np
from krrood.patterns.path_enumeration import PathEnumeration
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix,
    Pose,
    Pose2D,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    ShelfLayer,
)
from semantic_digital_twin.world_description.contact import ContactParameters
from typing_extensions import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
    from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
    from semantic_digital_twin.semantic_annotations.semantic_annotations import Cabinet
    from semantic_digital_twin.specifications.semantic_annotations import (
        SemanticAnnotationWithRootSpecification,
    )
    from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox
    from semantic_digital_twin.world import World
    from semantic_digital_twin.world_description.world_entity import Body
    from typing_extensions import Iterator

# %% the scene


class SceneFile(PathEnumeration):
    """
    The files the objects of the scene are built from, under the coraplex resources.
    """

    CEREAL = (
        Path(__file__).resolve().parents[3]
        / "resources"
        / "objects"
        / "breakfast_cereal.stl"
    )
    """
    The mesh of the cereal box.
    """

    MILK = Path(__file__).resolve().parents[3] / "resources" / "objects" / "milk.stl"
    """
    The mesh of the milk carton.
    """


class SceneBody(StrEnum):
    """
    The names of the scene's bodies and annotations the demonstration acts on.
    """

    CEREAL = "cereal"
    """
    The cereal box the plan puts away, which marks whether the scene was already
    populated.
    """

    MILK = "milk"
    """
    The milk carton standing on the layer the cereal is put on.
    """

    DINING_TABLE = "dining_table"
    """
    The table the cereal is taken from, across the room from the cupboard.
    """

    CUPBOARD = "cupboard"
    """
    The cupboard whose layer the cereal is put on.
    """


# %% the scene of throwing the chips away


class TidyUpBody(StrEnum):
    """
    The names of the scene's bodies and annotations throwing the chips away acts on
    beyond those of :class:`SceneBody`.
    """

    CHIPS = "chips"
    """
    The chips can standing beside the cereal, which the plan throws away.
    """

    TRASH_CAN = "trash_can"
    """
    The trash can the chips are dropped into.
    """


@dataclass(kw_only=True)
class CylinderSize:
    """
    The size of an upright cylinder.
    """

    diameter: float
    """
    The diameter of the cylinder, in meters.
    """

    height: float
    """
    The height of the cylinder, in meters.
    """


# %% a fixed pose in the world


@dataclass(kw_only=True)
class FixedPose:
    """
    A pose given by fixed coordinates in the frame of the world's root, upright and
    turned only about the vertical.
    """

    x: float
    """
    The position along the world's x axis, in meters.
    """

    y: float
    """
    The position along the world's y axis, in meters.
    """

    z: float = 0.0
    """
    The height above the world's root, in meters.
    """

    yaw: float = 0.0
    """
    Which way the pose faces, about the world's z axis.
    """

    def to_pose(self, *, world: World) -> Pose:
        """
        :param world: The world whose root the coordinates are given in.
        :return: This pose in the frame of the root of ``world``.
        """
        return Pose.from_xyz_rpy(
            x=self.x, y=self.y, z=self.z, yaw=self.yaw, reference_frame=world.root
        )

    def to_planar_pose(self, *, world: World) -> Pose2D:
        """
        :param world: The world whose root the coordinates are given in.
        :return: This pose on the floor, in the frame of the root of ``world``, without
            its height.
        """
        return Pose2D.from_xy_yaw(
            x=self.x, y=self.y, yaw=self.yaw, reference_frame=world.root
        )


# %% a spot on a surface


@dataclass(kw_only=True)
class SpotOnSurface:
    """
    A spot on the top of a horizontal surface where an object stands upright, in the
    frame of the surface's body.
    """

    x: float
    """
    Where the object stands along the x axis of the surface's body, in meters.
    """

    y: float
    """
    Where the object stands along the y axis of the surface's body, in meters.
    """

    yaw: float
    """
    Which way the object faces, about the z axis of the surface's body.
    """

    def compute_resting_pose(self, *, surface: Body, body: Body) -> Pose:
        """
        :param surface: The body whose top the object stands on.
        :param body: The body of the object.
        :return: The pose of ``body`` in the frame of ``surface`` at which its lowest
            point rests on the top of ``surface``.
        """
        surface_box = surface.collision.as_bounding_box_collection_in_frame(
            surface
        ).bounding_box()
        body_box = body.collision.as_bounding_box_collection_in_frame(
            body
        ).bounding_box()
        return Pose.from_xyz_rpy(
            x=self.x,
            y=self.y,
            z=surface_box.max_z - body_box.min_z,
            yaw=self.yaw,
            reference_frame=surface,
        )

    def spawn_object(
        self,
        *,
        specification: SemanticAnnotationWithRootSpecification,
        surface: Body,
        clearance: float = 0.0,
    ) -> HasRootBody:
        """
        :param specification: The object to spawn, its root free to move.
        :param surface: The body whose top the object stands on.
        :param clearance: How far above resting on ``surface`` the object starts, in
            meters, for it to settle onto ``surface`` in physics.
        :return: The object, spawned standing on ``surface`` at this spot, with the
            contacts a gripper holds it by.
        """
        world = surface._world
        standing_object = specification.spawn(world)
        ContactParameters.create_for_grasped_object().apply_to([standing_object.root])
        resting_pose = self.compute_resting_pose(
            surface=surface, body=standing_object.root
        )
        standing_object.root.parent_connection.origin = world.transform(
            (
                HomogeneousTransformationMatrix.from_xyz_rpy(
                    z=clearance, reference_frame=surface
                )
                @ resting_pose.homogeneous_matrix
            ).pose,
            world.root,
        ).homogeneous_matrix
        return standing_object


# %% the outline of a body on a surface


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


# %% the front of a shelf layer


@dataclass(kw_only=True)
class LayerFront:
    """
    The front of a shelf layer in a cabinet, the edge of the layer the cabinet's opening
    exposes, in the frame of the layer's supporting surface.

    The layer's supporting surface has to be calculated beforehand.

    .. note::
        Its geometry is computed once, from the world as it is when first read, so a
        front is built anew whenever the layer or the cabinet may have moved.
    """

    layer: ShelfLayer
    """
    The layer things are put on.
    """

    cabinet: Cabinet
    """
    The cabinet holding :attr:`layer`, whose opening the hand reaches in through.
    """

    @cached_property
    def surface_box(self) -> VolumetricBoundingBox:
        """
        The bounding box of the layer's supporting surface, in its own frame.
        """
        surface = self.layer.supporting_surface
        return surface.area.as_bounding_box_collection_in_frame(surface).bounding_box()

    @cached_property
    def inward_direction(self) -> NDArray[np.float64]:
        """
        The horizontal unit vector from the opening into the cabinet.
        """
        world = self.layer._world
        opening = world.transform(
            self.cabinet.hole_direction, self.layer.supporting_surface
        ).to_np()[:2]
        return -opening / np.linalg.norm(opening)

    @cached_property
    def sideways_direction(self) -> NDArray[np.float64]:
        """
        The horizontal unit vector along the front edge.
        """
        inward_x, inward_y = self.inward_direction
        return np.array([-inward_y, inward_x])

    @cached_property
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


# %% the way a hand holds an object


@dataclass(kw_only=True)
class GraspApproach:
    """
    The direction a grasp approaches the object it is on, seen from above.
    """

    grasp: GraspCandidate
    """
    The grasp the object is held by.
    """

    def compute_object_yaw(self, *, approach_yaw: float) -> float:
        """
        :param approach_yaw: The way the hand is to point, about the vertical.
        :return: How the object is turned about the vertical, in the frame of
            ``approach_yaw``, for the hand holding it by :attr:`grasp` to point that way.
        """
        approach_x, approach_y = self.grasp.grasp_pose.to_np()[:2, 0]
        return float(approach_yaw - np.arctan2(approach_y, approach_x))


# %% where on the layer a held object can be put


@dataclass(kw_only=True)
class PlacePosesOnShelfLayer(Iterable[Pose]):
    """
    The poses at which a held object can be set down on a shelf layer: on free space of
    the layer and wholly on it, turned so that the hand holding it points into the
    cabinet, and reached through the opening without passing over anything on the layer.

    The pose nearest the middle of the front edge comes first.
    """

    front: LayerFront
    """
    The front of the layer the object is put on.
    """

    grasp: GraspCandidate
    """
    The grasp the object is held by.
    """

    finger_clearance: float = 0.03
    """
    How much room the way in keeps free to either side of the object, for the fingers
    holding it, in meters.
    """

    number_of_samples: int = 2000
    """
    How many points of the layer's free surface are sampled at most.
    """

    def __iter__(self) -> Iterator[Pose]:
        """
        :return: The place poses, the one nearest the middle of the front edge first.

        .. warning::
            Must stay a generator, so nothing is sampled before the first ``next``:
            EQL's ``variable`` calls :func:`iter` on its domain while the plan is built.
        """
        layer = self.front.layer
        surface = layer.supporting_surface
        world = surface._world
        held_body = self.grasp.graspable.root
        held_box = held_body.collision.as_bounding_box_collection_in_frame(
            held_body
        ).bounding_box()
        held_footprint = Footprint.from_bounding_box(box=held_box)
        yaw = self.held_object_yaw
        occupants = [
            Footprint.from_bounding_box(
                box=occupant.root.collision.as_bounding_box_collection_in_frame(
                    surface
                ).bounding_box()
            )
            for occupant in layer.objects
        ]
        free_points = layer.sample_points_from_surface(
            body_to_sample_for=self.grasp.graspable, amount=self.number_of_samples
        )
        positions = sorted(
            (point.to_np()[:2] for point in free_points),
            key=lambda position: float(np.linalg.norm(position - self.front.middle)),
        )
        for position in positions:
            footprint = held_footprint.turned_and_moved(yaw=yaw, position=position)
            if not footprint.is_contained_in(
                box=self.front.surface_box
            ) or self.is_way_in_blocked(footprint=footprint, occupants=occupants):
                continue
            yield world.transform(
                Pose.from_xyz_rpy(
                    x=position[0],
                    y=position[1],
                    z=self.front.surface_box.max_z - held_box.min_z,
                    yaw=yaw,
                    reference_frame=surface,
                ),
                world.root,
            )

    @property
    def held_object_yaw(self) -> float:
        """
        How the held object is turned about the vertical of the layer's supporting
        surface for the hand holding it by :attr:`grasp` to point into the cabinet.
        """
        inward_x, inward_y = self.front.inward_direction
        return GraspApproach(grasp=self.grasp).compute_object_yaw(
            approach_yaw=float(np.arctan2(inward_y, inward_x))
        )

    def is_way_in_blocked(
        self, *, footprint: Footprint, occupants: list[Footprint]
    ) -> bool:
        """
        :param footprint: Where the object would stand on the layer.
        :param occupants: Where everything already on the layer stands.
        :return: Whether an occupant stands between ``footprint`` and the front edge,
            within :attr:`finger_clearance` of the way the object is carried in.
        """
        middle = self.front.middle
        sideways = footprint.projected_extent(
            direction=self.front.sideways_direction, origin=middle
        )
        depth = footprint.projected_extent(
            direction=self.front.inward_direction, origin=middle
        )
        return any(
            sideways.overlaps(
                other=occupant.projected_extent(
                    direction=self.front.sideways_direction, origin=middle
                ),
                clearance=self.finger_clearance,
            )
            and occupant.projected_extent(
                direction=self.front.inward_direction, origin=middle
            ).nearest
            < depth.nearest
            for occupant in occupants
        )
