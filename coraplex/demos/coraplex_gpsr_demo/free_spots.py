"""
Where on the top of a piece of furniture there is space to put an object down.
"""

from __future__ import annotations

# %% import
from dataclasses import dataclass

import numpy
from krrood_spatial_math.spatial_types import (
    Point3,
    Pose,
)
from scipy.ndimage import minimum_filter
from semantic_digital_twin.semantic_annotations.mixins import (
    HasCounterTop,
    HasRootBody,
    HasSupportingSurface,
)
from semantic_digital_twin.spatial_computations.raytracer import RayTracer
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox


# %% tops
def find_supporting_surface(*, location: HasRootBody) -> HasSupportingSurface | None:
    """
    :param location: A piece of furniture.
    :return: The part of it that objects stand on, which is its counter top if it has
        one, or None if nothing can stand on it.
    """
    if isinstance(location, HasCounterTop) and location.counter_top is not None:
        return location.counter_top
    if isinstance(location, HasSupportingSurface):
        return location
    return None


def create_upright_pose(*, placed_object: HasRootBody, spot: Point3) -> Pose:
    """
    :param placed_object: The object to stand up.
    :param spot: The place on a top, in the frame of the world root.
    :return: The pose of the root of the object at which it stands upright with the
        middle of its underside on the spot, turned like the world root.
    """
    box = placed_object.root.collision.as_bounding_box_collection_in_frame(
        placed_object.root
    ).bounding_box()
    return Pose.from_xyz_rpy(
        x=float(spot.x - box.center.x),
        y=float(spot.y - box.center.y),
        z=float(spot.z - box.min_z),
        reference_frame=spot.reference_frame,
    )


# %% free spots
@dataclass(kw_only=True)
class FreeSpotFinder:
    """
    Finds the places on top of a surface where an object stands clear of the edge and of
    everything that is there already.
    """

    surface: HasSupportingSurface
    """
    The surface to put objects on.
    """

    margin: float = 0.04
    """
    The gap between the object and the edge or the things around it, in meters.
    """

    spacing: float = 0.02
    """
    The distance between neighbouring places that are looked at, in meters.
    """

    height_tolerance: float = 0.01
    """
    How far the top may lie below its highest point and still be level, in meters.
    """

    clear_height: float = 0.4
    """
    The height above the top that has to be empty, in meters.
    """

    @property
    def top_box(self) -> VolumetricBoundingBox:
        """
        The box around the top in the frame of the world root.
        """
        top = (
            self.surface.root.collision
            if self.surface.supporting_surface is None
            else self.surface.supporting_surface.area
        )
        return top.as_bounding_box_collection_in_frame(
            self.surface.root._world.root
        ).bounding_box()

    def find_spots(
        self, *, placed_object: HasRootBody, close_to: Point3
    ) -> list[Point3]:
        """
        :param placed_object: The object that needs the space.
        :param close_to: The place the closest spots are wanted to, in the frame of the
            world root.
        :return: The free spots for the middle of the underside of the object, in the
            frame of the world root, the closest first.
        """
        world = self.surface.root._world
        top = self.top_box
        x_positions = numpy.arange(top.min_x, top.max_x, self.spacing)
        y_positions = numpy.arange(top.min_y, top.max_y, self.spacing)
        positions = numpy.stack(
            numpy.meshgrid(x_positions, y_positions, indexing="ij"), axis=-1
        ).reshape(-1, 2)
        origins = numpy.column_stack(
            [positions, numpy.full(len(positions), top.max_z + self.clear_height)]
        )
        hits = RayTracer(world=world).ray_test(
            origin_points=origins, target_points=origins - numpy.array([0.0, 0.0, 1.0])
        )
        heights = numpy.full(len(positions), -numpy.inf)
        heights[hits.ray_indices] = hits.hit_points[:, 2]
        is_level = numpy.abs(heights - top.max_z) <= self.height_tolerance

        footprint = placed_object.root.combined_mesh.extents[:2].max()
        window = 2 * int(numpy.ceil((footprint / 2 + self.margin) / self.spacing)) + 1
        is_free = minimum_filter(
            is_level.reshape(len(x_positions), len(y_positions)),
            size=window,
            mode="constant",
            cval=False,
        )
        free_positions = positions[is_free.reshape(-1)]
        distances = numpy.linalg.norm(free_positions - close_to.to_np()[:2], axis=1)
        return [
            Point3(x=x, y=y, z=top.max_z, reference_frame=world.root)
            for x, y in free_positions[numpy.argsort(distances)]
        ]
