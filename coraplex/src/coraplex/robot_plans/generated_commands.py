"""
Mapping the plans a command generator writes for a spoken command to the actions the
robot performs.
"""

from __future__ import annotations

# %% Imports

import logging

import numpy
from dataclasses import dataclass
from enum import StrEnum

from typing_extensions import Any, Self

from coraplex.robot_plans.exceptions import (
    LocationNotInWorld,
    LocationWithoutBody,
    MissingActionArgument,
    NoFreeStandingPose,
    NoFreeSurface,
    NoFreeTopInRoom,
    NoPersonFound,
    NoRobotToStand,
    NothingToFind,
    ObjectNotGraspable,
    ObjectNotInRoom,
    ObjectOutsideEveryRoom,
    UnmappedActionType,
)
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.semantic_annotations.class_finder import (
    SemanticAnnotationClassFinder,
)


from coraplex.perception import RoboKudoQuery
from coraplex.plans.context_extensions import RobotAccess
from coraplex.robot_plans.actions.base import Action
from coraplex.robot_plans.actions.composite.searching import (
    FindPersonAction,
    SearchRoomAction,
)
from coraplex.robot_plans.actions.composite.transporting import (
    ManipulationAtStandingPoseAction,
)
from coraplex.robot_plans.actions.core.navigation import (
    PathPlanningNavigateAction,
)
from coraplex.robot_plans.actions.core.talking import TalkingAction
from coraplex.robot_plans.pick_and_place import LayerFront, ManipulationPlanner
from coraplex.robot_plans.task_definitions import Command, Step
from cramph.context import ContextExtension, StatechartContext
from krrood.entity_query_language.factories import a
from krrood.entity_query_language.query.match import Match
from krrood_spatial_math.spatial_types import (
    Point2,
    Point3,
    Pose,
    Pose2D,
)
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.reasoning.queries import (
    closest_object_in_a_room,
    drive_to_free_space,
    find_objects_in_room,
    find_the_room_of_an_object,
)
from semantic_digital_twin.semantic_annotations.mixins import (
    IsGraspable,
    HasCounterTop,
    HasRootBody,
    HasSupportingSurface,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    CounterTop,
    KitchenIsland,
    Room,
    Human,
    Table,
    TrashCan,
)

from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox
from semantic_digital_twin.world_description.shape_collection import (
    BoundingBoxCollection,
)
from semantic_digital_twin.world_description.world_entity import (
    Body,
    SemanticAnnotation,
)


# %% Payload vocabulary


class PayloadKey(StrEnum):
    """
    The keys of a generated command's JSON payload.
    """

    PLANS = "plans"
    ACTION = "action"
    TEXT = "text"
    LOCATION = "location"
    OBJECT = "object"
    PERSON = "person"


class ActionType(StrEnum):
    """
    The kinds of action a generated plan consists of.
    """

    SAY = "say"
    NAVIGATE = "navigate"
    PICK_UP = "pick_up"
    PLACE = "place"
    FIND = "find"
    OPEN = "open"


class DetectedObjectType(StrEnum):
    """
    The kinds of object the robot asks its perception pipeline to detect.
    """

    HUMAN = "human"
    """
    A person, wherever they stand.
    """


# %% Perception


@dataclass
class PersonDetection(ContextExtension):
    """
    Lets a plan ask the perception pipeline to detect the person it found.
    """

    query: RoboKudoQuery
    """
    What the perception pipeline is asked once the robot faces a person.
    """


# %% Resolving what a step names


@dataclass(kw_only=True)
class NamedPlace:
    """
    The place in a world that a step of a generated plan names.
    """

    location_type: type[SemanticAnnotation]
    """
    The kind of place.
    """

    location: SemanticAnnotation
    """
    The place, of :attr:`location_type`.
    """

    room: Room | None = None
    """
    The room the step is bound to, which :attr:`location` is or stands in; ``None`` if
    it may be performed in any room.
    """


@dataclass
class WorldReferenceResolver:
    """
    Finds the places, objects and people the steps of a generated plan name in a world.
    """

    world: World
    """
    The world holding what the steps name.
    """

    def resolve_location(
        self, location_type: type[SemanticAnnotation]
    ) -> SemanticAnnotation:
        """
        :param location_type: The kind of place a step names.
        :return: The first place of that kind in :attr:`world`.
        :raises LocationNotInWorld: If :attr:`world` holds no place of that kind.
        """
        locations = self.world.get_semantic_annotations_by_type(location_type)
        if not locations:
            raise LocationNotInWorld(location_type=location_type)
        return locations[0]

    def resolve_place(
        self, name: str, *, instruction: str, room_gone_to: Room | None
    ) -> NamedPlace:
        """
        :param name: The place as the step names it, such as ``"cupboard"`` or ``"living
            room cupboard"``.
        :param instruction: The command as the operator spoke it, which may name the room
            the step leaves out.
        :param room_gone_to: The room the place is in if neither names one.
        :return: The first place of that kind in its room, or the room itself if it holds
            none; the first one in :attr:`world` if no room is known.
        :raises LocationNotInWorld: If :attr:`world` holds no such room, or no place of
            that kind and no room is known.
        """
        finder = SemanticAnnotationClassFinder()
        location_type = finder.find_place(name)
        if issubclass(location_type, Room):
            room = self.resolve_location(location_type)
            location_type = finder.find_furniture_beside_room(name)
            if location_type is None:
                return NamedPlace(location_type=type(room), location=room, room=room)
        else:
            room_type = finder.find_room_of_place(place_name=name, sentence=instruction)
            room = (
                room_gone_to if room_type is None else self.resolve_location(room_type)
            )
        if room is None or issubclass(location_type, IsGraspable):
            return NamedPlace(
                location_type=location_type,
                location=self.resolve_location(location_type),
            )
        places_in_room = find_objects_in_room(
            object_type=location_type, room_type=type(room), world=self.world
        )
        if places_in_room:
            return NamedPlace(
                location_type=location_type, location=places_in_room[0], room=room
            )
        logging.getLogger(__name__).warning(
            "The %s holds no %s, so the step for %r is performed elsewhere in it",
            type(room).__name__,
            location_type.__name__,
            name,
        )
        return NamedPlace(location_type=type(room), location=room, room=room)

    def resolve_object(
        self,
        object_name: str,
        action_type: ActionType,
        location: SemanticAnnotation | None,
    ) -> HasRootBody:
        """
        :param object_name: The name of the object as the step names it.
        :param action_type: The kind of action the step performs.
        :param location: The place the step names.
        :return: The object the step names: the first of its kind in the room the step
            names, unless the step places it there; else the one with that name.
        :raises ObjectNotInRoom: If the room holds no object of that kind.
        """
        if not isinstance(location, Room) or action_type == ActionType.PLACE:
            return self.world.get_semantic_annotation_by_name(object_name)
        object_type = SemanticAnnotationClassFinder().find(object_name)
        objects_in_room = find_objects_in_room(
            object_type=object_type, room_type=type(location), world=self.world
        )
        if not objects_in_room:
            raise ObjectNotInRoom(object_type=object_type, room=location)
        return objects_in_room[0]

    def resolve_person(
        self, description: str, location: SemanticAnnotation | None
    ) -> Human:
        """
        :param description: The person as the step describes them, such as ``"person
            pointing to the right"``.
        :param location: The place the step names; a room restricts the search to it.
        :return: The first person in the named room, or in :attr:`world` if the step
            names no room. The description is left for the perception to check.
        :raises NoPersonFound: If no person is there.
        """
        room = location if isinstance(location, Room) else None
        people = (
            self.world.get_semantic_annotations_by_type(Human)
            if room is None
            else find_objects_in_room(
                object_type=Human, room_type=type(room), world=self.world
            )
        )
        if not people:
            raise NoPersonFound(description=description, room=room)
        return people[0]


# %% Finding free space


@dataclass(kw_only=True)
class FreeSpaceFinder:
    """
    Finds free spots in a world for the robot to stand on and to put objects down on.
    """

    world: World
    """
    The world to find the free spots in.
    """

    robot: AbstractRobot | None = None
    """
    The robot to stand at the free spots and put objects down; ``None`` if no robot
    stands in :attr:`world`.
    """

    edge_margin: float = 0.05
    """
    The gap, in meters, an object put down on a surface keeps between its footprint and
    the surface's edge.
    """

    object_margin: float = 0.05
    """
    The gap, in meters, an object put down on a surface keeps between its footprint and
    those of the objects already standing there.
    """

    furniture_types_placed_on_last: tuple[type[HasCounterTop], ...] = (KitchenIsland,)
    """
    The furniture whose counter top an object is put down on only if no other surface
    has space for it.
    """

    def standing_pose(
        self, location: SemanticAnnotation, *, start: Point2 | None = None
    ) -> Pose2D:
        """
        :param location: The place the robot is to stand at.
        :param start: Where the robot comes from; ``None`` for where its base stands
            now.
        :return: The free spot for the base of :attr:`robot` near the middle of
            ``location`` on the side of ``start``, facing it, as
            :func:`~semantic_digital_twin.reasoning.queries.drive_to_free_space` picks
            it.
        :raises NoRobotToStand: If :attr:`robot` is ``None``.
        :raises LocationWithoutBody: If ``location`` is neither a room nor has a body.
        :raises NoFreeStandingPose: If ``location`` lies over no room's floor.
        """
        if self.robot is None:
            raise NoRobotToStand(location=location)
        if not isinstance(location, (Room, HasRootBody)):
            raise LocationWithoutBody(location=location)
        standing_pose = drive_to_free_space(
            robot=self.robot, goal=location, start=start
        )
        if standing_pose is None:
            raise NoFreeStandingPose(location=location)
        return standing_pose

    def placing_pose(
        self,
        *,
        location_type: type[SemanticAnnotation],
        location: SemanticAnnotation,
        placed_object: HasRootBody,
        robot_root: Body,
        room: Room | None = None,
    ) -> Pose:
        """
        :param location_type: The kind of place the step names.
        :param location: The place the step names.
        :param placed_object: The object to put down.
        :param robot_root: The root body of the robot, whose side of a surface the object
            is put down on.
        :param room: The room the object has to be put down in, or ``None`` for any.
        :return: Where to put the object down: on the table or counter top in a room
            nearest to the robot that has space, on the first free surface of the named
            kind, either as :meth:`pose_on_first_free_surface` prefers them, or else on
            the spot next to the place.
        :raises NoFreeTopInRoom: If no table or counter top in the named room has space.
        :raises NoFreeSurface: If no surface of the named kind has space.
        """
        if isinstance(location, Room):
            return self.pose_on_free_top_in_room(
                room_type=location_type,
                placed_object=placed_object,
                robot_root=robot_root,
            )
        if not isinstance(location, HasSupportingSurface):
            return self.standing_pose(location).pose
        free_pose = self.pose_on_first_free_surface(
            surfaces=(
                self.world.get_semantic_annotations_by_type(location_type)
                if room is None
                else find_objects_in_room(
                    object_type=location_type, room_type=type(room), world=self.world
                )
            ),
            placed_object=placed_object,
            robot_position=robot_root.global_pose.position,
        )
        if free_pose is None:
            raise NoFreeSurface(surface_type=location_type, placed_object=placed_object)
        return free_pose

    def pose_on_free_top_in_room(
        self,
        *,
        room_type: type[Room],
        placed_object: HasRootBody,
        robot_root: Body,
    ) -> Pose:
        """
        :param room_type: The kind of room to put the object down in.
        :param placed_object: The object to put down.
        :param robot_root: The root body of the robot, see
            :meth:`pose_on_first_free_surface`.
        :return: A pose on the table or counter top in the room nearest to
            ``robot_root`` where the object fits, as :meth:`pose_on_first_free_surface`
            prefers and samples them.
        :raises NoFreeTopInRoom: If no table or counter top in the room has space for
            the object.
        """
        free_pose = self.pose_on_first_free_surface(
            surfaces=closest_object_in_a_room(
                robot_root, (Table, CounterTop), room_type=room_type
            ).tolist(),
            placed_object=placed_object,
            robot_position=robot_root.global_pose.position,
        )
        if free_pose is None:
            raise NoFreeTopInRoom(room_type=room_type, placed_object=placed_object)
        return free_pose

    def pose_on_first_free_surface(
        self,
        *,
        surfaces: list[HasSupportingSurface],
        placed_object: HasRootBody,
        robot_position: Point3,
    ) -> Pose | None:
        """
        :param surfaces: The surfaces to put the object down on, in order of preference.
        :param placed_object: The object to put down.
        :param robot_position: Where the robot is.
        :return: Of the sampled poses where ``placed_object`` keeps :attr:`object_margin`
            from the objects standing there, is not behind one of them and keeps
            :attr:`edge_margin` from the edge, the one closest to the middle of the edge
            facing ``robot_position``, on the first of ``surfaces``
            that has one, trying the counter tops of
            :attr:`furniture_types_placed_on_last` after the others; ``None`` if none
            has.
        """
        counter_tops_placed_on_last = [
            annotation.counter_top
            for annotation in self.world.semantic_annotations
            if isinstance(annotation, self.furniture_types_placed_on_last)
        ]
        for surface in sorted(
            surfaces,
            key=lambda surface: any(
                surface is counter_top for counter_top in counter_tops_placed_on_last
            ),
        ):
            sampled_points = surface.sample_points_from_surface(
                body_to_sample_for=placed_object
            )
            if not sampled_points:
                continue
            placeable_area = self.placeable_area(
                surface=surface, placed_object=placed_object
            )
            edge_middle = self.middle_of_edge_facing(
                area=placeable_area, position=robot_position
            )
            blocked_areas = self.blocked_areas(
                surface=surface,
                placed_object=placed_object,
                placeable_area=placeable_area,
                edge_middle=edge_middle,
            )
            free_points = [
                point
                for point in sampled_points
                if placeable_area.contains(point)
                and not any(area.contains(point) for area in blocked_areas)
            ]
            if not free_points:
                continue
            surface_frame = free_points[0].reference_frame
            surface_P_edge_middle = self.world.transform(edge_middle, surface_frame)
            closest_point = min(
                free_points,
                key=lambda free_point: numpy.linalg.norm(
                    free_point.to_np()[:2] - surface_P_edge_middle.to_np()[:2]
                ),
            )
            return Pose(position=closest_point, reference_frame=surface_frame)
        return None

    def placeable_area(
        self, *, surface: HasSupportingSurface, placed_object: HasRootBody
    ) -> VolumetricBoundingBox:
        """
        :param surface: The surface to put ``placed_object`` down on.
        :param placed_object: The object to put down.
        :return: Where the center of ``placed_object`` may lie on ``surface`` for its
            footprint to keep :attr:`edge_margin` from the edge, in the surface's frame.
        """
        object_extents = placed_object.root.combined_mesh.extents
        clearance = object_extents[:2].max() / 2 + self.edge_margin
        surface_area = BoundingBoxCollection.from_shapes(
            surface.supporting_surface.area
        )
        surface_area.transform_all_shapes_to_own_frame()
        return surface_area.bounding_box().bloat(
            x_amount=-clearance, y_amount=-clearance, z_amount=object_extents[2]
        )

    def blocked_areas(
        self,
        *,
        surface: HasSupportingSurface,
        placed_object: HasRootBody,
        placeable_area: VolumetricBoundingBox,
        edge_middle: Point3,
    ) -> list[VolumetricBoundingBox]:
        """
        :param surface: The surface to put ``placed_object`` down on.
        :param placed_object: The object to put down.
        :param placeable_area: Where the center of ``placed_object`` may lie on
            ``surface``, see :meth:`placeable_area`.
        :param edge_middle: The middle of the edge of ``placeable_area`` the robot
            reaches over, see :meth:`middle_of_edge_facing`.
        :return: For each other graspable object resting on ``surface``, where the
            center of ``placed_object`` may not lie: closer than :attr:`object_margin`
            to that object, or behind it as seen from the edge of ``edge_middle``, in
            the frame of the supporting surface.
        """
        object_extents = placed_object.root.combined_mesh.extents
        clearance = object_extents[:2].max() / 2 + self.object_margin
        surface_P_center = self.world.transform(
            placeable_area.center, surface.supporting_surface
        )
        surface_P_edge_middle = self.world.transform(
            edge_middle, surface.supporting_surface
        )
        center_x, center_y = float(surface_P_center.x), float(surface_P_center.y)
        reaches_along_x = not numpy.isclose(float(surface_P_edge_middle.x), center_x)
        reaches_along_y = not reaches_along_x
        far_edge_x = 2 * center_x - float(surface_P_edge_middle.x)
        far_edge_y = 2 * center_y - float(surface_P_edge_middle.y)
        blocked_areas = []
        for resting_object in self.world.get_semantic_annotations_by_type(IsGraspable):
            if (
                resting_object is placed_object
                or not SupportedBy(
                    supported=resting_object.root, supporting=surface.root
                )()
            ):
                continue
            footprint = (
                resting_object.root.collision.as_bounding_box_collection_in_frame(
                    surface.supporting_surface
                )
                .bounding_box()
                .bloat(
                    x_amount=clearance, y_amount=clearance, z_amount=object_extents[2]
                )
            )
            blocked_areas.append(
                VolumetricBoundingBox(
                    min_x=min(footprint.min_x, far_edge_x)
                    if reaches_along_x
                    else footprint.min_x,
                    min_y=min(footprint.min_y, far_edge_y)
                    if reaches_along_y
                    else footprint.min_y,
                    min_z=footprint.min_z,
                    max_x=max(footprint.max_x, far_edge_x)
                    if reaches_along_x
                    else footprint.max_x,
                    max_y=max(footprint.max_y, far_edge_y)
                    if reaches_along_y
                    else footprint.max_y,
                    max_z=footprint.max_z,
                    origin=footprint.origin,
                )
            )
        return blocked_areas

    def middle_of_edge_facing(
        self, *, area: VolumetricBoundingBox, position: Point3
    ) -> Point3:
        """
        :param area: An area on a surface, in the surface's frame.
        :param position: Where the robot is.
        :return: The middle of the edge of ``area`` that faces ``position``, the one
            ``position`` lies furthest beyond relative to the size of ``area``.
        """
        area_frame = area.origin.reference_frame
        area_P_position = self.world.transform(position, area_frame)
        center = area.center
        x_beyond = (float(area_P_position.x) - float(center.x)) / area.depth
        y_beyond = (float(area_P_position.y) - float(center.y)) / area.width
        if abs(x_beyond) >= abs(y_beyond):
            edge_x = area.max_x if x_beyond > 0 else area.min_x
            return Point3(x=edge_x, y=center.y, z=center.z, reference_frame=area_frame)
        edge_y = area.max_y if y_beyond > 0 else area.min_y
        return Point3(x=center.x, y=edge_y, z=center.z, reference_frame=area_frame)


# %% Mapping each kind of step to an action


@dataclass(kw_only=True)
class ActionMapper:
    """
    Creates the action the robot performs for each kind of step of a generated plan.
    """

    context: StatechartContext
    """
    The context of the plan the actions run in.
    """

    obstacle_clearance: float = 0.25
    """
    How much further than its radius the base keeps away from the furniture while it
    drives between the steps of the plan, in meters.
    """

    def create_saying(self, text: str | None) -> TalkingAction:
        """
        :param text: What the step says.
        :return: The robot saying ``text``.
        :raises MissingActionArgument: If the step says nothing.
        """
        if text is None:
            raise MissingActionArgument(action=ActionType.SAY, argument=PayloadKey.TEXT)
        return TalkingAction(speaking_text=text)

    def drive_goal(
        self, location: SemanticAnnotation | None, *, start: Point2 | None = None
    ) -> Pose2D:
        """
        :param location: The place the step goes to.
        :param start: Where the robot comes from; ``None`` for where its base stands
            now.
        :return: The free spot for the robot at ``location``, see
            :meth:`FreeSpaceFinder.standing_pose`.
        :raises MissingActionArgument: If the step names no place.
        """
        if location is None:
            raise MissingActionArgument(
                action=ActionType.NAVIGATE, argument=PayloadKey.LOCATION
            )
        return FreeSpaceFinder(
            world=self.context.world,
            robot=self.context.require_extension(extension_type=RobotAccess).robot,
        ).standing_pose(location, start=start)

    def create_navigation(self, goal: Pose2D) -> Match:
        """
        :param goal: Where the robot's base is to stand.
        :return: Driving to ``goal``, around the furniture and walls, keeping
            :attr:`obstacle_clearance` from them.
        """
        return a(PathPlanningNavigateAction)(
            planar_goal_pose=goal,
            obstacle_clearance=self.obstacle_clearance,
        )

    def create_pick_up(
        self, named_object: HasRootBody | None
    ) -> ManipulationAtStandingPoseAction:
        """
        :param named_object: The object the step picks up.
        :return: Picking ``named_object`` up from where the robot reaches it.
        """
        graspable = self.carried_object(ActionType.PICK_UP, named_object)
        return ManipulationPlanner(
            context=self.context, obstacle_clearance=self.obstacle_clearance
        ).pick_up(graspable)

    def create_placing(
        self,
        *,
        named_object: HasRootBody | None,
        location_type: type[SemanticAnnotation] | None,
        location: SemanticAnnotation | None,
        room: Room | None = None,
    ) -> ManipulationAtStandingPoseAction:
        """
        :param named_object: The object the step puts down.
        :param location_type: The kind of place the step names.
        :param location: The place the step puts the object down at.
        :param room: The room the object has to be put down in, or ``None`` for any.
        :return: Dropping ``named_object`` into ``location`` if it is a trash can, else
            setting it down on the shelf layers of the first cabinet of the named kind
            holding any, or on the named shelf layers a cabinet holds, else putting it
            down at a free spot at ``location``.
        :raises MissingActionArgument: If the step names no place.
        """
        held_object = self.carried_object(ActionType.PLACE, named_object)
        if location is None:
            raise MissingActionArgument(
                action=ActionType.PLACE, argument=PayloadKey.LOCATION
            )
        planner = ManipulationPlanner(
            context=self.context, obstacle_clearance=self.obstacle_clearance
        )
        if isinstance(location, TrashCan):
            return planner.drop_into_trash_can(held_object, location)
        fronts = [
            front
            for front in LayerFront.find_in_cabinets(
                world=self.context.world, location_type=location_type
            )
            if room is None or find_the_room_of_an_object(front.cabinet) is room
        ]
        if fronts:
            first_cabinet = fronts[0].cabinet
            return planner.place_on_shelf_layers(
                held_object,
                [front for front in fronts if front.cabinet is first_cabinet],
            )
        robot = self.context.require_extension(extension_type=RobotAccess).robot
        target_location = FreeSpaceFinder(
            world=self.context.world, robot=robot
        ).placing_pose(
            location_type=location_type,
            location=location,
            placed_object=held_object,
            robot_root=robot.root,
            room=room,
        )
        return planner.place(held_object, target_location)

    def create_finding(
        self,
        named_object: HasRootBody | None,
        person: Human | None,
        *,
        room: Room | None = None,
    ) -> Action:
        """
        :param named_object: The object the step looks for, if any.
        :param person: The person the step looks for, if any.
        :param room: The room to search for the object; ``None`` searches the room the
            world model places it in.
        :return: Searching the open surfaces of the room for an object of the kind of
            ``named_object``, else driving to the person, asking the perception to
            detect them if the context lets it.
        :raises NothingToFind: If the step looks for neither.
        :raises ObjectOutsideEveryRoom: If no room is given and the object stands in
            none.
        """
        if named_object is not None:
            searched_room = (
                find_the_room_of_an_object(named_object) if room is None else room
            )
            if searched_room is None:
                raise ObjectOutsideEveryRoom(searched_object=named_object)
            return SearchRoomAction(
                object_type=type(named_object),
                room=searched_room,
                obstacle_clearance=self.obstacle_clearance,
            )
        if person is None:
            raise NothingToFind()
        person_detection = self.context.get_extension(extension_type=PersonDetection)
        return FindPersonAction(
            person=person,
            detection=None if person_detection is None else person_detection.query,
            obstacle_clearance=self.obstacle_clearance,
        )

    @staticmethod
    def carried_object(
        action_type: ActionType, named_object: HasRootBody | None
    ) -> IsGraspable:
        """
        :param action_type: The kind of action that picks up or puts down the object.
        :param named_object: The object the step names, if any.
        :return: ``named_object``, which the robot can grasp.
        :raises MissingActionArgument: If the step names no object.
        :raises ObjectNotGraspable: If the robot cannot grasp the object.
        """
        if named_object is None:
            raise MissingActionArgument(action=action_type, argument=PayloadKey.OBJECT)
        if not isinstance(named_object, IsGraspable):
            raise ObjectNotGraspable(named_object=named_object)
        return named_object


# %% Plans


@dataclass
class PlannedAction:
    """
    One step of a generated plan, as the command generator described it.
    """

    action: Action | Match
    """
    What the robot does in this step, as an action or as a statement grounded when the
    step starts.
    """

    text: str | None = None
    """
    What the robot says, for :attr:`ActionType.SAY`.
    """

    location: SemanticAnnotation | None = None
    """
    The named place the step goes to, places at or opens.
    """

    object_annotation: HasRootBody | None = None
    """
    The object the step picks up or places.
    """

    person: Human | None = None
    """
    The person the step looks for.
    """

    bound_room: Room | None = None
    """
    The room the step has to be performed in; ``None`` if it may be performed in any.
    """

    drive_goal: Pose2D | None = None
    """
    Where the step drives the robot's base to; ``None`` if it is not a navigation.
    """

    @property
    def room_type(self) -> type[Room] | None:
        """
        :return: The kind of room this step is performed in: the room it names, else the
            room of the place or object it names; ``None`` if it is performed wherever
            the robot already is.
        """
        if isinstance(self.location, Room):
            return type(self.location)
        for located in (self.location, self.object_annotation):
            if not isinstance(located, HasRootBody):
                continue
            room = find_the_room_of_an_object(located)
            return None if room is None else type(room)
        return None

    @classmethod
    def from_json(
        cls,
        data: dict[str, str],
        context: StatechartContext,
        *,
        room_gone_to: Room | None = None,
        instruction: str = "",
        drive_start: Point2 | None = None,
    ) -> Self:
        """
        :param data: One action of a generated plan.
        :param context: The context of the plan the action runs in, whose robot performs
            it in its world.
        :param room_gone_to: The room the plan sent the robot to before this action, in
            which a person is searched for if the action names no place, an object if it
            names no room, and an object is put down if no room is named for that.
        :param instruction: The command as the operator spoke it, which may name the
            room of a place the action leaves out.
        :param drive_start: Where a navigation drives from; ``None`` for where the
            robot's base stands now.
        :return: The action it describes.
        :raises MissingActionArgument: If the action lacks an argument its kind needs.
        :raises UnmappedActionType: If the robot cannot perform this kind of action.
        """
        action_name = data[PayloadKey.ACTION]
        if action_name not in ActionType:
            raise UnmappedActionType(action=action_name)
        action_type = ActionType(action_name)
        resolver = WorldReferenceResolver(context.world)
        location_name = data.get(PayloadKey.LOCATION)
        place = (
            None
            if location_name is None
            else resolver.resolve_place(
                location_name,
                instruction=instruction,
                room_gone_to=room_gone_to if action_type == ActionType.PLACE else None,
            )
        )
        location = None if place is None else place.location
        bound_room = None if place is None else place.room
        object_name = data.get(PayloadKey.OBJECT)
        named_object = (
            None
            if object_name is None
            else resolver.resolve_object(
                object_name, action_type, bound_room or location
            )
        )
        person_description = data.get(PayloadKey.PERSON)
        person = (
            None
            if person_description is None
            else resolver.resolve_person(
                person_description,
                room_gone_to if location is None else bound_room or location,
            )
        )
        text = data.get(PayloadKey.TEXT)

        mapper = ActionMapper(context=context)
        drive_goal = None
        match action_type:
            case ActionType.SAY:
                action = mapper.create_saying(text)
            case ActionType.NAVIGATE:
                drive_goal = mapper.drive_goal(location, start=drive_start)
                action = mapper.create_navigation(drive_goal)
            case ActionType.PICK_UP:
                action = mapper.create_pick_up(named_object)
            case ActionType.PLACE:
                action = mapper.create_placing(
                    named_object=named_object,
                    location_type=None if place is None else place.location_type,
                    location=location,
                    room=bound_room,
                )
            case ActionType.FIND:
                action = mapper.create_finding(
                    named_object,
                    person,
                    room=bound_room or room_gone_to,
                )
            case _:
                raise UnmappedActionType(action=action_name)

        return cls(
            action=action,
            text=text,
            location=location,
            object_annotation=named_object,
            person=person,
            bound_room=bound_room,
            drive_goal=drive_goal,
        )


@dataclass
class GeneratedPlan:
    """
    The actions that carry out one task of a command.
    """

    actions: list[PlannedAction]
    """
    The actions in the order the robot performs them.
    """

    @classmethod
    def from_json(
        cls,
        *,
        data: list[dict[str, str]],
        context: StatechartContext,
        instruction: str = "",
    ) -> Self:
        """
        Unless the plan has since gone to a place or object, a step naming no room stays
        in the room last driven to: searching for an object or, if it names no place,
        a person, and putting an object down. A navigation after another one drives from
        that one's goal.

        :param data: The actions of one generated plan.
        :param context: The context the plan runs in.
        :param instruction: The command as the operator spoke it, see
            :meth:`PlannedAction.from_json`.
        :return: The plan they describe.
        """
        actions: list[PlannedAction] = []
        room_gone_to: Room | None = None
        drive_start: Point2 | None = None
        for action_data in data:
            action = PlannedAction.from_json(
                action_data,
                context,
                room_gone_to=room_gone_to,
                instruction=instruction,
                drive_start=drive_start,
            )
            actions.append(action)
            if action.drive_goal is not None:
                drive_start = action.drive_goal.position
            if action.bound_room is not None and action.object_annotation is None:
                room_gone_to = action.bound_room
            elif action.location is not None or action.object_annotation is not None:
                room_gone_to = None
        return cls(actions=actions)

    def to_command(
        self, instruction: str, fallback_room_types: set[type[Room]]
    ) -> Command:
        """
        :param instruction: The command as the operator spoke it.
        :param fallback_room_types: The kinds of room a plan that names no room may be
            performed in.
        :return: This plan as a command whose steps each hold the consecutive actions
            performed in one kind of room; an action performed wherever the robot
            already is joins the step around it, or the first step if it leads.
        """
        steps: list[Step] = []
        leading_actions: list[Action | Match] = []
        for planned_action in self.actions:
            room_type = planned_action.room_type
            if steps and (room_type is None or steps[-1].rooms == {room_type}):
                steps[-1].actions.append(planned_action.action)
                continue
            if room_type is None:
                leading_actions.append(planned_action.action)
                continue
            steps.append(
                Step(
                    rooms={room_type},
                    actions=[*leading_actions, planned_action.action],
                )
            )
            leading_actions = []
        if leading_actions:
            steps.append(Step(rooms=fallback_room_types, actions=leading_actions))
        return Command(instruction=instruction, steps=steps)


@dataclass
class GeneratedCommand:
    """
    A spoken command together with the plans the command generator derived from it.
    """

    instruction: str
    """
    The command as the operator spoke it.
    """

    plans: list[GeneratedPlan]
    """
    One plan for each task of the command, in the order they were given.
    """

    @classmethod
    def from_json(
        cls, data: dict[str, Any], instruction: str, context: StatechartContext
    ) -> Self:
        """
        :param data: The command generator's JSON payload.
        :param instruction: The command as the operator spoke it.
        :param context: The context of the plan the command runs in.
        :return: The command it describes.
        """
        return cls(
            instruction=instruction,
            plans=[
                GeneratedPlan.from_json(
                    data=plan, context=context, instruction=instruction
                )
                for plan in data[PayloadKey.PLANS]
            ],
        )
