"""
Reads CRAM worlds into world graphs, the maps the plan model plans on.

This module needs the semantic digital twin.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from functools import cached_property
from hashlib import sha256

import numpy as np
from krrood.code_generation.naming import to_snake_case
from krrood_spatial_math.spatial_types import Point3
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.robots.robot_parts import AbstractRobot, EndEffector
from semantic_digital_twin.semantic_annotations import semantic_annotations
from semantic_digital_twin.semantic_annotations.mixins import (
    HasCounterTop,
    HasDoors,
    HasDrawers,
    HasRootBody,
    HasSeatPlaces,
    HasSupportingSurface,
    IsGraspable,
    PartWholeRelationship,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bed,
    Door,
    Drawer,
    Furniture,
    Room,
    Sink,
    TrashCan,
)
from semantic_digital_twin.spatial_computations.raytracer import RayTracer
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox
from semantic_digital_twin.world_description.world_entity import (
    Body,
    KinematicStructureEntity,
    SemanticAnnotation,
)
from typing_extensions import Self

from cramspeech.inference.exceptions import (
    NotExactlyOneRobot,
    UnknownRoomKind,
)
from cramspeech.planning_core.world import (
    HouseholdItemNode,
    ObjectNode,
    PlaceCapability,
    PlaceNode,
    RoomKind,
    RoomNode,
    WorldGraph,
    WorldSnapshot,
)


# %% types of rooms and household items
def type_name_to_words(*, type_name: str) -> str:
    """
    :param type_name: The name of a type in camel case, such as ``SideTable``.
    :return: The words of the name in lower case, such as ``side table``.
    """
    return to_snake_case(type_name).replace("_", " ")


def type_name_to_room_kind(*, type_name: str) -> RoomKind:
    """
    :param type_name: The name of a room type in camel case, such as ``LivingRoom``.
    :return: The kind of the room.
    :raises UnknownRoomKind: If no kind has this name.
    """
    words = type_name_to_words(type_name=type_name)
    for kind in RoomKind:
        if kind == words:
            return kind
    raise UnknownRoomKind(type_name=type_name)


@dataclass(frozen=True, kw_only=True)
class HouseholdItemType:
    """
    What all pieces of furniture or all objects of one type have in common.
    """

    label: str
    """
    The words for the type.
    """

    category_labels: tuple[str, ...] = ()
    """
    The words for the more general types, the closest first.
    """

    is_place: bool = False
    """
    Whether the items are furniture, instead of objects the robot can pick up.
    """

    capabilities: frozenset[PlaceCapability] = frozenset()
    """
    What the furniture can be used for.
    """

    @classmethod
    def from_annotation_class(
        cls, *, annotation_class: type[SemanticAnnotation]
    ) -> Self:
        """
        :param annotation_class: A class of furniture or objects.
        :return: The type the class describes.
        """
        return cls(
            label=type_name_to_words(type_name=annotation_class.__name__),
            category_labels=tuple(
                type_name_to_words(type_name=base.__name__)
                for base in annotation_class.__mro__[1:]
                if base.__module__ == semantic_annotations.__name__
            ),
            is_place=not issubclass(annotation_class, IsGraspable),
            capabilities=cls.read_capabilities(annotation_class=annotation_class),
        )

    @staticmethod
    def read_capabilities(
        *, annotation_class: type[SemanticAnnotation]
    ) -> frozenset[PlaceCapability]:
        """
        :param annotation_class: A class of furniture or objects.
        :return: What items of the class can be used for as a place.
        """
        if issubclass(annotation_class, TrashCan):
            return frozenset({PlaceCapability.TRASH_RECEPTACLE})
        classes_by_capability: dict[PlaceCapability, tuple[type, ...]] = {
            PlaceCapability.OPENABLE: (HasDoors, HasDrawers),
            PlaceCapability.SUPPORTING_SURFACE: (HasSupportingSurface, HasCounterTop),
            PlaceCapability.SEAT: (HasSeatPlaces,),
            PlaceCapability.BED: (Bed,),
        }
        return frozenset(
            capability
            for capability, classes in classes_by_capability.items()
            if issubclass(annotation_class, classes)
        )


# %% building a world graph
@dataclass(kw_only=True)
class WorldGraphBuilder:
    """
    Collects the rooms, places and objects of one world and gives each an identifier.
    """

    rooms: list[RoomNode] = field(default_factory=list)
    """
    The rooms added so far.
    """

    places: list[PlaceNode] = field(default_factory=list)
    """
    The floors and the furniture added so far.
    """

    objects: list[ObjectNode] = field(default_factory=list)
    """
    The objects added so far.
    """

    held_objects: list[HouseholdItemNode] = field(default_factory=list)
    """
    The objects in the hands of the robot added so far.
    """

    label_counts: Counter[str] = field(default_factory=Counter)
    """
    How many identifiers each label has been given.
    """

    def create_identifier(self, *, label: str) -> str:
        """
        :param label: The words for a room, a place or an object.
        :return: The label in snake case with the next free number, such as
            ``side_table_2``.
        """
        self.label_counts[label] += 1
        return f"{label.replace(' ', '_')}_{self.label_counts[label]}"

    def add_room(self, *, kind: RoomKind) -> PlaceNode:
        """
        Add a room together with its floor.

        :param kind: What the room is for.
        :return: The floor of the room.
        """
        room = RoomNode(identifier=self.create_identifier(label=kind), kind=kind)
        self.rooms.append(room)
        return self.add_place(
            item_type=HouseholdItemType(
                label=PlaceCapability.FLOOR.value,
                is_place=True,
                capabilities=frozenset({PlaceCapability.FLOOR}),
            ),
            room_identifier=room.identifier,
        )

    def add_place(
        self, *, item_type: HouseholdItemType, room_identifier: str
    ) -> PlaceNode:
        """
        :param item_type: The type of the place.
        :param room_identifier: The room the place is in.
        :return: The added place.
        """
        place = PlaceNode(
            identifier=self.create_identifier(label=item_type.label),
            label=item_type.label,
            category_labels=item_type.category_labels,
            room_identifier=room_identifier,
            capabilities=item_type.capabilities,
        )
        self.places.append(place)
        return place

    def add_object(
        self, *, item_type: HouseholdItemType, place: PlaceNode, is_enclosed: bool
    ) -> ObjectNode:
        """
        :param item_type: The type of the object.
        :param place: The place the object is at.
        :param is_enclosed: Whether the place hides the object while it is closed.
        :return: The added object.
        """
        node = ObjectNode(
            identifier=self.create_identifier(label=item_type.label),
            label=item_type.label,
            category_labels=item_type.category_labels,
            place_identifier=place.identifier,
            is_enclosed=is_enclosed,
        )
        self.objects.append(node)
        return node

    def add_held_object(self, *, item_type: HouseholdItemType) -> HouseholdItemNode:
        """
        :param item_type: The type of an object in the hands of the robot.
        :return: The added object.
        """
        node = HouseholdItemNode(
            identifier=self.create_identifier(label=item_type.label),
            label=item_type.label,
            category_labels=item_type.category_labels,
        )
        self.held_objects.append(node)
        return node

    def compute_digest(self) -> str:
        """
        :return: The SHA-256 digest of everything added so far, which does not depend on
            the identifiers that CRAM gives the entities of each new world.
        """
        content = [
            [
                (place.identifier, place.room_identifier, sorted(place.capabilities))
                for place in self.places
            ],
            [
                (item.identifier, item.place_identifier, item.is_enclosed)
                for item in self.objects
            ],
            [item.identifier for item in self.held_objects],
        ]
        return sha256(json.dumps(content).encode()).hexdigest()

    def build(self, *, world_identifier: str, source_digest: str) -> WorldGraph:
        """
        :param world_identifier: The name of the world.
        :param source_digest: The SHA-256 digest of the data the world was read from.
        :return: The graph of everything added so far.
        """
        return WorldGraph(
            world_identifier=world_identifier,
            source_digest=source_digest,
            rooms=tuple(self.rooms),
            places=tuple(self.places),
            objects=tuple(self.objects),
            held_objects=tuple(self.held_objects),
        )


# %% CRAM worlds
@dataclass(frozen=True, kw_only=True)
class ReadWorld:
    """
    What was read from a CRAM world, with the nodes its rooms, furniture and objects
    became.
    """

    builder: WorldGraphBuilder
    """
    The rooms, places and objects of the world.
    """

    floors: dict[Room | None, PlaceNode]
    """
    The floor of each room, or of no room if the world has none.
    """

    furniture_places: dict[HasRootBody, PlaceNode]
    """
    The place of each piece of furniture.
    """

    object_nodes: dict[IsGraspable, HouseholdItemNode]
    """
    The node of each object, an :class:`~cramspeech.planning_core.world.ObjectNode`
    unless the robot holds it.
    """

    @cached_property
    def locations_by_identifier(self) -> dict[str, Room | HasRootBody]:
        """
        The room or the piece of furniture each identifier in a plan stands for.

        The identifier of a floor stands for its room. A world without rooms has no
        entry for the apartment it is read as.
        """
        rooms = {
            identifier: room
            for room, floor in self.floors.items()
            if room is not None
            for identifier in (floor.room_identifier, floor.identifier)
        }
        furniture = {
            place.identifier: furniture
            for furniture, place in self.furniture_places.items()
        }
        return rooms | furniture

    def to_world_graph(self, *, world_identifier: str) -> WorldGraph:
        """
        :param world_identifier: The name of the world.
        :return: The graph of everything that was read.
        """
        return self.builder.build(
            world_identifier=world_identifier,
            source_digest=self.builder.compute_digest(),
        )


@dataclass(kw_only=True)
class WorldGraphReader:
    """
    Reads the rooms, the furniture and the objects of a CRAM world that have a semantic
    annotation.

    .. warning:: Create a new reader after entities were added to or removed from the
        world, or attached to another parent.
    """

    world: World
    """
    The world to read.
    """

    minimum_opening_ratio: float = 0.9
    """
    How far a door or drawer has to stand open for its furniture to count as open, from
    0 for closed to 1 for fully open.
    """

    @cached_property
    def parts(self) -> frozenset[SemanticAnnotation]:
        """
        The doors, drawers and other parts of furniture and objects.

        A sink is not one of them, since people name it apart from its counter top.
        """
        return frozenset(
            part
            for whole in self.world.semantic_annotations
            if isinstance(whole, PartWholeRelationship)
            for part in whole.parts
            if not isinstance(part, Sink)
        )

    @cached_property
    def furniture(self) -> dict[KinematicStructureEntity, HasRootBody]:
        """
        The furniture that is a place of its own, by its root.

        Furniture without a root, such as a
        :class:`~semantic_digital_twin.semantic_annotations.semantic_annotations.Bed`, is
        left out, since it has no position.
        """
        return {
            annotation.root: annotation
            for annotation in self.world.semantic_annotations
            if isinstance(annotation, (Furniture, HasDoors, Sink))
            and isinstance(annotation, HasRootBody)
            and annotation not in self.parts
        }

    @cached_property
    def furniture_closures(self) -> dict[HasRootBody, list[Door | Drawer]]:
        """
        The doors and drawers of each piece of furniture that has any.
        """
        closures: defaultdict[HasRootBody, list[Door | Drawer]] = defaultdict(list)
        for annotation in self.world.semantic_annotations:
            if not isinstance(annotation, (Door, Drawer)):
                continue
            furniture = self.find_furniture_above(entity=annotation.root)
            if furniture is not None:
                closures[furniture].append(annotation)
        return dict(closures)

    @cached_property
    def objects(self) -> list[IsGraspable]:
        """
        The objects the robot can pick up.
        """
        return [
            annotation
            for annotation in self.world.get_semantic_annotations_by_type(IsGraspable)
            if not isinstance(annotation, (Door, Furniture))
            and annotation not in self.parts
        ]

    @cached_property
    def objects_by_body(self) -> dict[Body, IsGraspable]:
        """
        The object each body of an object belongs to.
        """
        return {body: item for item in self.objects for body in item.bodies}

    @cached_property
    def object_centers(self) -> dict[IsGraspable, Point3]:
        """
        The center of the bounding box of each object with geometry, in the frame of the
        world root.
        """
        return {
            item: self.world.transform(
                item.as_bounding_box_collection_in_frame(item.root)
                .bounding_box()
                .center,
                self.world.root,
            )
            for item in self.objects
            if item.bodies_with_collision
        }

    @cached_property
    def bodies_below(self) -> dict[IsGraspable, list[Body]]:
        """
        The bodies straight below the center of each object with geometry, the closest
        first.
        """
        items = list(self.object_centers)
        if not items:
            return {}
        origins = np.array(
            [self.object_centers[item].to_np()[:3] for item in items]
        ).reshape(-1, 3)
        hits = RayTracer(world=self.world).ray_test(
            origin_points=origins,
            target_points=origins - np.array([0.0, 0.0, 1.0]),
            multiple_hits=True,
        )
        bodies_below: dict[IsGraspable, list[Body]] = {item: [] for item in items}
        for hit_index in np.argsort(-hits.hit_points[:, 2]):
            bodies_below[items[hits.ray_indices[hit_index]]].append(
                hits.bodies[hit_index]
            )
        return bodies_below

    @cached_property
    def end_effector_roots(self) -> frozenset[KinematicStructureEntity]:
        """
        The roots of the grippers and other end effectors of all robots.
        """
        return frozenset(
            end_effector.root
            for end_effector in self.world.get_semantic_annotations_by_type(EndEffector)
        )

    @cached_property
    def furniture_by_body(self) -> dict[Body, HasRootBody]:
        """
        The furniture each body with geometry belongs to, without the bodies of objects.
        """
        furniture_by_body = {
            body: self.find_furniture_above(entity=body)
            for body in self.world.bodies_with_collision
            if body not in self.objects_by_body
        }
        return {
            body: furniture
            for body, furniture in furniture_by_body.items()
            if furniture is not None
        }

    @cached_property
    def furniture_boxes(self) -> dict[Body, VolumetricBoundingBox]:
        """
        The bounding box of each body of furniture, in the frame of the body.
        """
        return {
            body: body.collision.as_bounding_box_collection_in_frame(
                body
            ).bounding_box()
            for body in self.furniture_by_body
        }

    def read_world_graph(self, *, world_identifier: str) -> WorldGraph:
        """
        :param world_identifier: The name of the world.
        :return: The graph of the world in its current state.
        :raises UnknownRoomKind: If the world has a room of no known kind.
        """
        return self.read_world().to_world_graph(world_identifier=world_identifier)

    def read_snapshot(self, *, world_identifier: str) -> WorldSnapshot:
        """
        :param world_identifier: The name of the world.
        :return: The snapshot of :meth:`read_world`, see :meth:`create_snapshot`.
        :raises UnknownRoomKind: If the world has a room of no known kind.
        :raises NotExactlyOneRobot: If the world has no robot or several.
        """
        return self.create_snapshot(
            read_world=self.read_world(), world_identifier=world_identifier
        )

    def create_snapshot(
        self, *, read_world: ReadWorld, world_identifier: str
    ) -> WorldSnapshot:
        """
        :param read_world: What this reader read from the world in its current state.
        :param world_identifier: The name of the world.
        :return: The graph of the world in its current state, with the room the robot is
            in and the furniture that stands open.
        :raises NotExactlyOneRobot: If the world has no robot or several.
        """
        robots = self.world.get_semantic_annotations_by_type(AbstractRobot)
        if len(robots) != 1:
            raise NotExactlyOneRobot(robot_count=len(robots))
        return WorldSnapshot(
            world_graph=read_world.to_world_graph(world_identifier=world_identifier),
            robot_location=read_world.floors[
                self.find_room(item=robots[0])
            ].room_identifier,
            open_containers=frozenset(
                read_world.furniture_places[furniture].identifier
                for furniture, closures in self.furniture_closures.items()
                if any(self.is_open(closure=closure) for closure in closures)
            ),
        )

    def is_open(self, *, closure: Door | Drawer) -> bool:
        """
        :param closure: A door or a drawer, which is closed where its joint stands at
            zero, whichever way it opens.
        :return: Whether it stands almost fully open. One that cannot move does not.
        """
        joint = closure.movable_joint
        if joint is None:
            return False
        limits = joint.dof.limits
        travel = max(abs(limits.lower.position), abs(limits.upper.position))
        return abs(joint.position) >= self.minimum_opening_ratio * travel

    def read_world(self) -> ReadWorld:
        """
        :return: The rooms, places and objects of the world in its current state.
        :raises UnknownRoomKind: If the world has a room of no known kind.
        """
        builder = WorldGraphBuilder()
        floors: dict[Room | None, PlaceNode] = {
            room: builder.add_room(
                kind=type_name_to_room_kind(type_name=type(room).__name__)
            )
            for room in self.world.get_semantic_annotations_by_type(Room)
        }
        if not floors:
            floors[None] = builder.add_room(kind=RoomKind.APARTMENT)
        places: dict[HasRootBody, PlaceNode] = {
            furniture: builder.add_place(
                item_type=self.read_furniture_type(furniture=furniture),
                room_identifier=floors[self.find_room(item=furniture)].room_identifier,
            )
            for furniture in self.furniture.values()
        }
        object_nodes: dict[IsGraspable, HouseholdItemNode] = {}
        for item in self.objects:
            item_type = HouseholdItemType.from_annotation_class(
                annotation_class=type(item)
            )
            if self.is_held(item=item):
                object_nodes[item] = builder.add_held_object(item_type=item_type)
                continue
            furniture = self.find_furniture(item=item)
            place = places.get(furniture) or floors[self.find_room(item=item)]
            object_nodes[item] = builder.add_object(
                item_type=item_type,
                place=place,
                is_enclosed=PlaceCapability.OPENABLE in place.capabilities
                and furniture in self.find_enclosing_furniture(item=item),
            )
        return ReadWorld(
            builder=builder,
            floors=floors,
            furniture_places=places,
            object_nodes=object_nodes,
        )

    def read_furniture_type(self, *, furniture: HasRootBody) -> HouseholdItemType:
        """
        :param furniture: A piece of furniture.
        :return: The type of its class, which only opens if this piece has a door or a
            drawer.
        """
        item_type = HouseholdItemType.from_annotation_class(
            annotation_class=type(furniture)
        )
        if furniture in self.furniture_closures:
            return item_type
        return replace(
            item_type,
            capabilities=item_type.capabilities - {PlaceCapability.OPENABLE},
        )

    def find_room(self, *, item: HasRootBody) -> Room | None:
        """
        :param item: A piece of furniture, an object or a robot.
        :return: The room whose floor is closest to the item, or nothing if the world has
            no rooms.
        """
        return min(
            self.world.get_semantic_annotations_by_type(Room),
            key=lambda room: self.compute_floor_distance(item=item, room=room),
            default=None,
        )

    def compute_floor_distance(self, *, item: HasRootBody, room: Room) -> float:
        """
        :param item: A piece of furniture, an object or a robot.
        :param room: A room of the world.
        :return: The distance from the origin of the item to the bounding box of the
            floor, in meters.
        """
        floor_boxes = room.floor.as_bounding_box_collection_in_frame(room.floor.root)
        bounds = floor_boxes.bounding_box().to_array_bounds()
        position = self.world.transform(
            item.root.global_pose.position, room.floor.root
        ).to_np()[:3]
        closest_point = np.clip(position, bounds.lower, bounds.upper)
        return float(np.linalg.norm(position - closest_point))

    def is_held(self, *, item: IsGraspable) -> bool:
        """
        :param item: An object.
        :return: Whether the object hangs below a gripper of a robot.
        """
        return not self.end_effector_roots.isdisjoint(
            self.world.compute_chain_of_kinematic_structure_entities(
                self.world.root, item.root
            )
        )

    def find_furniture(self, *, item: IsGraspable) -> HasRootBody | None:
        """
        :param item: An object.
        :return: The furniture the object is attached to, else the smallest one around
            it, else the one it rests on, directly or on top of other objects, else the
            one it would land on. Nothing if it is at no furniture.
        """
        attached_to = self.find_furniture_above(entity=item.root)
        if attached_to is not None:
            return attached_to
        enclosing_furniture = self.find_enclosing_furniture(item=item)
        if enclosing_furniture:
            return enclosing_furniture[0]
        for body, furniture in self.furniture_by_body.items():
            if self.is_supported(item=item, body=body):
                return furniture
        for other in self.objects:
            if other is not item and any(
                self.is_supported(item=item, body=body)
                for body in other.bodies_with_collision
            ):
                return self.find_furniture(item=other)
        return self.find_landing_furniture(item=item)

    def find_landing_furniture(self, *, item: IsGraspable) -> HasRootBody | None:
        """
        :param item: An object that rests on nothing, such as one that perception placed
            a little above a table.
        :return: The furniture the object would land on if it fell straight down,
            directly or on top of an object with a lower center. It falls through
            itself and through objects whose center is not lower. Nothing if it
            would land on any other body first.
        """
        for body in self.bodies_below.get(item, ()):
            if body in self.furniture_by_body:
                return self.furniture_by_body[body]
            lower_item = self.objects_by_body.get(body)
            if lower_item is None:
                return None
            if float(self.object_centers[lower_item].z) < float(
                self.object_centers[item].z
            ):
                return self.find_furniture(item=lower_item)
        return None

    def find_furniture_above(
        self, *, entity: KinematicStructureEntity
    ) -> HasRootBody | None:
        """
        :param entity: A body or a region of the world.
        :return: The furniture the entity belongs or is attached to, if any.
        """
        ancestor: KinematicStructureEntity | None = entity
        while ancestor is not None:
            if ancestor in self.furniture:
                return self.furniture[ancestor]
            ancestor = ancestor.parent_kinematic_structure_entity
        return None

    def find_enclosing_furniture(self, *, item: IsGraspable) -> list[HasRootBody]:
        """
        :param item: An object.
        :return: The furniture with a body around the center of the object, the smallest
            body first. Nothing if the object has no geometry.
        """
        center = self.object_centers.get(item)
        if center is None:
            return []
        enclosing_bodies = [
            body for body, box in self.furniture_boxes.items() if box.contains(center)
        ]
        enclosing_bodies.sort(key=lambda body: self.furniture_boxes[body].volume)
        return [self.furniture_by_body[body] for body in enclosing_bodies]

    @staticmethod
    def is_supported(*, item: IsGraspable, body: Body) -> bool:
        """
        :param item: An object.
        :param body: A body that is not part of the object.
        :return: Whether the object rests on the body.
        """
        return any(
            SupportedBy(supported=item_body, supporting=body)()
            for item_body in item.bodies_with_collision
        )
