"""
Reads worlds into world graphs.

This is the only module of the plan dataset that needs the semantic digital twin.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import sys
from collections import Counter
from dataclasses import dataclass, field, replace
from enum import Enum, StrEnum
from functools import cached_property
from hashlib import sha256
from itertools import islice
from pathlib import Path
from random import Random

import numpy as np
from krrood.code_generation.naming import to_snake_case
from krrood_spatial_math.spatial_types import Point3
from semantic_digital_twin.predefined_maps.apartment_environment import (
    ApartmentEnvironment,
)
from semantic_digital_twin.predefined_maps.kitchen_environment import KitchenEnvironment
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.robots.robot_parts import EndEffector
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
    Apple,
    Armchair,
    Bed,
    Bottle,
    Bowl,
    Cup,
    Door,
    Drawer,
    Furniture,
    Knife,
    Mug,
    Plate,
    Room,
    SaltContainer,
    Sink,
    Sponge,
    Spoon,
    TrashCan,
    TumbleDryer,
)
from semantic_digital_twin.spatial_computations.raytracer import RayTracer
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox
from semantic_digital_twin.world_description.world_entity import (
    Body,
    KinematicStructureEntity,
    SemanticAnnotation,
)
from semantic_digital_twin.world_source import WorldSource
from typing_extensions import Any, Iterator, Self

from cramspeech.plan_dataset.commands import (
    CommandCatalog,
)
from cramspeech.plan_dataset.dataset import (
    DatasetExporter,
    DatasetSplit,
    EpisodeGenerator,
    SplitSource,
)
from cramspeech.plan_dataset.exceptions import (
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
    ) -> None:
        """
        :param item_type: The type of the object.
        :param place: The place the object is at.
        :param is_enclosed: Whether the place hides the object while it is closed.
        """
        self.objects.append(
            ObjectNode(
                identifier=self.create_identifier(label=item_type.label),
                label=item_type.label,
                category_labels=item_type.category_labels,
                place_identifier=place.identifier,
                is_enclosed=is_enclosed,
            )
        )

    def add_held_object(self, *, item_type: HouseholdItemType) -> None:
        """
        :param item_type: The type of an object in the hands of the robot.
        """
        self.held_objects.append(
            HouseholdItemNode(
                identifier=self.create_identifier(label=item_type.label),
                label=item_type.label,
                category_labels=item_type.category_labels,
            )
        )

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


# %% ProcTHOR types
@dataclass(frozen=True)
class ProcthorRenaming:
    """
    A type that ProcTHOR and CRAM call by different names.
    """

    procthor_name: str
    """
    The name in ProcTHOR.
    """

    cram_name: str
    """
    The name in CRAM.
    """


class RenamedProcthorType(ProcthorRenaming, Enum):
    """
    The ProcTHOR types that CRAM calls by another name.
    """

    ARMCHAIR = "ArmChair", Armchair.__name__
    """
    The same furniture in another spelling.
    """

    BASKETBALL = "BasketBall", "Basketball"
    """
    One word in English. CRAM has no class for it.
    """

    BUTTER_KNIFE = "ButterKnife", Knife.__name__
    """
    CRAM does not tell kinds of knives apart.
    """

    CLOTHES_DRYER = "ClothesDryer", TumbleDryer.__name__
    """
    The same furniture under another name.
    """

    DISH_SPONGE = "DishSponge", Sponge.__name__
    """
    CRAM does not tell kinds of sponges apart.
    """

    GARBAGE_CAN = "GarbageCan", TrashCan.__name__
    """
    The same furniture under another name.
    """

    SALT_SHAKER = "SaltShaker", SaltContainer.__name__
    """
    The same object under another name.
    """


@dataclass(frozen=True)
class ProcthorFurniture:
    """
    Furniture of ProcTHOR that CRAM has no class for.
    """

    procthor_name: str
    """
    The name in ProcTHOR.
    """

    capabilities: frozenset[PlaceCapability] = frozenset()
    """
    What the furniture can be used for.
    """


class UnmodeledProcthorFurniture(ProcthorFurniture, Enum):
    """
    The ProcTHOR types that are furniture although CRAM has no class for them.
    """

    CART = "Cart"
    """
    A cart, which ProcTHOR fixes in place.
    """

    OTTOMAN = "Ottoman", frozenset({PlaceCapability.SEAT})
    """
    A padded seat without a back.
    """

    SAFE = "Safe"
    """
    A safe, which is empty in every house.
    """

    SHELVING_UNIT = "ShelvingUnit", frozenset({PlaceCapability.SUPPORTING_SURFACE})
    """
    Open shelves on top of each other.
    """

    STOOL = "Stool", frozenset({PlaceCapability.SEAT})
    """
    A seat without a back.
    """

    TELEVISION = "Television"
    """
    A television, which ProcTHOR fixes in place.
    """

    TV_STAND = "TVStand", frozenset({PlaceCapability.SUPPORTING_SURFACE})
    """
    The low furniture a television stands on.
    """


class IgnoredProcthorType(StrEnum):
    """
    The ProcTHOR types that are left out of a world, together with what is on them.
    """

    DESK_LAMP = "DeskLamp"
    """
    A lamp on furniture.
    """

    DESKTOP = "Desktop"
    """
    A desktop computer.
    """

    FAUCET = "Faucet"
    """
    A part of a sink.
    """

    FLOOR_LAMP = "FloorLamp"
    """
    A lamp on the floor.
    """

    PAINTING = "Painting"
    """
    A picture on a wall.
    """

    PAPER_TOWEL_ROLL = "PaperTowelRoll"
    """
    A roll of kitchen paper.
    """

    PLUNGER = "Plunger"
    """
    A tool to unblock a toilet.
    """

    ROOM_DECOR = "RoomDecor"
    """
    Decoration that is on no furniture.
    """

    TABLE_TOP_DECOR = "TableTopDecor"
    """
    Decoration on furniture.
    """

    TOILET = "Toilet"
    """
    A toilet.
    """

    TOILET_PAPER = "ToiletPaper"
    """
    A roll of toilet paper.
    """


# %% ProcTHOR houses
class ProcthorKey(StrEnum):
    """
    The keys of a ProcTHOR house that are read.
    """

    ROOMS = "rooms"
    """
    The rooms of a house.
    """

    OBJECTS = "objects"
    """
    The items that stand on the floor or hang on a wall.
    """

    IDENTIFIER = "id"
    """
    The name of a room, such as ``room|4``, or of an item, such as ``Bed|4|0`` in the
    same room.
    """

    ROOM_TYPE = "roomType"
    """
    The type of a room.
    """

    POSITION = "position"
    """
    The center of an item.
    """

    HEIGHT = "y"
    """
    The coordinate of a position that points up.
    """

    CHILDREN = "children"
    """
    The items on or in an item, which is missing if there are none.
    """


@dataclass(frozen=True, kw_only=True)
class ProcthorRoom:
    """
    A room of a ProcTHOR house.
    """

    number: str
    """
    The number that the identifiers of the items in the room contain.
    """

    type_name: str
    """
    The type of the room.
    """

    @classmethod
    def from_json(cls, *, data: dict[str, Any]) -> Self:
        """
        :param data: A room of a house.
        :return: The parsed room.
        """
        _, number = data[ProcthorKey.IDENTIFIER].split("|")
        return cls(number=number, type_name=data[ProcthorKey.ROOM_TYPE])


@dataclass(frozen=True, kw_only=True)
class ProcthorItem:
    """
    A piece of furniture or an object of a ProcTHOR house.
    """

    type_name: str
    """
    The type of the item.
    """

    room_number: str
    """
    The number of the room the item is in.
    """

    center_height: float
    """
    The height of the center of the item above the floor, in meters.
    """

    held_items: tuple[ProcthorItem, ...]
    """
    The items on or in this one, without those of an ignored type.
    """

    @classmethod
    def from_json(cls, *, data: dict[str, Any]) -> Self:
        """
        :param data: An item of a house.
        :return: The parsed item.
        """
        type_name, *location_parts = data[ProcthorKey.IDENTIFIER].split("|")
        return cls(
            type_name=type_name,
            room_number=next(part for part in location_parts if part.isdigit()),
            center_height=data[ProcthorKey.POSITION][ProcthorKey.HEIGHT],
            held_items=cls.read_items(data=data.get(ProcthorKey.CHILDREN, [])),
        )

    @classmethod
    def read_items(cls, *, data: list[dict[str, Any]]) -> tuple[Self, ...]:
        """
        :param data: Items of a house.
        :return: The parsed items, without those of an ignored type.
        """
        ignored_types = set(IgnoredProcthorType)
        items = (cls.from_json(data=item) for item in data)
        return tuple(item for item in items if item.type_name not in ignored_types)


@dataclass(kw_only=True)
class ProcthorWorldGraphSource:
    """
    Reads the houses of a ProcTHOR archive.
    """

    archive_path: Path
    """
    A compressed file with one house in JSON per line, such as ``train.jsonl.gz``.
    """

    top_height_tolerance: float = 0.02
    """
    How far the center of an object on top of furniture may be below the top, in meters.
    """

    @cached_property
    def item_types(self) -> dict[str, HouseholdItemType]:
        """
        The types of furniture and of objects with a class, by their ProcTHOR name.
        """
        modeled_types = {
            name: HouseholdItemType.from_annotation_class(annotation_class=value)
            for name, value in vars(semantic_annotations).items()
            if isinstance(value, type) and issubclass(value, SemanticAnnotation)
        }
        unmodeled_furniture = {
            furniture.procthor_name: HouseholdItemType(
                label=type_name_to_words(type_name=furniture.procthor_name),
                category_labels=(type_name_to_words(type_name=Furniture.__name__),),
                is_place=True,
                capabilities=furniture.capabilities,
            )
            for furniture in UnmodeledProcthorFurniture
        }
        renamed_types = {
            renamed.procthor_name: modeled_types.get(
                renamed.cram_name,
                HouseholdItemType(
                    label=type_name_to_words(type_name=renamed.cram_name)
                ),
            )
            for renamed in RenamedProcthorType
        }
        return modeled_types | unmodeled_furniture | renamed_types

    def read_world_graphs(self) -> Iterator[WorldGraph]:
        """
        :return: The graph of each house, in the order of the archive.
        :raises UnknownRoomKind: If a house has a room of no known kind.
        """
        archive_name, *_ = self.archive_path.name.split(".")
        with gzip.open(self.archive_path) as archive:
            for house_number, line in enumerate(archive):
                yield self.read_house(
                    line=line.rstrip(),
                    world_identifier=f"{archive_name}_{house_number:05}",
                )

    def read_house(self, *, line: bytes, world_identifier: str) -> WorldGraph:
        """
        :param line: A house in JSON.
        :param world_identifier: The name of the house.
        :return: The graph of the house.
        :raises UnknownRoomKind: If the house has a room of no known kind.
        """
        house = json.loads(line)
        builder = WorldGraphBuilder()
        rooms = [ProcthorRoom.from_json(data=room) for room in house[ProcthorKey.ROOMS]]
        floors = {
            room.number: builder.add_room(
                kind=type_name_to_room_kind(type_name=room.type_name)
            )
            for room in rooms
        }
        for item in ProcthorItem.read_items(data=house[ProcthorKey.OBJECTS]):
            self.add_item(
                item=item,
                place=floors[item.room_number],
                is_enclosed=False,
                builder=builder,
            )
        return builder.build(
            world_identifier=world_identifier,
            source_digest=sha256(line).hexdigest(),
        )

    def add_item(
        self,
        *,
        item: ProcthorItem,
        place: PlaceNode,
        is_enclosed: bool,
        builder: WorldGraphBuilder,
    ) -> None:
        """
        Add an item and everything it holds. An item that holds something is a place.

        :param item: The item to add.
        :param place: The place the item is at.
        :param is_enclosed: Whether the place hides the item while it is closed.
        :param builder: Collects the world.
        """
        item_type = self.item_types.get(
            item.type_name,
            HouseholdItemType(label=type_name_to_words(type_name=item.type_name)),
        )
        if not item_type.is_place and not item.held_items:
            builder.add_object(
                item_type=item_type, place=place, is_enclosed=is_enclosed
            )
            return
        furniture = builder.add_place(
            item_type=item_type, room_identifier=place.room_identifier
        )
        lowest_center_on_top = 2 * item.center_height - self.top_height_tolerance
        for held_item in item.held_items:
            self.add_item(
                item=held_item,
                place=furniture,
                is_enclosed=PlaceCapability.OPENABLE in furniture.capabilities
                and held_item.center_height < lowest_center_on_top,
                builder=builder,
            )


# %% CRAM worlds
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
        builder = WorldGraphBuilder()
        floors: dict[Room | None, PlaceNode] = {
            room: builder.add_room(
                kind=type_name_to_room_kind(type_name=type(room).__name__)
            )
            for room in self.world.get_semantic_annotations_by_type(Room)
        }
        if not floors:
            floors[None] = builder.add_room(kind=RoomKind.APARTMENT)
        places: dict[HasRootBody | None, PlaceNode] = {
            furniture: builder.add_place(
                item_type=self.read_furniture_type(furniture=furniture),
                room_identifier=floors[self.find_room(item=furniture)].room_identifier,
            )
            for furniture in self.furniture.values()
        }
        for item in self.objects:
            item_type = HouseholdItemType.from_annotation_class(
                annotation_class=type(item)
            )
            if self.is_held(item=item):
                builder.add_held_object(item_type=item_type)
                continue
            furniture = self.find_furniture(item=item)
            place = places.get(furniture) or floors[self.find_room(item=item)]
            builder.add_object(
                item_type=item_type,
                place=place,
                is_enclosed=PlaceCapability.OPENABLE in place.capabilities
                and furniture in self.find_enclosing_furniture(item=item),
            )
        return builder.build(
            world_identifier=world_identifier,
            source_digest=self.compute_digest(builder=builder),
        )

    @staticmethod
    def compute_digest(*, builder: WorldGraphBuilder) -> str:
        """
        :param builder: Everything that was read from a world.
        :return: The SHA-256 digest of it, which does not depend on the identifiers that
            CRAM gives the entities of each new world.
        """
        content = [
            [
                (place.identifier, place.room_identifier, sorted(place.capabilities))
                for place in builder.places
            ],
            [
                (item.identifier, item.place_identifier, item.is_enclosed)
                for item in builder.objects
            ],
            [item.identifier for item in builder.held_objects],
        ]
        return sha256(json.dumps(content).encode()).hexdigest()

    def read_furniture_type(self, *, furniture: HasRootBody) -> HouseholdItemType:
        """
        :param furniture: A piece of furniture.
        :return: The type of its class, which only opens if this piece has a door or a
            drawer.
        """
        item_type = HouseholdItemType.from_annotation_class(
            annotation_class=type(furniture)
        )
        if any(
            isinstance(annotation, (Door, Drawer))
            and self.find_furniture_above(entity=annotation.root) is furniture
            for annotation in self.world.semantic_annotations
        ):
            return item_type
        return replace(
            item_type,
            capabilities=item_type.capabilities - {PlaceCapability.OPENABLE},
        )

    def find_room(self, *, item: HasRootBody) -> Room | None:
        """
        :param item: A piece of furniture or an object.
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
        :param item: A piece of furniture or an object.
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


# %% objects for maps that have none
@dataclass(kw_only=True)
class ObjectSpawner:
    """
    Puts objects onto the furniture of a world graph that has none, such as a predefined
    CRAM map.
    """

    object_classes: tuple[type[IsGraspable], ...] = (
        Apple,
        Mug,
        Cup,
        Bowl,
        Bottle,
        Plate,
        Spoon,
    )
    """
    The kinds of object put into a map.
    """

    minimum_object_count: int = 1
    """
    The fewest objects put into a map.
    """

    maximum_object_count: int = 4
    """
    The most objects put into a map.
    """

    def spawn_objects(
        self, *, world_graph: WorldGraph, random_number_generator: Random
    ) -> WorldGraph:
        """
        :param world_graph: A map.
        :param random_number_generator: Chooses the objects and their furniture.
        :return: The graph itself if it has objects or no furniture whose surface lies
            in plain sight, else the graph with objects on such furniture.
        """
        surfaces = [place for place in world_graph.places if place.has_open_surface]
        if world_graph.objects or not surfaces:
            return world_graph
        builder = WorldGraphBuilder(
            rooms=list(world_graph.rooms),
            places=list(world_graph.places),
            held_objects=list(world_graph.held_objects),
            label_counts=Counter(
                [
                    *(room.kind for room in world_graph.rooms),
                    *(item.label for item in world_graph.places),
                    *(item.label for item in world_graph.held_objects),
                ]
            ),
        )
        for _ in range(
            random_number_generator.randint(
                self.minimum_object_count, self.maximum_object_count
            )
        ):
            builder.add_object(
                item_type=HouseholdItemType.from_annotation_class(
                    annotation_class=random_number_generator.choice(self.object_classes)
                ),
                place=random_number_generator.choice(surfaces),
                is_enclosed=False,
            )
        return builder.build(
            world_identifier=world_graph.world_identifier,
            source_digest=WorldGraphReader.compute_digest(builder=builder),
        )


# %% export
class ProcthorArchiveName(StrEnum):
    """
    The file names of the ProcTHOR archives, one per split of the houses.
    """

    TRAIN = "train.jsonl.gz"
    """
    The houses to train in.
    """

    VALIDATION = "val.jsonl.gz"
    """
    The houses to validate and to decide between variants in.
    """

    TEST = "test.jsonl.gz"
    """
    The houses to test in.
    """


class ExportOption(StrEnum):
    """
    The options of ``gpsr-export-dataset``.
    """

    ARCHIVE_DIRECTORY = "--archive-directory"
    """
    Sets :attr:`DatasetExportCommandLine.archive_directory`.
    """

    OUTPUT_DIRECTORY = "--output-directory"
    """
    Sets :attr:`DatasetExportCommandLine.output_directory`.
    """

    SEED = "--seed"
    """
    Sets :attr:`DatasetExportCommandLine.seed`.
    """

    TRAIN_EPISODES = "--train-episodes"
    """
    Sets :attr:`DatasetExportCommandLine.train_episode_count`.
    """


@dataclass(kw_only=True)
class DatasetExportCommandLine:
    """
    The settings of an export of the dataset started from the command line.
    """

    archive_directory: Path = Path("data/procthor_houses/_archives")
    """
    The folder with the ProcTHOR archives.
    """

    output_directory: Path = Path("data/gpsr_planner_dataset")
    """
    The folder the files of the dataset go into.
    """

    seed: int = 0
    """
    Makes the dataset the same on every run.
    """

    train_episode_count: int = 1500
    """
    How many episodes the training split gets.
    """

    validation_episode_count: int = 200
    """
    How many episodes the validation split gets.
    """

    test_episode_count: int = 200
    """
    How many episodes the test split gets.
    """

    out_of_distribution_episode_count: int = 100
    """
    How many episodes the predefined CRAM maps give for testing.
    """

    benchmark_house_episode_count: int = 170
    """
    How many episodes of the benchmark are in validation houses of its own.
    """

    benchmark_map_episode_count: int = 30
    """
    How many episodes of the benchmark are on the predefined CRAM maps, with other
    instructions than the out-of-distribution split.
    """

    first_benchmark_house: int = 500
    """
    The number of the first house of the validation archive that the benchmark draws
    in. The validation split draws in the houses before it.
    """

    predefined_maps: tuple[type[WorldSource], ...] = (
        KitchenEnvironment,
        ApartmentEnvironment,
    )
    """
    The CRAM maps that no training house resembles.
    """

    @classmethod
    def run(cls) -> None:
        """
        Read the settings from the command line and write the dataset.
        """
        logging.basicConfig(level=logging.INFO)
        settings = cls.from_arguments(arguments=sys.argv[1:])
        manifest = DatasetExporter(
            output_directory=settings.output_directory,
            generator=EpisodeGenerator(
                catalog=CommandCatalog.from_resource(), seed=settings.seed
            ),
        ).export(split_sources=settings.split_sources())
        logging.getLogger(__name__).info(
            "Wrote %s into %s.", manifest.episode_counts, settings.output_directory
        )

    @classmethod
    def from_arguments(cls, *, arguments: list[str]) -> Self:
        """
        :param arguments: The command line after the program name.
        :return: The settings the options set, the defaults for the others.
        """
        defaults = cls()
        parser = argparse.ArgumentParser(
            description="Write the splits of the GPSR planner dataset and its "
            "benchmark."
        )
        parser.add_argument(
            ExportOption.ARCHIVE_DIRECTORY,
            type=Path,
            default=defaults.archive_directory,
            help=f"folder of the ProcTHOR archives (default: {defaults.archive_directory})",
        )
        parser.add_argument(
            ExportOption.OUTPUT_DIRECTORY,
            type=Path,
            default=defaults.output_directory,
            help=f"folder of the dataset (default: {defaults.output_directory})",
        )
        parser.add_argument(
            ExportOption.SEED,
            type=int,
            default=defaults.seed,
            help=f"seed of the episodes (default: {defaults.seed})",
        )
        parser.add_argument(
            ExportOption.TRAIN_EPISODES,
            type=int,
            default=defaults.train_episode_count,
            help=f"episodes of the training split (default: {defaults.train_episode_count})",
        )
        options = parser.parse_args(arguments)
        return cls(
            archive_directory=options.archive_directory,
            output_directory=options.output_directory,
            seed=options.seed,
            train_episode_count=options.train_episodes,
        )

    def split_sources(self) -> list[SplitSource]:
        """
        :return: The worlds of every split and of the benchmark, in the order they are
            drawn.
        """
        return [
            SplitSource(
                split=DatasetSplit.TRAIN,
                world_graphs=self.read_houses(archive_name=ProcthorArchiveName.TRAIN),
                episode_count=self.train_episode_count,
            ),
            SplitSource(
                split=DatasetSplit.VALIDATION,
                world_graphs=islice(
                    self.read_houses(archive_name=ProcthorArchiveName.VALIDATION),
                    self.first_benchmark_house,
                ),
                episode_count=self.validation_episode_count,
            ),
            SplitSource(
                split=DatasetSplit.TEST,
                world_graphs=self.read_houses(archive_name=ProcthorArchiveName.TEST),
                episode_count=self.test_episode_count,
            ),
            SplitSource(
                split=DatasetSplit.OUT_OF_DISTRIBUTION,
                world_graphs=self.furnish_maps(
                    random_number_generator=Random(
                        f"{self.seed}:{DatasetSplit.OUT_OF_DISTRIBUTION}"
                    )
                ),
                episode_count=self.out_of_distribution_episode_count,
            ),
            SplitSource(
                split=DatasetSplit.BENCHMARK,
                world_graphs=islice(
                    self.read_houses(archive_name=ProcthorArchiveName.VALIDATION),
                    self.first_benchmark_house,
                    None,
                ),
                episode_count=self.benchmark_house_episode_count,
            ),
            SplitSource(
                split=DatasetSplit.BENCHMARK,
                world_graphs=self.furnish_maps(
                    random_number_generator=Random(
                        f"{self.seed}:{DatasetSplit.BENCHMARK}"
                    )
                ),
                episode_count=self.benchmark_map_episode_count,
            ),
        ]

    def read_houses(self, *, archive_name: ProcthorArchiveName) -> Iterator[WorldGraph]:
        """
        :param archive_name: The archive of a split of the houses.
        :return: Its houses, in order.
        """
        return ProcthorWorldGraphSource(
            archive_path=self.archive_directory / archive_name
        ).read_world_graphs()

    def furnish_maps(self, *, random_number_generator: Random) -> Iterator[WorldGraph]:
        """
        :param random_number_generator: Chooses the objects of each map.
        :return: The predefined maps in turn, each time with other objects, without
            end.
        """
        maps = [
            WorldGraphReader(world=world_source().create_world()).read_world_graph(
                world_identifier=to_snake_case(world_source.__name__)
            )
            for world_source in self.predefined_maps
        ]
        spawner = ObjectSpawner()
        while True:
            for world_graph in maps:
                yield spawner.spawn_objects(
                    world_graph=world_graph,
                    random_number_generator=random_number_generator,
                )
