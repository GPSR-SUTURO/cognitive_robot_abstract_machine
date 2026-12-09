"""
Reads worlds into world graphs.

This is the only module of the plan dataset that needs the semantic digital twin.
"""

from __future__ import annotations

import gzip
import json
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum, StrEnum
from functools import cached_property
from hashlib import sha256
from pathlib import Path

from krrood.code_generation.naming import to_snake_case
from semantic_digital_twin.semantic_annotations import semantic_annotations
from semantic_digital_twin.semantic_annotations.mixins import (
    HasDoors,
    HasDrawers,
    HasSeatPlaces,
    HasSupportingSurface,
    IsGraspable,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Armchair,
    Bed,
    Furniture,
    Knife,
    SaltContainer,
    Sponge,
    TrashCan,
    TumbleDryer,
)
from semantic_digital_twin.world_description.world_entity import SemanticAnnotation
from typing_extensions import Any, Iterator, Self

from cramspeech.plan_dataset.exceptions import UnknownRoomKind
from cramspeech.plan_dataset.world import (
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
            PlaceCapability.SUPPORTING_SURFACE: (HasSupportingSurface,),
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
