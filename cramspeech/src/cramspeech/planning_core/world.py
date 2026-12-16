"""
The world a plan acts in: the rooms of a house, the places in them and the objects at
the places.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property


# %% vocabulary
class RoomKind(StrEnum):
    """
    What a room is for, in the words a person uses for it.
    """

    KITCHEN = "kitchen"
    """
    A room to cook in.
    """

    LIVING_ROOM = "living room"
    """
    A room to sit together in.
    """

    BEDROOM = "bedroom"
    """
    A room to sleep in.
    """

    BATHROOM = "bathroom"
    """
    A room to wash in.
    """

    APARTMENT = "apartment"
    """
    All of a world that is not divided into rooms.
    """


class PlaceCapability(StrEnum):
    """
    What a place can be used for.
    """

    OPENABLE = "openable"
    """
    It has doors or drawers, which hide what is inside while they are closed.
    """

    SUPPORTING_SURFACE = "supporting_surface"
    """
    Objects can be put on top of it.
    """

    SEAT = "seat"
    """
    A person can sit on it.
    """

    BED = "bed"
    """
    A person can lie on it.
    """

    TRASH_RECEPTACLE = "trash_receptacle"
    """
    Trash is thrown into it.
    """

    FLOOR = "floor"
    """
    It is the floor of its room, where the objects lie that are at no furniture.
    """


class ObjectWord(StrEnum):
    """
    The words that name any object.
    """

    OBJECT = "object"
    """
    Any object the robot can pick up, as the official command generator says it.
    """


# %% graph
@dataclass(frozen=True, kw_only=True)
class RoomNode:
    """
    A room of the world.
    """

    identifier: str
    """
    The name plans use for the room, such as ``living_room_1``.
    """

    kind: RoomKind
    """
    What the room is for.
    """

    @property
    def names(self) -> frozenset[str]:
        """
        The names a query finds the room by, in lower case.
        """
        return frozenset({self.identifier.casefold(), self.kind.casefold()})


@dataclass(frozen=True, kw_only=True)
class HouseholdItemNode:
    """
    A place or an object, with the words a person can name it by.
    """

    identifier: str
    """
    The name plans use for the item, such as ``side_table_2``.
    """

    label: str
    """
    The words for its type, such as ``side table``.
    """

    category_labels: tuple[str, ...] = ()
    """
    The words for the more general types it belongs to, the closest first, such as
    ``table`` and ``furniture``.
    """

    @property
    def names(self) -> frozenset[str]:
        """
        The names a query finds the item by, in lower case.
        """
        return frozenset(
            name.casefold()
            for name in (self.identifier, self.label, *self.category_labels)
        )


@dataclass(frozen=True, kw_only=True)
class PlaceNode(HouseholdItemNode):
    """
    A piece of furniture or a floor, where objects can be.
    """

    room_identifier: str
    """
    The room the place is in.
    """

    capabilities: frozenset[PlaceCapability] = frozenset()
    """
    What the place can be used for.
    """

    @property
    def has_open_surface(self) -> bool:
        """
        Whether objects on the place lie in plain sight, since it has a surface and does
        not open.
        """
        return (
            PlaceCapability.SUPPORTING_SURFACE in self.capabilities
            and PlaceCapability.OPENABLE not in self.capabilities
        )


@dataclass(frozen=True, kw_only=True)
class ObjectNode(HouseholdItemNode):
    """
    An object the robot can pick up.
    """

    place_identifier: str
    """
    The place the object is at.
    """

    is_enclosed: bool = False
    """
    Whether the object is inside a place that opens, so that it is out of sight while
    the place is closed. An object on top of such a place is not enclosed.
    """

    @property
    def names(self) -> frozenset[str]:
        """
        Differs from :attr:`HouseholdItemNode.names` in adding *object*, which names any
        object.
        """
        return super().names | {ObjectWord.OBJECT}


@dataclass(frozen=True, kw_only=True)
class WorldGraph:
    """
    All rooms, places and objects of one world, and the objects the robot holds. No two
    of them share an identifier.
    """

    world_identifier: str
    """
    The name of the world, such as ``train_00042``.
    """

    source_digest: str
    """
    The SHA-256 digest of the data the world was read from, which is equal for two
    worlds with the same content.
    """

    rooms: tuple[RoomNode, ...]
    """
    The rooms of the world.
    """

    places: tuple[PlaceNode, ...]
    """
    The floors and the furniture of all rooms.
    """

    objects: tuple[ObjectNode, ...]
    """
    The objects at all places.
    """

    held_objects: tuple[HouseholdItemNode, ...] = ()
    """
    The objects in the hands of the robot, which are at no place.
    """

    @cached_property
    def rooms_by_identifier(self) -> dict[str, RoomNode]:
        """
        The rooms of the world, by their identifiers.
        """
        return {room.identifier: room for room in self.rooms}

    @cached_property
    def places_by_identifier(self) -> dict[str, PlaceNode]:
        """
        The places of the world, by their identifiers.
        """
        return {place.identifier: place for place in self.places}

    @cached_property
    def objects_by_identifier(self) -> dict[str, ObjectNode]:
        """
        The objects at places, by their identifiers.
        """
        return {item.identifier: item for item in self.objects}


@dataclass(frozen=True, kw_only=True)
class WorldSnapshot:
    """
    The world at the moment an instruction is given, as far as a planner may know it.
    """

    world_graph: WorldGraph
    """
    The world as the map shows it, with the objects the robot holds.
    """

    robot_location: str
    """
    The room or place the robot stands at.
    """

    open_containers: frozenset[str] = frozenset()
    """
    The identifiers of the places that stand open.
    """
