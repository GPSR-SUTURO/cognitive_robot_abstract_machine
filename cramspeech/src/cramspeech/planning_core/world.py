"""
The world a plan acts in: the rooms of a house, the places in them and the objects at
the places, and the tool a model asks about them.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import MISSING, dataclass, field, fields, replace
from enum import StrEnum
from functools import cached_property

from krrood.entity_query_language.factories import (
    ConditionType,
    contains,
    entity,
    or_,
    variable_from,
)
from krrood.patterns.classproperty import classproperty
from typing_extensions import Self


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
        The names a query finds the room by.
        """
        return frozenset({self.identifier, self.kind})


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
        The names a query finds the item by.
        """
        return frozenset({self.identifier, self.label, *self.category_labels})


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


# %% query
@dataclass(frozen=True, kw_only=True)
class WorldLookup(ABC):
    """
    The arguments of one call of the world query tool, which select the places the
    answer names. The fields are the arguments, those without a default required.
    """

    @abstractmethod
    def conditions(self, *, candidate: MatchedPlace) -> list[ConditionType]:
        """
        :param candidate: A variable over the places of the world.
        :return: The conditions a place passes to be named.
        """

    @classmethod
    def from_arguments(cls, *, arguments: dict[str, str]) -> Self | None:
        """
        :param arguments: The arguments of a tool call, by name.
        :return: The lookup, or none if a required argument is missing or an argument
            is unknown.
        """
        names = {lookup_field.name for lookup_field in fields(cls)}
        required = {
            lookup_field.name
            for lookup_field in fields(cls)
            if lookup_field.default is MISSING
        }
        if not required <= arguments.keys() <= names:
            return None
        return cls(**arguments)

    @classmethod
    @abstractmethod
    def from_object_word(cls, *, word: str) -> Self:
        """
        :param word: The type of an object.
        :return: The lookup for the places where such an object is visible.
        """

    @classmethod
    @abstractmethod
    def from_room_word(cls, *, word: str) -> Self:
        """
        :param word: The identifier or the kind of a room.
        :return: The lookup for the places in such a room.
        """

    @classmethod
    @abstractmethod
    def from_place_words(cls, *, place_word: str, room_word: str | None = None) -> Self:
        """
        :param place_word: The identifier or a type of a place.
        :param room_word: The identifier or the kind of the room the place is in, or
            none for any room.
        :return: The lookup for such places.
        """


@dataclass(frozen=True, kw_only=True)
class WorldQuery(WorldLookup):
    """
    A question for the places that pass every given filter.
    """

    room: str | None = None
    """
    The identifier or the kind of the room the place is in.
    """

    place: str | None = None
    """
    The identifier, the type or a more general type of the place.
    """

    object_name: str | None = None
    """
    The identifier, the type or a more general type of an object visible at the place.
    """

    capability: PlaceCapability | None = None
    """
    What the place can be used for.
    """

    def conditions(self, *, candidate: MatchedPlace) -> list[ConditionType]:
        return [
            contains(names, value)
            for names, value in (
                (candidate.room.names, self.room),
                (candidate.place.names, self.place),
                (candidate.visible_object_names, self.object_name),
                (candidate.place.capabilities, self.capability),
            )
            if value is not None
        ]

    @classmethod
    def from_arguments(cls, *, arguments: dict[str, str]) -> Self | None:
        """
        Differs from :meth:`WorldLookup.from_arguments` in also returning none for a
        capability that is no :class:`PlaceCapability`.
        """
        query = super().from_arguments(arguments=arguments)
        if query is None or query.capability is None:
            return query
        if query.capability not in PlaceCapability:
            return None
        return replace(query, capability=PlaceCapability(query.capability))

    @classmethod
    def from_object_word(cls, *, word: str) -> Self:
        return cls(object_name=word)

    @classmethod
    def from_room_word(cls, *, word: str) -> Self:
        return cls(room=word)

    @classmethod
    def from_place_words(cls, *, place_word: str, room_word: str | None = None) -> Self:
        return cls(room=room_word, place=place_word)


@dataclass(frozen=True, kw_only=True)
class LocatedSearch(WorldLookup):
    """
    A search for one word, which a room, a place, a visible object or a capability of
    the place has to match, optionally limited to a room or place.
    """

    query: str
    """
    The identifier, kind or type of the room, the place or a visible object, or a
    capability of the place.
    """

    location: str | None = None
    """
    The identifier, kind or type of the room or of the place itself.
    """

    def conditions(self, *, candidate: MatchedPlace) -> list[ConditionType]:
        query_condition = or_(
            contains(candidate.room.names, self.query),
            contains(candidate.place.names, self.query),
            contains(candidate.visible_object_names, self.query),
            contains(candidate.place.capabilities, self.query),
        )
        if self.location is None:
            return [query_condition]
        return [
            query_condition,
            or_(
                contains(candidate.room.names, self.location),
                contains(candidate.place.names, self.location),
            ),
        ]

    @classmethod
    def from_object_word(cls, *, word: str) -> Self:
        return cls(query=word)

    @classmethod
    def from_room_word(cls, *, word: str) -> Self:
        return cls(query=word)

    @classmethod
    def from_place_words(cls, *, place_word: str, room_word: str | None = None) -> Self:
        return cls(query=place_word, location=room_word)


class QuerySignature(StrEnum):
    """
    The arguments the world query tool takes.
    """

    FILTERS = "filters"
    """
    The filters of :class:`WorldQuery`: room, place, visible object and capability.
    """

    QUERY_AND_LOCATION = "query_and_location"
    """
    The word and the optional location of :class:`LocatedSearch`.
    """

    @property
    def lookup_type(self) -> type[WorldLookup]:
        """
        The arguments of one call.
        """
        if self is QuerySignature.FILTERS:
            return WorldQuery
        return LocatedSearch


@dataclass(frozen=True, kw_only=True)
class MatchedPlace:
    """
    A place as the answer to a query shows it.
    """

    room: RoomNode
    """
    The room the place is in.
    """

    place: PlaceNode
    """
    The place itself.
    """

    is_open: bool
    """
    Whether the place stands open.
    """

    visible_objects: tuple[ObjectNode, ...]
    """
    All objects at the place that are not hidden inside it.
    """

    @property
    def visible_object_names(self) -> frozenset[str]:
        """
        The names a query finds the visible objects by.
        """
        return frozenset().union(*(item.names for item in self.visible_objects))


@dataclass(frozen=True, kw_only=True)
class WorldQueryResult:
    """
    The answer to a query.
    """

    matches: tuple[MatchedPlace, ...]
    """
    The places the answer names.
    """

    truncated_count: int
    """
    How many further places match but are left out.
    """

    text: str
    """
    The answer as the model reads it.
    """


# %% text of an answer
@dataclass(kw_only=True)
class WorldResponseFormatter(ABC):
    """
    Writes the answer to a query as text.
    """

    @abstractmethod
    def render_query_matches(
        self, *, matches: tuple[MatchedPlace, ...], truncated_count: int
    ) -> str:
        """
        :param matches: The places to name.
        :param truncated_count: How many further places match.
        :return: Text with the identifiers of the places, their rooms and their visible
            objects, and of nothing else.
        """

    @classproperty
    def no_match_text(cls) -> str:
        """
        The answer when no place matches.
        """
        return "No place matches."

    @staticmethod
    def render_place(*, match: MatchedPlace) -> str:
        """
        :param match: The place to name.
        :return: Its identifier, whether it is open if it opens, and its visible objects.
        """
        text = match.place.identifier
        if PlaceCapability.OPENABLE in match.place.capabilities:
            text += " [open]" if match.is_open else " [closed]"
        if match.visible_objects:
            text += f" ({', '.join(item.identifier for item in match.visible_objects)})"
        return text


@dataclass(kw_only=True)
class CompactRoomLineFormatter(WorldResponseFormatter):
    """
    Writes one line per room, such as ``kitchen_1: fridge_1 [closed], table_1 (cup_1)``.
    """

    def render_query_matches(
        self, *, matches: tuple[MatchedPlace, ...], truncated_count: int
    ) -> str:
        if not matches:
            return self.no_match_text
        places_by_room: defaultdict[str, list[str]] = defaultdict(list)
        for match in matches:
            places_by_room[match.room.identifier].append(self.render_place(match=match))
        lines = [
            f"{room}: {', '.join(places)}" for room, places in places_by_room.items()
        ]
        if truncated_count:
            lines.append(f"More matching places: {truncated_count}")
        return "\n".join(lines)


@dataclass(kw_only=True)
class BulletListFormatter(WorldResponseFormatter):
    """
    Writes one bullet per place, such as ``- kitchen_1: fridge_1 [closed] (cup_1)``.
    """

    def render_query_matches(
        self, *, matches: tuple[MatchedPlace, ...], truncated_count: int
    ) -> str:
        if not matches:
            return self.no_match_text
        lines = [
            f"- {match.room.identifier}: {self.render_place(match=match)}"
            for match in matches
        ]
        if truncated_count:
            lines.append(f"- {truncated_count} more matching places")
        return "\n".join(lines)


class ResponseKey(StrEnum):
    """
    The keys of an answer of :class:`JsonFormatter`.
    """

    PLACES = "places"
    """
    The places the answer names.
    """

    ROOM = "room"
    """
    The room of a place.
    """

    PLACE = "place"
    """
    The identifier of a place.
    """

    OPEN = "open"
    """
    Whether a place that opens stands open.
    """

    OBJECTS = "objects"
    """
    The visible objects at a place.
    """

    MORE_PLACES = "more_places"
    """
    How many further places match.
    """


@dataclass(kw_only=True)
class JsonFormatter(WorldResponseFormatter):
    """
    Writes the places as one line of JSON, such as
    ``{"places": [{"room": "kitchen_1", "place": "fridge_1", "open": false}]}``.
    """

    def render_query_matches(
        self, *, matches: tuple[MatchedPlace, ...], truncated_count: int
    ) -> str:
        if not matches:
            return self.no_match_text
        answer: dict[str, object] = {
            ResponseKey.PLACES: [self.describe_place(match=match) for match in matches]
        }
        if truncated_count:
            answer[ResponseKey.MORE_PLACES] = truncated_count
        return json.dumps(answer, ensure_ascii=False)

    @staticmethod
    def describe_place(*, match: MatchedPlace) -> dict[str, object]:
        """
        :param match: The place to name.
        :return: Its room and identifier, whether it is open if it opens, and its
            visible objects if it has any.
        """
        description: dict[str, object] = {
            ResponseKey.ROOM: match.room.identifier,
            ResponseKey.PLACE: match.place.identifier,
        }
        if PlaceCapability.OPENABLE in match.place.capabilities:
            description[ResponseKey.OPEN] = match.is_open
        if match.visible_objects:
            description[ResponseKey.OBJECTS] = [
                item.identifier for item in match.visible_objects
            ]
        return description


class WorldResponseFormat(StrEnum):
    """
    The ways the text of an answer of the world query tool can look.
    """

    COMPACT_ROOM_LINES = "compact_room_lines"
    """
    One line per room, written by :class:`CompactRoomLineFormatter`.
    """

    BULLET_LIST = "bullet_list"
    """
    One bullet per place, written by :class:`BulletListFormatter`.
    """

    JSON = "json"
    """
    One line of JSON, written by :class:`JsonFormatter`.
    """

    @property
    def formatter(self) -> WorldResponseFormatter:
        """
        Writes answers in this format.
        """
        if self is WorldResponseFormat.COMPACT_ROOM_LINES:
            return CompactRoomLineFormatter()
        if self is WorldResponseFormat.BULLET_LIST:
            return BulletListFormatter()
        return JsonFormatter()


# %% query tool
@dataclass(kw_only=True)
class WorldQueryEngine:
    """
    Answers the queries of one conversation and remembers what it has revealed.
    """

    world_graph: WorldGraph
    """
    The world as the map shows it.
    """

    open_containers: frozenset[str] = frozenset()
    """
    The identifiers of the places that stand open.
    """

    response_formatter: WorldResponseFormatter = field(
        default_factory=CompactRoomLineFormatter
    )
    """
    Writes the text of the answers.
    """

    maximum_returned_places: int = 16
    """
    How many places one answer names at most.
    """

    revealed_location_identifiers: set[str] = field(default_factory=set)
    """
    The rooms and places that the answers so far have named.
    """

    revealed_object_identifiers: set[str] = field(default_factory=set)
    """
    The objects that the answers so far have named.
    """

    def execute_query(self, *, query: WorldLookup) -> WorldQueryResult:
        """
        :param query: The arguments of a call of the tool.
        :return: The first matching places in the order of the world graph.
        """
        all_matches = self.find_matches(query=query)
        matches = all_matches[: self.maximum_returned_places]
        for match in matches:
            self.revealed_location_identifiers |= {
                match.room.identifier,
                match.place.identifier,
            }
            self.revealed_object_identifiers |= {
                item.identifier for item in match.visible_objects
            }
        truncated_count = len(all_matches) - len(matches)
        return WorldQueryResult(
            matches=matches,
            truncated_count=truncated_count,
            text=self.response_formatter.render_query_matches(
                matches=matches, truncated_count=truncated_count
            ),
        )

    def find_matches(self, *, query: WorldLookup) -> tuple[MatchedPlace, ...]:
        """
        :param query: The arguments of a call of the tool.
        :return: All matching places in the order of the world graph.
        """
        candidate = variable_from(self.describe_places())
        matches = entity(candidate)
        for condition in query.conditions(candidate=candidate):
            matches = matches.where(condition)
        return tuple(matches.evaluate())

    def describe_places(self) -> list[MatchedPlace]:
        """
        :return: Every place of the world with what is visible at it.
        """
        visible_objects: defaultdict[str, list[ObjectNode]] = defaultdict(list)
        for item in self.world_graph.objects:
            if not item.is_enclosed or item.place_identifier in self.open_containers:
                visible_objects[item.place_identifier].append(item)
        return [
            MatchedPlace(
                room=self.world_graph.rooms_by_identifier[place.room_identifier],
                place=place,
                is_open=place.identifier in self.open_containers,
                visible_objects=tuple(visible_objects[place.identifier]),
            )
            for place in self.world_graph.places
        ]
