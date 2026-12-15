"""
Asking the world with one query of the entity query language: the form of a query, the
views of the world it ranges over, and the answer text.
"""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from dataclasses import dataclass, field
from enum import StrEnum
from functools import cached_property, partial

from krrood.entity_query_language.factories import (
    an,
    and_,
    contains,
    entity,
    not_,
    or_,
    variable_from,
)
from krrood.entity_query_language.query.query import Entity
from krrood.patterns.caching import memoize
from krrood.patterns.classproperty import classproperty
from typing_extensions import Any, Callable

from cramspeech.planning_core.world import (
    PlaceCapability,
    RoomNode,
    WorldGraph,
    WorldSnapshot,
)


# %% vocabulary
class QueryVariable(StrEnum):
    """
    The variables of a query, each ranging over one kind of thing in the world.
    """

    ROOM = "room"
    """
    Ranges over the rooms.
    """

    PLACE = "place"
    """
    Ranges over the places.
    """

    ITEM = "item"
    """
    Ranges over the objects that are visible.
    """

    @property
    def name_paths(self) -> tuple[str, ...]:
        """
        The names a word of a query may match.
        """
        if self is QueryVariable.ROOM:
            return ("room.names",)
        if self is QueryVariable.PLACE:
            return ("place.names", "place.room.names")
        return ("item.names", "item.place.names", "item.room.names")

    @property
    def place_path(self) -> str | None:
        """
        The place a condition on capabilities or openness is about, or none for the
        rooms.
        """
        if self is QueryVariable.ROOM:
            return None
        if self is QueryVariable.PLACE:
            return "place"
        return "item.place"

    def selection_rule(self, *, literal: Callable[[str], str]) -> str:
        """
        :param literal: Writes a fixed text of a query in the rule.
        :return: The rule for this variable with up to four conditions, each a test, a
            combination of two or three tests, or a negated test.
        """
        quote, close, separator = literal("'"), literal(")"), literal(", ")
        word = rf"{quote} [ !#-&(-Z_a-z\u00a0-\ud7ff]{{1,48}} {quote}"
        names = " | ".join(literal(path) for path in self.name_paths)
        tests = [f"{literal('contains(')} ({names}) {separator} {word} {close}"]
        if self.place_path is not None:
            capabilities = " | ".join(
                literal(f"'{capability}'") for capability in PlaceCapability
            )
            tests += [
                f"{literal(f'contains({self.place_path}.capabilities, ')} "
                f"({capabilities}) {close}",
                f"{literal(f'{self.place_path}.is_open')} "
                f"({literal(' == ')} | {literal(' != ')}) "
                f"({literal('True')} | {literal('False')})",
            ]
        test = f"({' | '.join(tests)})"
        combination = (
            f"({literal('and_(')} | {literal('or_(')}) "
            f"{test} ({separator} {test}){{1,2}} {close}"
        )
        condition = f"({test} | {combination} | {literal('not_(')} {test} {close})"
        return (
            f"{literal(f'{self})')} ({literal('.where(')} {condition} "
            f"({separator} {condition}){{0,3}} {close})?"
        )


# %% query
@dataclass(frozen=True, kw_only=True)
class EqlQuery:
    """
    One query of the entity query language over the rooms, places and items of a world,
    the only argument of the world query tool.
    """

    eql: str
    """
    The query text, such as ``an(entity(item).where(contains(item.names, 'apple')))``.
    """

    @classmethod
    def from_object_word(cls, *, word: str) -> EqlQuery:
        """
        :param word: The identifier or a type of an object.
        :return: The query for the visible objects of that name.
        """
        return cls(eql=f"an(entity(item).where(contains(item.names, '{word}')))")

    @classmethod
    def from_room_word(cls, *, word: str) -> EqlQuery:
        """
        :param word: The identifier or the kind of a room.
        :return: The query for the rooms of that name.
        """
        return cls(eql=f"an(entity(room).where(contains(room.names, '{word}')))")

    @classmethod
    def from_place_words(
        cls, *, place_word: str, room_word: str | None = None
    ) -> EqlQuery:
        """
        :param place_word: The identifier or a type of a place.
        :param room_word: The identifier or the kind of the room the place is in, or
            none for any room.
        :return: The query for the places of that name, in that room if one is given.
        """
        conditions = [f"contains(place.names, '{place_word}')"]
        if room_word is not None:
            conditions.append(f"contains(place.room.names, '{room_word}')")
        return cls(eql=f"an(entity(place).where({', '.join(conditions)}))")

    @classmethod
    def grammar_rule(cls, *, literal: Callable[[str], str]) -> str:
        """
        :param literal: Writes a fixed text of a query in the rule.
        :return: The rule of the queries that :attr:`pattern` accepts, valid as a GBNF
            rule and as a verbose regular expression.
        """
        selections = " | ".join(
            variable.selection_rule(literal=literal) for variable in QueryVariable
        )
        return f"{literal('an(entity(')} ({selections}) {literal(')')}"

    @classproperty
    @memoize
    def pattern(cls) -> re.Pattern[str]:
        """
        The queries the world query tool answers.
        """
        return re.compile(cls.grammar_rule(literal=re.escape), re.VERBOSE)

    @property
    def is_well_formed(self) -> bool:
        """
        Whether the query is one the world query tool answers.
        """
        return self.pattern.fullmatch(self.eql) is not None

    @property
    def variable(self) -> QueryVariable:
        """
        The kind of thing a well formed query asks for.
        """
        return next(
            variable
            for variable in QueryVariable
            if self.eql.startswith(f"an(entity({variable})")
        )


# %% views
@dataclass(frozen=True, kw_only=True)
class PlaceView:
    """
    A place as a query sees it.
    """

    identifier: str
    """
    The name plans use for the place.
    """

    names: frozenset[str]
    """
    The words a query finds the place by, in lower case.
    """

    room: RoomNode
    """
    The room the place is in.
    """

    capabilities: frozenset[PlaceCapability]
    """
    What the place can be used for.
    """

    is_open: bool
    """
    Whether the place stands open.
    """


@dataclass(frozen=True, kw_only=True)
class ItemView:
    """
    A visible object as a query sees it.
    """

    identifier: str
    """
    The name plans use for the object.
    """

    names: frozenset[str]
    """
    The words a query finds the object by, in lower case.
    """

    place: PlaceView
    """
    The place the object is at.
    """

    @property
    def room(self) -> RoomNode:
        """
        The room the object is in.
        """
        return self.place.room


# %% answers
@dataclass(frozen=True, kw_only=True)
class WorldQueryResult:
    """
    The answer to a query.
    """

    text: str
    """
    The answer as the model reads it.
    """

    location_identifiers: frozenset[str] = frozenset()
    """
    The rooms and places the text names.
    """

    object_identifiers: frozenset[str] = frozenset()
    """
    The objects the text names.
    """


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

    maximum_returned_matches: int = 16
    """
    How many matches one answer names at most.
    """

    revealed_location_identifiers: set[str] = field(default_factory=set)
    """
    The rooms and places that the answers so far have named.
    """

    revealed_object_identifiers: set[str] = field(default_factory=set)
    """
    The objects that the answers so far have named.
    """

    @classmethod
    def from_snapshot(cls, *, snapshot: WorldSnapshot) -> WorldQueryEngine:
        """
        :param snapshot: The world when the conversation starts.
        :return: The engine of the conversation, which starts with the location of the
            robot revealed.
        """
        return cls(
            world_graph=snapshot.world_graph,
            open_containers=snapshot.open_containers,
            revealed_location_identifiers={snapshot.robot_location},
        )

    @classproperty
    def error_text(cls) -> str:
        """
        The answer to a query that is not well formed.
        """
        example = EqlQuery.from_object_word(word="apple").eql
        return f"EQL error: write one query such as {example}"

    @cached_property
    def place_views(self) -> tuple[PlaceView, ...]:
        """
        Every place of the world, in the order of the world graph.
        """
        return tuple(
            PlaceView(
                identifier=place.identifier,
                names=place.names,
                room=self.world_graph.rooms_by_identifier[place.room_identifier],
                capabilities=place.capabilities,
                is_open=place.identifier in self.open_containers,
            )
            for place in self.world_graph.places
        )

    @cached_property
    def item_views(self) -> tuple[ItemView, ...]:
        """
        Every object that is not hidden inside a closed place, in the order of the
        world graph.
        """
        places = {place.identifier: place for place in self.place_views}
        return tuple(
            ItemView(
                identifier=item.identifier,
                names=item.names,
                place=places[item.place_identifier],
            )
            for item in self.world_graph.objects
            if not item.is_enclosed or item.place_identifier in self.open_containers
        )

    def answer_query(self, *, query: EqlQuery) -> WorldQueryResult:
        """
        :param query: A query of the model.
        :return: The first matches, for a query for items followed by what the robot
            holds, or the error text for a query that is not well formed. Nothing is
            recorded as revealed.
        """
        if not query.is_well_formed:
            return WorldQueryResult(text=self.error_text)
        matches = self.compile_query(query=query).tolist()
        shown = matches[: self.maximum_returned_matches]
        rooms = self.group_by_room(matches=shown)
        lines = [
            self.describe_room(room=room, places=places)
            for room, places in rooms.items()
        ] or ["No matches."]
        if len(matches) > len(shown):
            lines.append(f"More matches: {len(matches) - len(shown)}")
        held_identifiers = (
            [item.identifier for item in self.world_graph.held_objects]
            if query.variable is QueryVariable.ITEM
            else []
        )
        if held_identifiers:
            lines.append(f"holding: {', '.join(held_identifiers)}")
        return WorldQueryResult(
            text="\n".join(lines),
            location_identifiers=frozenset(
                rooms.keys()
                | {place.identifier for places in rooms.values() for place in places}
            ),
            object_identifiers=frozenset(
                identifier
                for places in rooms.values()
                for items in places.values()
                for identifier in items
            )
            | frozenset(held_identifiers),
        )

    def execute_query(self, *, query: EqlQuery) -> WorldQueryResult:
        """
        :param query: A query of the model.
        :return: The answer of :meth:`answer_query`, whose rooms, places and objects
            count as revealed from now on.
        """
        result = self.answer_query(query=query)
        self.revealed_location_identifiers |= result.location_identifiers
        self.revealed_object_identifiers |= result.object_identifiers
        return result

    def group_by_room(
        self, *, matches: list[RoomNode | PlaceView | ItemView]
    ) -> dict[str, dict[PlaceView, list[str]]]:
        """
        :param matches: Rooms, or places, or items.
        :return: For each room in the order of the matches, the places to name with the
            identifiers of the items to name at them. A matching room names all its
            places, a matching place all its visible items, a matching item itself.
        """
        rooms: defaultdict[str, dict[PlaceView, list[str]]] = defaultdict(dict)
        for match in matches:
            match match:
                case RoomNode():
                    rooms[match.identifier].update(
                        {place: [] for place in self.place_views if place.room == match}
                    )
                case PlaceView():
                    rooms[match.room.identifier][match] = [
                        item.identifier
                        for item in self.item_views
                        if item.place == match
                    ]
                case ItemView():
                    rooms[match.room.identifier].setdefault(match.place, []).append(
                        match.identifier
                    )
        return rooms

    def describe_room(self, *, room: str, places: dict[PlaceView, list[str]]) -> str:
        """
        :param room: The identifier of the room to name.
        :param places: The places to name in it, with the items to name at them.
        :return: The room and its places, or the room alone if it has none.
        """
        if not places:
            return room
        return f"{room}: " + ", ".join(
            self.describe_place(place=place, item_identifiers=items)
            for place, items in places.items()
        )

    @staticmethod
    def describe_place(*, place: PlaceView, item_identifiers: list[str]) -> str:
        """
        :param place: The place to name.
        :param item_identifiers: The items to name at it.
        :return: Its identifier, whether it is open if it opens, and the items.
        """
        text = place.identifier
        if PlaceCapability.OPENABLE in place.capabilities:
            text += " [open]" if place.is_open else " [closed]"
        if item_identifiers:
            text += f" ({', '.join(item_identifiers)})"
        return text

    def compile_query(self, *, query: EqlQuery) -> Entity:
        """
        :param query: A well formed query.
        :return: The query as an expression of the entity query language.
        """
        names = {
            QueryVariable.ROOM: variable_from(self.world_graph.rooms),
            QueryVariable.PLACE: variable_from(self.place_views),
            QueryVariable.ITEM: variable_from(self.item_views),
            **{
                function.__name__: function
                for function in (an, and_, contains, entity, not_, or_)
            },
        }
        return self.compile_node(
            node=ast.parse(query.eql, mode="eval").body, names=names
        )

    def compile_node(self, *, node: ast.expr, names: dict[str, Any]) -> Any:
        """
        :param node: A part of a well formed query.
        :param names: The variables and the functions of the query, by name.
        :return: The part as an expression of the entity query language.
        """
        compile_part = partial(self.compile_node, names=names)
        match node:
            case ast.Name(id=name):
                return names[name]
            case ast.Constant(value=str() as word):
                return word.casefold()
            case ast.Constant(value=value):
                return value
            case ast.Call(func=function, args=arguments):
                return compile_part(node=function)(
                    *(compile_part(node=argument) for argument in arguments)
                )
            case ast.Compare(left=left, ops=[ast.Eq()], comparators=[right]):
                return compile_part(node=left) == compile_part(node=right)
            case ast.Compare(left=left, comparators=[right]):
                return compile_part(node=left) != compile_part(node=right)
            case ast.Attribute(value=owner, attr="where"):
                return compile_part(node=owner).where
            case ast.Attribute(value=owner, attr="names"):
                return compile_part(node=owner).names
            case ast.Attribute(value=owner, attr="room"):
                return compile_part(node=owner).room
            case ast.Attribute(value=owner, attr="place"):
                return compile_part(node=owner).place
            case ast.Attribute(value=owner, attr="capabilities"):
                return compile_part(node=owner).capabilities
            case ast.Attribute(value=owner, attr="is_open"):
                return compile_part(node=owner).is_open
