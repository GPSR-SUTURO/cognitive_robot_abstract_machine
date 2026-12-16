"""
What the steps of a plan do to a world: the state of one moment, the step that changes
it or the reason the step cannot run, and the situations an episode starts in.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import cached_property
from random import Random

from krrood.patterns.caching import memoize
from krrood.patterns.classproperty import classproperty
from typing_extensions import Callable

from cramspeech.plan_dataset.exceptions import (
    SeveralObjectsHeld,
)
from cramspeech.planning_core.plan_language import (
    PersonFeature,
    PersonName,
    PlanAction,
    SayToken,
)
from cramspeech.planning_core.world import (
    ObjectNode,
    PlaceCapability,
    PlaceNode,
    WorldGraph,
    WorldSnapshot,
)


# %% failures
class FailureKind(StrEnum):
    """
    The reasons a step cannot run.
    """

    UNREVEALED_ENTITY = "unrevealed_entity"
    """
    The step names a location, or an object or person by identifier, that the robot
    was not shown or that does not exist.
    """

    UNKNOWN_ENTITY = "unknown_entity"
    """
    The step names a person who is neither in the world under that name nor bound to
    the words by a search.
    """

    NOT_OPENABLE = "not_openable"
    """
    The robot opens or closes a location that does not open.
    """

    NOT_A_PLACE = "not_a_place"
    """
    The robot puts an object into a room instead of onto a place in it.
    """

    WRONG_LOCATION = "wrong_location"
    """
    The robot does not stand where the step needs it to.
    """

    HAND_NOT_EMPTY = "hand_not_empty"
    """
    The robot picks up an object or opens a container while it holds an object.
    """

    NOT_HOLDING_OBJECT = "not_holding_object"
    """
    The robot places or gives an object it does not hold.
    """

    OBJECT_NOT_FOUND = "object_not_found"
    """
    The robot looks for or picks up an object that is not there.
    """

    OBJECT_NOT_DISCOVERED = "object_not_discovered"
    """
    The robot picks up an object by words that no search of the plan bound.
    """

    OBJECT_MAPPED_ELSEWHERE = "object_mapped_elsewhere"
    """
    The robot picks up an object by identifier where neither the map nor a search put
    it, so it could only know by chance that the object is there.
    """

    PERSON_NOT_FOUND = "person_not_found"
    """
    The robot looks for a person, and nobody it sees fits the words.
    """

    FEATURE_UNKNOWN = "feature_unknown"
    """
    The robot finds out a feature the person does not show, such as the gesture of a
    person who makes none.
    """

    CONTAINER_ALREADY_OPEN = "container_already_open"
    """
    The robot opens a container that is open.
    """

    CONTAINER_CLOSED = "container_closed"
    """
    The robot closes a closed container, or reaches into it.
    """

    MISSING_RESULT = "missing_result"
    """
    The robot says the result before a step produced one.
    """

    NO_LISTENER = "no_listener"
    """
    The robot speaks while nobody stands beside it.
    """


# %% people
class PersonPosture(StrEnum):
    """
    The postures RoboKudo tells apart.
    """

    SITTING = "sitting"
    """
    The person is seated.
    """

    STANDING = "standing"
    """
    The person stands upright.
    """

    LAYING = "laying"
    """
    The person lies down.
    """


class PersonGesture(StrEnum):
    """
    The gestures RoboKudo tells apart.
    """

    NONE = "No gesture"
    """
    The person makes no gesture.
    """

    WAVING = "waving"
    """
    The person waves.
    """

    RAISING_LEFT_ARM = "raising left arm"
    """
    The person raises their left arm.
    """

    RAISING_RIGHT_ARM = "raising right arm"
    """
    The person raises their right arm.
    """

    POINTING_LEFT = "pointing left"
    """
    The person points to the left.
    """

    POINTING_RIGHT = "pointing right"
    """
    The person points to the right.
    """


class ClothingColor(StrEnum):
    """
    The clothing colors RoboKudo and the RoboCup@Home rules tell apart.
    """

    BLUE = "blue"
    """
    Blue clothing.
    """

    YELLOW = "yellow"
    """
    Yellow clothing.
    """

    BLACK = "black"
    """
    Black clothing.
    """

    WHITE = "white"
    """
    White clothing.
    """

    RED = "red"
    """
    Red clothing.
    """

    ORANGE = "orange"
    """
    Orange clothing.
    """

    GRAY = "gray"
    """
    Gray clothing.
    """


class ClothingItem(StrEnum):
    """
    The garments RoboKudo and the RoboCup@Home rules tell apart. Each takes an *s* in
    the plural.
    """

    T_SHIRT = "t shirt"
    """
    A short-sleeved T-shirt.
    """

    SHIRT = "shirt"
    """
    A collared or button-up shirt.
    """

    BLOUSE = "blouse"
    """
    A blouse.
    """

    SWEATER = "sweater"
    """
    A knitted sweater or pullover.
    """

    COAT = "coat"
    """
    An overcoat.
    """

    JACKET = "jacket"
    """
    A jacket.
    """


class GuestName(StrEnum):
    """
    The names of the guests of the official RoboCup@Home command generator of 2024.
    """

    ADEL = "Adel"
    """
    A guest called Adel.
    """

    ANGEL = "Angel"
    """
    A guest called Angel.
    """

    AXEL = "Axel"
    """
    A guest called Axel.
    """

    CHARLIE = "Charlie"
    """
    A guest called Charlie.
    """

    JANE = "Jane"
    """
    A guest called Jane.
    """

    JULES = "Jules"
    """
    A guest called Jules.
    """

    MORGAN = "Morgan"
    """
    A guest called Morgan.
    """

    PARIS = "Paris"
    """
    A guest called Paris.
    """

    ROBIN = "Robin"
    """
    A guest called Robin.
    """

    SIMONE = "Simone"
    """
    A guest called Simone.
    """


class PersonWord(StrEnum):
    """
    The words that name any person.
    """

    PERSON = "person"
    """
    Any person but the operator, as the official command generator says it.
    """


@dataclass(frozen=True, kw_only=True)
class PersonDescription:
    """
    The words for people who share a gesture, a posture or clothing.
    """

    singular: str
    """
    The words for one such person, such as *waving person*.
    """

    plural: str
    """
    The words for several, such as *waving persons*.
    """


@dataclass(frozen=True, kw_only=True)
class PersonState:
    """
    Where a person is and what the robot can see of them.
    """

    name: str
    """
    How plans call the person.
    """

    location_identifier: str
    """
    The room or place the person is at.
    """

    posture: PersonPosture | None = None
    """
    The posture of the person, or none if unknown.
    """

    gesture: PersonGesture = PersonGesture.NONE
    """
    The gesture the person makes.
    """

    clothing_color: ClothingColor | None = None
    """
    The color of the clothing of the person, or none if unknown.
    """

    clothing_item: ClothingItem | None = None
    """
    The garment the person wears, or none if unknown.
    """

    location_after_meeting: str | None = None
    """
    The room the person walks to once a search of the robot found them, or none if
    they stay.
    """

    @classproperty
    @memoize
    def gesture_descriptions(cls) -> dict[PersonGesture, PersonDescription]:
        """
        The words of the official command generator for the people of each gesture.
        """
        return {
            PersonGesture.WAVING: PersonDescription(
                singular="waving person", plural="waving persons"
            ),
            PersonGesture.RAISING_LEFT_ARM: PersonDescription(
                singular="person raising their left arm",
                plural="persons raising their left arm",
            ),
            PersonGesture.RAISING_RIGHT_ARM: PersonDescription(
                singular="person raising their right arm",
                plural="persons raising their right arm",
            ),
            PersonGesture.POINTING_LEFT: PersonDescription(
                singular="person pointing to the left",
                plural="persons pointing to the left",
            ),
            PersonGesture.POINTING_RIGHT: PersonDescription(
                singular="person pointing to the right",
                plural="persons pointing to the right",
            ),
        }

    @classproperty
    @memoize
    def posture_descriptions(cls) -> dict[PersonPosture, PersonDescription]:
        """
        The words of the official command generator for the people of each posture.
        """
        return {
            PersonPosture.SITTING: PersonDescription(
                singular="sitting person", plural="sitting persons"
            ),
            PersonPosture.STANDING: PersonDescription(
                singular="standing person", plural="standing persons"
            ),
            PersonPosture.LAYING: PersonDescription(
                singular="lying person", plural="lying persons"
            ),
        }

    @cached_property
    def clothing(self) -> str | None:
        """
        The clothing of the person as the robot says it, such as *red jacket*, or none
        if unknown.
        """
        words = [
            words
            for words in (self.clothing_color, self.clothing_item)
            if words is not None
        ]
        return " ".join(words) if words else None

    @cached_property
    def plural_clothing(self) -> str | None:
        """
        The clothing of several people who dress alike, such as *red jackets*, or none
        unless both color and garment are known.
        """
        if self.clothing_color is None or self.clothing_item is None:
            return None
        return f"{self.clothing}s"

    @cached_property
    def clothing_description(self) -> PersonDescription | None:
        """
        The words of the official command generator for the people who wear this
        clothing, or none unless both color and garment are known.
        """
        if self.plural_clothing is None:
            return None
        article = "an" if self.clothing[0] in "aeiou" else "a"
        return PersonDescription(
            singular=f"person wearing {article} {self.clothing}",
            plural=f"people wearing {self.plural_clothing}",
        )

    @cached_property
    def spoken_names(self) -> frozenset[str]:
        """
        Every group of words that fits the person, in lower case: the name, *person*
        for anyone but the operator, and the singular and plural of the descriptions
        of the gesture, the posture and the clothing.
        """
        descriptions = [
            self.gesture_descriptions.get(self.gesture),
            self.posture_descriptions.get(self.posture),
            self.clothing_description,
        ]
        anyone = () if self.name == PersonName.OPERATOR else (PersonWord.PERSON,)
        return frozenset(
            words.casefold()
            for words in (
                self.name,
                *anyone,
                *(
                    words
                    for description in descriptions
                    if description is not None
                    for words in (description.singular, description.plural)
                ),
            )
        )

    def describe_feature(self, *, feature: PersonFeature) -> str | None:
        """
        :param feature: The feature the robot finds out.
        :return: The feature as the robot says it, or none if the person does not show
            it.
        """
        return {
            PersonFeature.NAME: self.name,
            PersonFeature.POSE: self.posture,
            PersonFeature.GESTURE: (
                None if self.gesture is PersonGesture.NONE else self.gesture
            ),
            PersonFeature.CLOTHING: self.clothing,
        }[feature]


# %% state
@dataclass(frozen=True, kw_only=True)
class ObjectLocation:
    """
    Where one object is.
    """

    object_identifier: str
    """
    The object.
    """

    location_identifier: str
    """
    The place the object is at, or the name of the person who was given it.
    """

    is_enclosed: bool = False
    """
    Whether the object is inside a place that opens, so that it is out of sight and out
    of reach while the place is closed.
    """


@dataclass(frozen=True, kw_only=True)
class Discovery:
    """
    What one search of the plan found.
    """

    words: str
    """
    The words of the search, in lower case.
    """

    found_identifiers: tuple[str, ...]
    """
    The identifiers of the objects, or the names of the people, that fit the words, the
    one the robot went to first.
    """

    def replace_in(self, *, discoveries: frozenset[Discovery]) -> frozenset[Discovery]:
        """
        :param discoveries: What earlier searches found.
        :return: The discoveries with this one in place of an earlier search for the
            same words.
        """
        return frozenset(
            discovery for discovery in discoveries if discovery.words != self.words
        ) | {self}


@dataclass(frozen=True, kw_only=True)
class EscortRecord:
    """
    One person the robot followed or guided.
    """

    person_name: str
    """
    The name of the person.
    """

    action: PlanAction
    """
    Whether the robot followed or guided the person.
    """

    destination: str | None = None
    """
    Where the person and the robot arrived, or none if the robot followed without a
    destination.
    """


@dataclass(frozen=True, kw_only=True)
class FoundOutRecord:
    """
    One feature of a person the robot found out.
    """

    person_name: str
    """
    The name of the person.
    """

    feature: PersonFeature
    """
    The feature.
    """


@dataclass(frozen=True, kw_only=True)
class SpokenRecord:
    """
    One utterance of the robot.
    """

    listener_name: str
    """
    The person beside the robot who heard it.
    """

    text: str
    """
    The words or the token the robot said, with the result in place of
    :attr:`SayToken.RESULT`.
    """


@dataclass(frozen=True, kw_only=True)
class SymbolicState:
    """
    One moment of an episode: where the robot, the objects and the people are, what the
    map shows, and what the plan has found and said so far.
    """

    robot_location: str
    """
    The room or place the robot is at.
    """

    held_object_identifier: str | None = None
    """
    The object in the hand of the robot, or none while the hand is empty.
    """

    object_locations: frozenset[ObjectLocation]
    """
    Where each object that is not in the hand really is.
    """

    believed_object_locations: frozenset[ObjectLocation]
    """
    Where the map and the steps so far put each object the robot knows of.
    """

    open_containers: frozenset[str] = frozenset()
    """
    The places that open and stand open.
    """

    people: tuple[PersonState, ...]
    """
    The people in the world.
    """

    believed_people: tuple[PersonState, ...]
    """
    The people the map and the steps so far put somewhere.
    """

    person_beside_robot: str | None = None
    """
    The name of the person the robot stands beside, or none.
    """

    discovered_objects: frozenset[Discovery] = frozenset()
    """
    What the searches of the plan for objects found, one entry for each set of words.
    """

    discovered_people: frozenset[Discovery] = frozenset()
    """
    What the searches of the plan for people found, one entry for each set of words.
    """

    last_result: str | None = None
    """
    What the last count or comparing search produced, until the robot says it.
    """

    speech_log: tuple[SpokenRecord, ...] = ()
    """
    What the robot said, in order.
    """

    escort_log: tuple[EscortRecord, ...] = ()
    """
    The people the robot followed or guided, in order.
    """

    found_out_log: tuple[FoundOutRecord, ...] = ()
    """
    The features of people the robot found out, in order.
    """

    answered_people: tuple[str, ...] = ()
    """
    The names of the people whose question the robot answered, in order.
    """

    @cached_property
    def object_places(self) -> dict[str, ObjectLocation]:
        """
        Where each object really is, by its identifier.
        """
        return {
            location.object_identifier: location for location in self.object_locations
        }

    @cached_property
    def believed_object_places(self) -> dict[str, ObjectLocation]:
        """
        Where the robot believes each object it knows of is, by its identifier.
        """
        return {
            location.object_identifier: location
            for location in self.believed_object_locations
        }

    @cached_property
    def discovered_identifiers(self) -> dict[str, tuple[str, ...]]:
        """
        The objects each search found, by the words of the search.
        """
        return {
            discovery.words: discovery.found_identifiers
            for discovery in self.discovered_objects
        }

    @cached_property
    def discovered_names(self) -> dict[str, tuple[str, ...]]:
        """
        The names of the people each search found, by the words of the search.
        """
        return {
            discovery.words: discovery.found_identifiers
            for discovery in self.discovered_people
        }

    def is_reachable(self, *, location: ObjectLocation) -> bool:
        """
        :param location: Where an object is.
        :return: Whether no closed container hides the object.
        """
        return (
            not location.is_enclosed
            or location.location_identifier in self.open_containers
        )

    @cached_property
    def people_by_name(self) -> dict[str, PersonState]:
        """
        The people in the world, by their names.
        """
        return {person.name: person for person in self.people}

    @cached_property
    def believed_people_by_name(self) -> dict[str, PersonState]:
        """
        The people the robot knows of, by their names.
        """
        return {person.name: person for person in self.believed_people}

    def hide_operator_location(self) -> SymbolicState:
        """
        :return: The moment in which the robot believes the operator at a location of
            their own that is no room or place, so that a plan has to go to them.
        """
        return replace(
            self,
            believed_people=tuple(
                replace(person, location_identifier=PersonName.OPERATOR)
                if person.name == PersonName.OPERATOR
                else person
                for person in self.believed_people
            ),
        )

    def move_person(self, *, name: str, location_identifier: str) -> SymbolicState:
        """
        :param name: The name of a person.
        :param location_identifier: Where the person goes.
        :return: The moment after the person went there, in the truth and in the
            belief, to stay.
        """
        moved = lambda person: (
            replace(
                person,
                location_identifier=location_identifier,
                location_after_meeting=None,
            )
            if person.name == name
            else person
        )
        return replace(
            self,
            people=tuple(map(moved, self.people)),
            believed_people=tuple(map(moved, self.believed_people)),
        )

    def to_believed_snapshot(self, *, world_graph: WorldGraph) -> WorldSnapshot:
        """
        :param world_graph: The world as it was mapped.
        :return: This moment as the robot knows it, whose map has each object at the
            place the robot believes it is, without the objects the belief lacks, and the
            object in the hand as held.
        """
        items = {
            item.identifier: item
            for item in (*world_graph.objects, *world_graph.held_objects)
        }
        believed_places = self.believed_object_places
        return WorldSnapshot(
            world_graph=replace(
                world_graph,
                objects=tuple(
                    ObjectNode(
                        identifier=identifier,
                        label=items[identifier].label,
                        category_labels=items[identifier].category_labels,
                        place_identifier=believed_places[
                            identifier
                        ].location_identifier,
                        is_enclosed=believed_places[identifier].is_enclosed,
                    )
                    for identifier in items
                    if identifier in believed_places
                    and believed_places[identifier].location_identifier
                    in world_graph.places_by_identifier
                ),
                held_objects=tuple(
                    item
                    for identifier, item in items.items()
                    if identifier == self.held_object_identifier
                ),
            ),
            robot_location=self.robot_location,
            open_containers=self.open_containers,
        )

    @classmethod
    def from_world_graph(
        cls,
        *,
        world_graph: WorldGraph,
        robot_location: str,
        operator_location: str,
    ) -> SymbolicState:
        """
        :param world_graph: The world as it is.
        :param robot_location: The room or place the robot starts at.
        :param operator_location: The room or place the operator waits at.
        :return: The state in which everything is where the graph puts it, every
            container is closed, and the map shows every object a closed container does
            not hide.
        :raises SeveralObjectsHeld: If the robot holds more than one object.
        """
        operator = PersonState(
            name=PersonName.OPERATOR, location_identifier=operator_location
        )
        if len(world_graph.held_objects) > 1:
            raise SeveralObjectsHeld(
                object_identifiers=tuple(
                    item.identifier for item in world_graph.held_objects
                )
            )
        locations = frozenset(
            ObjectLocation(
                object_identifier=item.identifier,
                location_identifier=item.place_identifier,
                is_enclosed=item.is_enclosed,
            )
            for item in world_graph.objects
        )
        return cls(
            robot_location=robot_location,
            held_object_identifier=next(
                (item.identifier for item in world_graph.held_objects), None
            ),
            object_locations=locations,
            believed_object_locations=frozenset(
                location for location in locations if not location.is_enclosed
            ),
            people=(operator,),
            believed_people=(operator,),
        )


# %% perception
@dataclass(kw_only=True)
class PerceptionOracle(ABC):
    """
    Decides what the robot finds when it looks.
    """

    @abstractmethod
    def read_object_places(self, *, state: SymbolicState) -> dict[str, ObjectLocation]:
        """
        :param state: The current moment.
        :return: Where the objects the robot can find are, by their identifiers.
        """

    @abstractmethod
    def read_people(self, *, state: SymbolicState) -> dict[str, PersonState]:
        """
        :param state: The current moment.
        :return: The people the robot can find, by their names.
        """

    @abstractmethod
    def read_result(self, *, value: str | None) -> str | None:
        """
        :param value: What the robot would see if it counts, compares or finds out in
            the world as it is, or none if the person does not show the feature.
        :return: The result the robot gets when it counts, compares or finds out.
        """


@dataclass(kw_only=True)
class BeliefOracle(PerceptionOracle):
    """
    Finds objects and people where the map and the plan put them, so that a planner
    never learns what the map hides.
    """

    def read_object_places(self, *, state: SymbolicState) -> dict[str, ObjectLocation]:
        return state.believed_object_places

    def read_people(self, *, state: SymbolicState) -> dict[str, PersonState]:
        return state.believed_people_by_name

    def read_result(self, *, value: str | None) -> str | None:
        return SayToken.RESULT


@dataclass(kw_only=True)
class TruthOracle(PerceptionOracle):
    """
    Finds objects and people where they really are, as when a plan runs.
    """

    def read_object_places(self, *, state: SymbolicState) -> dict[str, ObjectLocation]:
        return state.object_places

    def read_people(self, *, state: SymbolicState) -> dict[str, PersonState]:
        return state.people_by_name

    def read_result(self, *, value: str | None) -> str | None:
        return value


# %% situations
class SituationKind(StrEnum):
    """
    How the map of an episode differs from the truth when it starts.
    """

    CLEAN_MAP = "clean_map"
    """
    The map shows every object that no closed container hides, where it is.
    """

    OPEN_CONTAINER = "open_container"
    """
    One container that holds objects stands open, and the map shows what it holds.
    """

    STALE_OBJECT_LOCATION = "stale_object_location"
    """
    One object has moved to other furniture since the map was made.
    """

    UNMAPPED_OBJECT = "unmapped_object"
    """
    One object the robot could see is missing from the map.
    """

    ROBOT_HOLDING_OBJECT = "robot_holding_object"
    """
    The robot holds one object when the episode starts.
    """

    OCCUPIED_HAND = "occupied_hand"
    """
    The robot holds one object when the episode starts that the instruction does not
    mention, and needs its hand for another one.
    """

    UNFULFILLABLE_TARGET = "unfulfillable_target"
    """
    Every object of one type is gone from the world and the map, so that a command for
    it cannot be carried out.
    """


@dataclass(frozen=True, kw_only=True)
class Situation:
    """
    The state an episode starts in.
    """

    kind: SituationKind
    """
    How the map differs from the truth.
    """

    state: SymbolicState
    """
    The first moment of the episode.
    """

    changed_identifier: str | None = None
    """
    The container or object the situation changed, or none on a clean map.
    """


@dataclass(kw_only=True)
class SituationPerturber:
    """
    Turns the clean first moment of an episode into each situation.
    """

    world_graph: WorldGraph
    """
    The world of the episode.
    """

    @cached_property
    def situation_changes(
        self,
    ) -> dict[SituationKind, Callable[..., Situation | None]]:
        """
        The method that makes each situation.
        """
        return {
            SituationKind.CLEAN_MAP: self.keep_clean_map,
            SituationKind.OPEN_CONTAINER: self.open_container,
            SituationKind.STALE_OBJECT_LOCATION: self.move_object,
            SituationKind.UNMAPPED_OBJECT: self.unmap_object,
            SituationKind.ROBOT_HOLDING_OBJECT: self.hold_object,
            SituationKind.OCCUPIED_HAND: self.occupy_hand,
            SituationKind.UNFULFILLABLE_TARGET: self.remove_object_type,
        }

    @cached_property
    def open_surface_identifiers(self) -> tuple[str, ...]:
        """
        The furniture with a surface that does not open, where objects lie in plain
        sight.
        """
        return tuple(
            place.identifier
            for place in self.world_graph.places
            if place.has_open_surface
        )

    def perturb_state(
        self,
        *,
        state: SymbolicState,
        kind: SituationKind,
        random_number_generator: Random,
    ) -> Situation | None:
        """
        :param state: A first moment in which the map shows the truth.
        :param kind: The situation to make.
        :param random_number_generator: Chooses what the situation changes.
        :return: The situation, or none if this world allows no such situation.
        """
        return self.situation_changes[kind](
            state=state, random_number_generator=random_number_generator
        )

    def find_movable_objects(self, *, state: SymbolicState) -> list[ObjectLocation]:
        """
        :param state: A first moment in which the map shows the truth.
        :return: The objects on furniture with a surface that does not open.
        """
        return sorted(
            (
                location
                for location in state.believed_object_locations
                if location.location_identifier in self.open_surface_identifiers
            ),
            key=lambda location: location.object_identifier,
        )

    def keep_clean_map(
        self, *, state: SymbolicState, random_number_generator: Random
    ) -> Situation:
        """
        :return: The state unchanged.
        """
        return Situation(kind=SituationKind.CLEAN_MAP, state=state)

    def open_container(
        self, *, state: SymbolicState, random_number_generator: Random
    ) -> Situation | None:
        """
        :return: One container that holds objects open, with what it holds on the map,
            or none if no container holds objects.
        """
        filled_containers = sorted(
            {
                location.location_identifier
                for location in state.object_locations
                if location.is_enclosed
            }
        )
        if not filled_containers:
            return None
        container = random_number_generator.choice(filled_containers)
        return Situation(
            kind=SituationKind.OPEN_CONTAINER,
            changed_identifier=container,
            state=replace(
                state,
                open_containers=state.open_containers | {container},
                believed_object_locations=state.believed_object_locations
                | {
                    location
                    for location in state.object_locations
                    if location.location_identifier == container
                },
            ),
        )

    def move_object(
        self, *, state: SymbolicState, random_number_generator: Random
    ) -> Situation | None:
        """
        :return: One object moved to other furniture with a surface that does not open,
            while the map still shows it at its old place, or none if there is no such
            move.
        """
        moves = [
            (location, place)
            for location in self.find_movable_objects(state=state)
            for place in self.open_surface_identifiers
            if place != location.location_identifier
        ]
        if not moves:
            return None
        location, place = random_number_generator.choice(moves)
        return Situation(
            kind=SituationKind.STALE_OBJECT_LOCATION,
            changed_identifier=location.object_identifier,
            state=replace(
                state,
                object_locations=state.object_locations - {location}
                | {replace(location, location_identifier=place)},
            ),
        )

    def unmap_object(
        self, *, state: SymbolicState, random_number_generator: Random
    ) -> Situation | None:
        """
        :return: One object left out of the map, or none if no object lies in plain
            sight.
        """
        candidates = self.find_movable_objects(state=state)
        if not candidates:
            return None
        location = random_number_generator.choice(candidates)
        return Situation(
            kind=SituationKind.UNMAPPED_OBJECT,
            changed_identifier=location.object_identifier,
            state=replace(
                state,
                believed_object_locations=state.believed_object_locations - {location},
            ),
        )

    def hold_object(
        self, *, state: SymbolicState, random_number_generator: Random
    ) -> Situation | None:
        """
        :return: One object in the hand of the robot, or none if the hand is full or no
            object lies in plain sight.
        """
        candidates = self.find_movable_objects(state=state)
        if state.held_object_identifier is not None or not candidates:
            return None
        location = random_number_generator.choice(candidates)
        return Situation(
            kind=SituationKind.ROBOT_HOLDING_OBJECT,
            changed_identifier=location.object_identifier,
            state=replace(
                state,
                held_object_identifier=location.object_identifier,
                object_locations=state.object_locations - {location},
                believed_object_locations=state.believed_object_locations - {location},
            ),
        )

    def occupy_hand(
        self, *, state: SymbolicState, random_number_generator: Random
    ) -> Situation | None:
        """
        :return: The situation of :meth:`hold_object`, in which the object is in the way.
        """
        situation = self.hold_object(
            state=state, random_number_generator=random_number_generator
        )
        if situation is None:
            return None
        return replace(situation, kind=SituationKind.OCCUPIED_HAND)

    def remove_object_type(
        self, *, state: SymbolicState, random_number_generator: Random
    ) -> Situation | None:
        """
        :return: Every object of the type of one object in plain sight gone from the
            world and the map, or none if no object lies in plain sight.
        """
        candidates = self.find_movable_objects(state=state)
        if not candidates:
            return None
        removed = random_number_generator.choice(candidates)
        label = self.world_graph.objects_by_identifier[removed.object_identifier].label
        gone = {
            location
            for location in state.object_locations
            if self.world_graph.objects_by_identifier[location.object_identifier].label
            == label
        }
        return Situation(
            kind=SituationKind.UNFULFILLABLE_TARGET,
            changed_identifier=removed.object_identifier,
            state=replace(
                state,
                object_locations=state.object_locations - gone,
                believed_object_locations=state.believed_object_locations - gone,
            ),
        )


# %% guests
@dataclass(kw_only=True)
class GuestSpawner:
    """
    Puts guests into the truth of a world, unknown to the map.
    """

    world_graph: WorldGraph
    """
    The rooms and places the guests stay at.
    """

    minimum_guest_count: int = 2
    """
    The fewest guests put into a world.
    """

    maximum_guest_count: int = 5
    """
    The most guests put into a world.
    """

    walking_guest_probability: float = 0.2
    """
    How likely a guest at a place walks to another room once the robot met them.
    """

    @cached_property
    def guest_places(self) -> tuple[PlaceNode, ...]:
        """
        The places a person sits on, lies on or stands at: seats, beds, and surfaces
        that do not open.
        """
        return tuple(
            place
            for place in self.world_graph.places
            if place.has_open_surface
            or {PlaceCapability.SEAT, PlaceCapability.BED} & set(place.capabilities)
        )

    @staticmethod
    def suited_posture(*, place: PlaceNode | None) -> PersonPosture:
        """
        :param place: Where a guest waits, or none in the open space of a room.
        :return: Sitting on a seat, lying on a bed, and standing anywhere else.
        """
        if place is not None and PlaceCapability.SEAT in place.capabilities:
            return PersonPosture.SITTING
        if place is not None and PlaceCapability.BED in place.capabilities:
            return PersonPosture.LAYING
        return PersonPosture.STANDING

    def spawn_guests(
        self, *, state: SymbolicState, random_number_generator: Random
    ) -> SymbolicState:
        """
        :param state: A moment without guests.
        :param random_number_generator: Chooses the guests, where they are and how they
            look.
        :return: The moment with guests of distinct names in rooms or at places, in the
            posture the place suits, some of whom walk to another room once the robot
            met them at a place.
        """
        rooms = [room.identifier for room in self.world_graph.rooms]
        locations = [*rooms, *(place.identifier for place in self.guest_places)]
        guest_count = random_number_generator.randint(
            self.minimum_guest_count, self.maximum_guest_count
        )
        guests = []
        for name in random_number_generator.sample(list(GuestName), k=guest_count):
            location = random_number_generator.choice(locations)
            place = self.world_graph.places_by_identifier.get(location)
            other_rooms = [
                room
                for room in rooms
                if place is not None and room != place.room_identifier
            ]
            walks = (
                bool(other_rooms)
                and random_number_generator.random() < self.walking_guest_probability
            )
            guests.append(
                PersonState(
                    name=name,
                    location_identifier=location,
                    posture=self.suited_posture(place=place),
                    gesture=random_number_generator.choice(list(PersonGesture)),
                    clothing_color=random_number_generator.choice(list(ClothingColor)),
                    clothing_item=random_number_generator.choice(list(ClothingItem)),
                    location_after_meeting=(
                        random_number_generator.choice(other_rooms) if walks else None
                    ),
                )
            )
        return replace(state, people=(*state.people, *guests))
