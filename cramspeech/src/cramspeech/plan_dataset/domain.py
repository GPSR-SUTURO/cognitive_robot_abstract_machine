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

from typing_extensions import Callable

from cramspeech.plan_dataset.exceptions import SeveralObjectsHeld
from cramspeech.plan_dataset.plan_language import (
    CloseStep,
    CountObjectsStep,
    FindObjectStep,
    GiveStep,
    NavigateToLocationStep,
    NavigateToPersonStep,
    OpenStep,
    PersonName,
    PickUpStep,
    PlaceStep,
    PlanKeyword,
    PlanStep,
    SayStep,
    SayToken,
)
from cramspeech.plan_dataset.world import ObjectNode, PlaceCapability, WorldGraph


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
    The step names a person who is not in the world.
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
class ObjectDiscovery:
    """
    The objects one search of the plan found.
    """

    words: str
    """
    The words of the search, in lower case.
    """

    object_identifiers: tuple[str, ...]
    """
    The objects that fit the words, the one the robot went to first.
    """


@dataclass(frozen=True, kw_only=True)
class PersonState:
    """
    Where a person is.
    """

    name: str
    """
    How plans call the person.
    """

    location_identifier: str
    """
    The room or place the person is at.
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

    person_beside_robot: str | None = None
    """
    The name of the person the robot stands beside, or none.
    """

    discovered_objects: frozenset[ObjectDiscovery] = frozenset()
    """
    What the searches of the plan found, one entry for each set of words.
    """

    last_result: str | None = None
    """
    What the last count or comparing search produced, until the robot says it.
    """

    speech_log: tuple[SpokenRecord, ...] = ()
    """
    What the robot said, in order.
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
            discovery.words: discovery.object_identifiers
            for discovery in self.discovered_objects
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
            people=(
                PersonState(
                    name=PersonName.OPERATOR, location_identifier=operator_location
                ),
            ),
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


@dataclass(kw_only=True)
class BeliefOracle(PerceptionOracle):
    """
    Finds objects where the map and the plan put them, so that a planner never learns
    what the map hides.
    """

    def read_object_places(self, *, state: SymbolicState) -> dict[str, ObjectLocation]:
        return state.believed_object_places


@dataclass(kw_only=True)
class TruthOracle(PerceptionOracle):
    """
    Finds objects where they really are, as when a plan runs.
    """

    def read_object_places(self, *, state: SymbolicState) -> dict[str, ObjectLocation]:
        return state.object_places


# %% transitions
@dataclass(kw_only=True)
class ActionTransitionEngine:
    """
    Runs the steps of a plan on states of one world.
    """

    world_graph: WorldGraph
    """
    The rooms, places and objects of the world.
    """

    oracle: PerceptionOracle
    """
    Decides what the robot finds.
    """

    @cached_property
    def room_identifiers(self) -> frozenset[str]:
        """
        The identifiers of the rooms of the world.
        """
        return frozenset(room.identifier for room in self.world_graph.rooms)

    @cached_property
    def location_identifiers(self) -> frozenset[str]:
        """
        The identifiers of the rooms and the places of the world.
        """
        return self.room_identifiers | self.world_graph.places_by_identifier.keys()

    @cached_property
    def step_transitions(
        self,
    ) -> dict[type[PlanStep], Callable[..., SymbolicState | FailureKind]]:
        """
        The method that runs each kind of step.
        """
        return {
            NavigateToLocationStep: self.navigate_to_location,
            NavigateToPersonStep: self.navigate_to_person,
            OpenStep: self.change_container,
            CloseStep: self.change_container,
            FindObjectStep: self.find_object,
            CountObjectsStep: self.count_objects,
            PickUpStep: self.pick_up,
            PlaceStep: self.place,
            GiveStep: self.give,
            SayStep: self.say,
        }

    def apply_step(
        self,
        *,
        state: SymbolicState,
        step: PlanStep,
        allowed_identifiers: frozenset[str],
    ) -> SymbolicState | FailureKind:
        """
        :param state: The moment before the step.
        :param step: The step to run.
        :param allowed_identifiers: The identifiers the plan may name, the operator
            included.
        :return: The moment after the step, or why it cannot run.
        """
        arguments = step.keyword_arguments()
        if any(
            arguments[keyword] not in allowed_identifiers
            or arguments[keyword] not in self.location_identifiers
            for keyword in (PlanKeyword.LOCATION, PlanKeyword.DESTINATION)
            if keyword in arguments
        ) or any(
            arguments[keyword] not in allowed_identifiers
            and (
                arguments[keyword] in self.world_graph.objects_by_identifier
                or arguments[keyword] in state.people_by_name
            )
            for keyword in (PlanKeyword.OBJECT, PlanKeyword.PERSON)
            if keyword in arguments
        ):
            return FailureKind.UNREVEALED_ENTITY
        return self.step_transitions[type(step)](state=state, step=step)

    # %% looking
    def perceive_objects(
        self, *, state: SymbolicState, words: str
    ) -> tuple[ObjectNode, ...]:
        """
        :param state: The current moment.
        :param words: Spoken words for objects.
        :return: The objects the words name at the place the robot stands at, or at the
            places of the room it stands in, that no closed container hides.
        """
        places = self.oracle.read_object_places(state=state)
        return tuple(
            self.world_graph.objects_by_identifier[identifier]
            for identifier, location in places.items()
            if words.casefold()
            in self.world_graph.objects_by_identifier[identifier].names
            and state.is_reachable(location=location)
            and state.robot_location
            in (
                location.location_identifier,
                self.world_graph.places_by_identifier[
                    location.location_identifier
                ].room_identifier
                if location.location_identifier in self.world_graph.places_by_identifier
                else None,
            )
        )

    def find_held_object(
        self, *, state: SymbolicState, words: str
    ) -> str | FailureKind:
        """
        :param state: The current moment.
        :param words: The identifier or the searched words of an object.
        :return: The identifier of the held object if the words name it.
        """
        held = state.held_object_identifier
        if held is None or (
            words != held
            and held not in state.discovered_identifiers.get(words.casefold(), ())
        ):
            return FailureKind.NOT_HOLDING_OBJECT
        return held

    def find_person(
        self, *, state: SymbolicState, name: str
    ) -> PersonState | FailureKind:
        """
        :param state: The current moment.
        :param name: The name a step calls a person by.
        :return: The person of that name.
        """
        return state.people_by_name.get(name, FailureKind.UNKNOWN_ENTITY)

    # %% steps
    def navigate_to_location(
        self, *, state: SymbolicState, step: NavigateToLocationStep
    ) -> SymbolicState | FailureKind:
        """
        Moves the robot to a room or a place, where nobody stands beside it.
        """
        return replace(
            state, robot_location=step.location_name, person_beside_robot=None
        )

    def navigate_to_person(
        self, *, state: SymbolicState, step: NavigateToPersonStep
    ) -> SymbolicState | FailureKind:
        """
        Moves the robot to a person, who then stands beside it.
        """
        person = self.find_person(state=state, name=step.person_name)
        if isinstance(person, FailureKind):
            return person
        return replace(
            state,
            robot_location=person.location_identifier,
            person_beside_robot=person.name,
        )

    def change_container(
        self, *, state: SymbolicState, step: OpenStep | CloseStep
    ) -> SymbolicState | FailureKind:
        """
        Opens or closes the place the robot stands at, with an empty hand to open it.
        """
        location = step.location_name
        opens = isinstance(step, OpenStep)
        if (
            location not in self.world_graph.places_by_identifier
            or PlaceCapability.OPENABLE
            not in self.world_graph.places_by_identifier[location].capabilities
        ):
            return FailureKind.NOT_OPENABLE
        if location != state.robot_location:
            return FailureKind.WRONG_LOCATION
        if opens and state.held_object_identifier is not None:
            return FailureKind.HAND_NOT_EMPTY
        if opens and location in state.open_containers:
            return FailureKind.CONTAINER_ALREADY_OPEN
        if not opens and location not in state.open_containers:
            return FailureKind.CONTAINER_CLOSED
        return replace(
            state,
            open_containers=state.open_containers ^ {location},
            person_beside_robot=None,
        )

    def find_object(
        self, *, state: SymbolicState, step: FindObjectStep
    ) -> SymbolicState | FailureKind:
        """
        Binds the words to the objects the robot sees for them and moves it to the
        first. A comparing search leaves the type of that object as the result, since
        objects carry no sizes or weights yet.
        """
        matches = self.perceive_objects(state=state, words=step.object_name)
        if not matches:
            return FailureKind.OBJECT_NOT_FOUND
        words = step.object_name.casefold()
        places = self.oracle.read_object_places(state=state)
        return replace(
            state,
            robot_location=places[matches[0].identifier].location_identifier,
            person_beside_robot=None,
            discovered_objects=frozenset(
                discovery
                for discovery in state.discovered_objects
                if discovery.words != words
            )
            | {
                ObjectDiscovery(
                    words=words,
                    object_identifiers=tuple(match.identifier for match in matches),
                )
            },
            last_result=(
                state.last_result if step.superlative is None else matches[0].label
            ),
        )

    def count_objects(
        self, *, state: SymbolicState, step: CountObjectsStep
    ) -> SymbolicState:
        """
        Leaves the number of objects the robot sees for the words as the result.
        """
        matches = self.perceive_objects(state=state, words=step.object_name)
        return replace(state, last_result=str(len(matches)))

    def pick_up(
        self, *, state: SymbolicState, step: PickUpStep
    ) -> SymbolicState | FailureKind:
        """
        Takes the object the words name into the empty hand, from the place the robot
        stands at, if a search found it or the map puts it there. Words a search bound
        name the first object it found.
        """
        if state.held_object_identifier is not None:
            return FailureKind.HAND_NOT_EMPTY
        places = self.oracle.read_object_places(state=state)
        candidates = state.discovered_identifiers.get(step.object_name.casefold())
        if (
            candidates is None
            and step.object_name not in self.world_graph.objects_by_identifier
        ):
            return FailureKind.OBJECT_NOT_DISCOVERED
        identifier = step.object_name if candidates is None else candidates[0]
        if identifier not in places:
            return FailureKind.OBJECT_NOT_FOUND
        location = places[identifier]
        if location.location_identifier != state.robot_location:
            return FailureKind.WRONG_LOCATION
        if not state.is_reachable(location=location):
            return FailureKind.CONTAINER_CLOSED
        believed = state.believed_object_places.get(identifier)
        if not any(
            identifier in found for found in state.discovered_identifiers.values()
        ) and (
            believed is None
            or believed.location_identifier != location.location_identifier
        ):
            return FailureKind.OBJECT_MAPPED_ELSEWHERE
        return replace(
            state,
            held_object_identifier=identifier,
            object_locations=state.object_locations
            - {state.object_places.get(identifier)},
            believed_object_locations=state.believed_object_locations - {believed},
            person_beside_robot=None,
        )

    def place(
        self, *, state: SymbolicState, step: PlaceStep
    ) -> SymbolicState | FailureKind:
        """
        Puts the held object onto the place the robot stands at, or into it if the
        place opens.
        """
        identifier = self.find_held_object(state=state, words=step.object_name)
        if isinstance(identifier, FailureKind):
            return identifier
        location = step.location_name
        if location not in self.world_graph.places_by_identifier:
            return FailureKind.NOT_A_PLACE
        if location != state.robot_location:
            return FailureKind.WRONG_LOCATION
        opens = (
            PlaceCapability.OPENABLE
            in self.world_graph.places_by_identifier[location].capabilities
        )
        if opens and location not in state.open_containers:
            return FailureKind.CONTAINER_CLOSED
        return self.release_held_object(
            state=state,
            location=ObjectLocation(
                object_identifier=identifier,
                location_identifier=location,
                is_enclosed=opens,
            ),
            person_beside_robot=None,
        )

    def give(
        self, *, state: SymbolicState, step: GiveStep
    ) -> SymbolicState | FailureKind:
        """
        Hands the held object to the person at the robot's location, who then stands
        beside it.
        """
        identifier = self.find_held_object(state=state, words=step.object_name)
        if isinstance(identifier, FailureKind):
            return identifier
        person = self.find_person(state=state, name=step.person_name)
        if isinstance(person, FailureKind):
            return person
        if person.location_identifier != state.robot_location:
            return FailureKind.WRONG_LOCATION
        return self.release_held_object(
            state=state,
            location=ObjectLocation(
                object_identifier=identifier, location_identifier=person.name
            ),
            person_beside_robot=person.name,
        )

    @staticmethod
    def release_held_object(
        *,
        state: SymbolicState,
        location: ObjectLocation,
        person_beside_robot: str | None,
    ) -> SymbolicState:
        """
        :param state: A moment in which the robot holds an object.
        :param location: Where the held object goes.
        :param person_beside_robot: Who stands beside the robot afterwards.
        :return: The moment after the robot let go of the object.
        """
        return replace(
            state,
            held_object_identifier=None,
            object_locations=state.object_locations | {location},
            believed_object_locations=state.believed_object_locations | {location},
            person_beside_robot=person_beside_robot,
        )

    def say(
        self, *, state: SymbolicState, step: SayStep
    ) -> SymbolicState | FailureKind:
        """
        Speaks to the person beside the robot. Saying the result needs one and uses it
        up.
        """
        if state.person_beside_robot is None:
            return FailureKind.NO_LISTENER
        if step.text == SayToken.RESULT and state.last_result is None:
            return FailureKind.MISSING_RESULT
        says_result = step.text == SayToken.RESULT
        return replace(
            state,
            last_result=None if says_result else state.last_result,
            speech_log=(
                *state.speech_log,
                SpokenRecord(
                    listener_name=state.person_beside_robot,
                    text=state.last_result if says_result else step.text,
                ),
            ),
        )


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
