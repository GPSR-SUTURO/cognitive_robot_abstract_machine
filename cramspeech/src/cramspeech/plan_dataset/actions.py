"""
What each step of the plan language does to a moment of a world, and which steps the
search for a plan tries from a moment.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from functools import cached_property
from inspect import isabstract

from krrood.patterns.caching import memoize
from krrood.patterns.classproperty import classproperty
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from krrood.utils import recursive_subclasses
from typing_extensions import TYPE_CHECKING, Generic, Iterator, TypeVar

from cramspeech.plan_dataset.simulation import (
    Discovery,
    EscortRecord,
    FailureKind,
    FoundOutRecord,
    ObjectLocation,
    PerceptionOracle,
    PersonState,
    SpokenRecord,
    SymbolicState,
)
from cramspeech.planning_core.plan_language import (
    AnswerQuestionStep,
    CloseStep,
    CountObjectsStep,
    CountPeopleStep,
    FindObjectStep,
    FindOutStep,
    FindPersonStep,
    FollowStep,
    GiveStep,
    GuideStep,
    NavigateToLocationStep,
    NavigateToPersonStep,
    OpenStep,
    PickUpStep,
    PlaceStep,
    PlanAction,
    PlanKeyword,
    PlanStep,
    SayStep,
    SayToken,
)
from cramspeech.planning_core.world import (
    HouseholdItemNode,
    PlaceCapability,
    WorldGraph,
)

if TYPE_CHECKING:
    from cramspeech.plan_dataset.planner import CommandSearch


# %% definitions
StepType = TypeVar("StepType", bound=PlanStep)


@dataclass(kw_only=True)
class ActionDefinition(Generic[StepType], SubClassSafeGeneric, ABC):
    """
    What one kind of step does, bound to the step class it runs.

    Every concrete subclass is found on its own, so a new action needs only its step
    class and its definition. The search tries candidates in the order the definitions
    are declared.
    """

    @abstractmethod
    def apply(
        self, *, step: StepType, state: SymbolicState, engine: ActionTransitionEngine
    ) -> SymbolicState | FailureKind:
        """
        :param step: The step to run.
        :param state: The moment before the step.
        :param engine: What the robot perceives in the world of the step.
        :return: The moment after the step, or why it cannot run.
        """

    @abstractmethod
    def propose_candidates(
        self, *, state: SymbolicState, search: CommandSearch
    ) -> Iterator[StepType]:
        """
        :param state: The moment before the step.
        :param search: The search for the plan of a command, whose goal and vocabulary
            limit the steps.
        :return: The steps of this kind the search tries, leaving out none that can run
            and none of those it never tries.
        """

    @classproperty
    @memoize
    def definitions_by_step_type(cls) -> dict[type[PlanStep], ActionDefinition]:
        """
        One definition of every concrete subclass, by the step class it runs.
        """
        return {
            definition_class.get_type_of_generic_parameter(
                parameter=StepType
            ): definition_class()
            for definition_class in recursive_subclasses(ActionDefinition)
            if not isabstract(definition_class)
        }


# %% engine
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
    def items_by_identifier(self) -> dict[str, HouseholdItemNode]:
        """
        Every object of the world, the held ones included, by identifier in the order
        the world lists them, which is the order a search finds them in.
        """
        return {
            item.identifier: item
            for item in (*self.world_graph.objects, *self.world_graph.held_objects)
        }

    @cached_property
    def location_identifiers(self) -> frozenset[str]:
        """
        The identifiers of the rooms and the places of the world.
        """
        return self.room_identifiers | self.world_graph.places_by_identifier.keys()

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
                arguments[keyword] in self.items_by_identifier
                or arguments[keyword] in self.oracle.read_people(state=state)
            )
            for keyword in (PlanKeyword.OBJECT, PlanKeyword.PERSON)
            if keyword in arguments
        ):
            return FailureKind.UNREVEALED_ENTITY
        return ActionDefinition.definitions_by_step_type[type(step)].apply(
            step=step, state=state, engine=self
        )

    def perceive_objects(
        self, *, state: SymbolicState, words: str
    ) -> tuple[HouseholdItemNode, ...]:
        """
        :param state: The current moment.
        :param words: Spoken words for objects.
        :return: The objects the words name at the place the robot stands at, or at the
            places of the room it stands in, that no closed container hides.
        """
        places = self.oracle.read_object_places(state=state)
        return tuple(
            item
            for identifier, item in self.items_by_identifier.items()
            if identifier in places
            and words.casefold() in item.names
            and state.is_reachable(location=places[identifier])
            and self.is_in_sight(
                state=state, location_identifier=places[identifier].location_identifier
            )
        )

    def perceive_people(
        self, *, state: SymbolicState, words: str
    ) -> tuple[PersonState, ...]:
        """
        :param state: The current moment.
        :param words: A name or a description of people.
        :return: The people the words fit at the place the robot stands at, or in the
            room it stands in.
        """
        return tuple(
            person
            for person in self.oracle.read_people(state=state).values()
            if words.casefold() in person.spoken_names
            and self.is_in_sight(
                state=state, location_identifier=person.location_identifier
            )
        )

    def is_in_sight(self, *, state: SymbolicState, location_identifier: str) -> bool:
        """
        :param state: The current moment.
        :param location_identifier: Where something is.
        :return: Whether the robot stands there, or in the room of that place.
        """
        place = self.world_graph.places_by_identifier.get(location_identifier)
        return state.robot_location == location_identifier or (
            place is not None and state.robot_location == place.room_identifier
        )

    def find_held_object(
        self, *, state: SymbolicState, words: str
    ) -> str | FailureKind:
        """
        :param state: The current moment.
        :param words: The identifier or the words of an object.
        :return: The identifier of the held object if the words name it. Words a search
            bound name only what it found.
        """
        held = state.held_object_identifier
        if held is None:
            return FailureKind.NOT_HOLDING_OBJECT
        found = state.discovered_identifiers.get(words.casefold())
        if words == held or (
            words.casefold() in self.items_by_identifier[held].names
            if found is None
            else held in found
        ):
            return held
        return FailureKind.NOT_HOLDING_OBJECT

    def resolve_person(
        self, *, state: SymbolicState, words: str
    ) -> PersonState | FailureKind:
        """
        :param state: The current moment.
        :param words: The name of a person, or words a search for people bound.
        :return: The person of that name, or the first a search for the words found.
        """
        names = state.discovered_names.get(words.casefold(), (words,))
        return self.oracle.read_people(state=state).get(
            names[0], FailureKind.UNKNOWN_ENTITY
        )

    def reach_person(
        self, *, state: SymbolicState, words: str
    ) -> PersonState | FailureKind:
        """
        :param state: The current moment.
        :param words: The name of a person, or words a search for people bound.
        :return: The person, who has to be where the robot stands.
        """
        person = self.resolve_person(state=state, words=words)
        if isinstance(person, FailureKind):
            return person
        if person.location_identifier != state.robot_location:
            return FailureKind.WRONG_LOCATION
        return person

    def is_openable_place(self, *, location_identifier: str) -> bool:
        """
        :param location_identifier: A room or a place.
        :return: Whether it is a place that opens.
        """
        place = self.world_graph.places_by_identifier.get(location_identifier)
        return place is not None and PlaceCapability.OPENABLE in place.capabilities


# %% moving
@dataclass(kw_only=True)
class NavigateToLocationAction(ActionDefinition[NavigateToLocationStep]):
    """
    Moves the robot to a room or a place, where nobody stands beside it.
    """

    def apply(
        self,
        *,
        step: NavigateToLocationStep,
        state: SymbolicState,
        engine: ActionTransitionEngine,
    ) -> SymbolicState | FailureKind:
        return replace(state, robot_location=step.location, person_beside_robot=None)

    def propose_candidates(
        self, *, state: SymbolicState, search: CommandSearch
    ) -> Iterator[NavigateToLocationStep]:
        for location in search.location_identifiers:
            if location != state.robot_location:
                yield NavigateToLocationStep(location=location)


@dataclass(kw_only=True)
class NavigateToPersonAction(ActionDefinition[NavigateToPersonStep]):
    """
    Moves the robot to a person, who then stands beside it.
    """

    def apply(
        self,
        *,
        step: NavigateToPersonStep,
        state: SymbolicState,
        engine: ActionTransitionEngine,
    ) -> SymbolicState | FailureKind:
        person = engine.resolve_person(state=state, words=step.person)
        if isinstance(person, FailureKind):
            return person
        return replace(
            state,
            robot_location=person.location_identifier,
            person_beside_robot=person.name,
        )

    def propose_candidates(
        self, *, state: SymbolicState, search: CommandSearch
    ) -> Iterator[NavigateToPersonStep]:
        for person in search.person_names:
            yield NavigateToPersonStep(person=person)


# %% containers
@dataclass(kw_only=True)
class ContainerChange(ABC):
    """
    Opens or closes the place the robot stands at, with an empty hand to open it.
    """

    @staticmethod
    def change_container(
        *,
        location: str,
        opens: bool,
        state: SymbolicState,
        engine: ActionTransitionEngine,
    ) -> SymbolicState | FailureKind:
        """
        :param location: The place to open or close.
        :param opens: Whether the step opens the place.
        :param state: The moment before the step.
        :param engine: What the robot perceives in the world of the step.
        :return: The moment after the step, or why it cannot run.
        """
        if not engine.is_openable_place(location_identifier=location):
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


@dataclass(kw_only=True)
class OpenAction(ContainerChange, ActionDefinition[OpenStep]):
    """
    Opens the place the robot stands at.
    """

    def apply(
        self, *, step: OpenStep, state: SymbolicState, engine: ActionTransitionEngine
    ) -> SymbolicState | FailureKind:
        return self.change_container(
            location=step.location, opens=True, state=state, engine=engine
        )

    def propose_candidates(
        self, *, state: SymbolicState, search: CommandSearch
    ) -> Iterator[OpenStep]:
        if (
            state.held_object_identifier is None
            and state.robot_location not in state.open_containers
            and search.engine.is_openable_place(
                location_identifier=state.robot_location
            )
        ):
            yield OpenStep(location=state.robot_location)


@dataclass(kw_only=True)
class CloseAction(ContainerChange, ActionDefinition[CloseStep]):
    """
    Closes the place the robot stands at.
    """

    def apply(
        self, *, step: CloseStep, state: SymbolicState, engine: ActionTransitionEngine
    ) -> SymbolicState | FailureKind:
        return self.change_container(
            location=step.location, opens=False, state=state, engine=engine
        )

    def propose_candidates(
        self, *, state: SymbolicState, search: CommandSearch
    ) -> Iterator[CloseStep]:
        if state.robot_location in state.open_containers:
            yield CloseStep(location=state.robot_location)


# %% searching
@dataclass(kw_only=True)
class FindObjectAction(ActionDefinition[FindObjectStep]):
    """
    Binds the words to the objects the robot sees for them and moves it to the first.

    A comparing search leaves the type of that object as the result, since objects carry
    no sizes or weights yet.
    """

    def apply(
        self,
        *,
        step: FindObjectStep,
        state: SymbolicState,
        engine: ActionTransitionEngine,
    ) -> SymbolicState | FailureKind:
        matches = engine.perceive_objects(state=state, words=step.item_name)
        if not matches:
            return FailureKind.OBJECT_NOT_FOUND
        places = engine.oracle.read_object_places(state=state)
        return replace(
            state,
            robot_location=places[matches[0].identifier].location_identifier,
            person_beside_robot=None,
            discovered_objects=Discovery(
                words=step.item_name.casefold(),
                found_identifiers=tuple(match.identifier for match in matches),
            ).replace_in(discoveries=state.discovered_objects),
            last_result=(
                state.last_result
                if step.superlative is None
                else engine.oracle.read_result(value=matches[0].label)
            ),
        )

    def propose_candidates(
        self, *, state: SymbolicState, search: CommandSearch
    ) -> Iterator[FindObjectStep]:
        for name in search.object_names:
            yield FindObjectStep(item_name=name)
        for request in search.object_comparisons:
            if request.location_identifier == state.robot_location:
                yield FindObjectStep(
                    item_name=request.words, superlative=request.superlative
                )


@dataclass(kw_only=True)
class CountObjectsAction(ActionDefinition[CountObjectsStep]):
    """
    Leaves the number of objects the robot sees for the words as the result.
    """

    def apply(
        self,
        *,
        step: CountObjectsStep,
        state: SymbolicState,
        engine: ActionTransitionEngine,
    ) -> SymbolicState | FailureKind:
        matches = engine.perceive_objects(state=state, words=step.item_name)
        return replace(
            state, last_result=engine.oracle.read_result(value=str(len(matches)))
        )

    def propose_candidates(
        self, *, state: SymbolicState, search: CommandSearch
    ) -> Iterator[CountObjectsStep]:
        for request in search.object_counts:
            if request.location_identifier == state.robot_location:
                yield CountObjectsStep(item_name=request.words)


@dataclass(kw_only=True)
class FindPersonAction(ActionDefinition[FindPersonStep]):
    """
    Binds the words to the people the robot sees for them and moves it to the first, who
    stands beside it unless they walk to another room once met.
    """

    def apply(
        self,
        *,
        step: FindPersonStep,
        state: SymbolicState,
        engine: ActionTransitionEngine,
    ) -> SymbolicState | FailureKind:
        matches = engine.perceive_people(state=state, words=step.person)
        if not matches:
            return FailureKind.PERSON_NOT_FOUND
        found = matches[0]
        met = replace(
            state,
            robot_location=found.location_identifier,
            person_beside_robot=(
                found.name if found.location_after_meeting is None else None
            ),
            discovered_people=Discovery(
                words=step.person.casefold(),
                found_identifiers=tuple(person.name for person in matches),
            ).replace_in(discoveries=state.discovered_people),
        )
        if found.location_after_meeting is None:
            return met
        return met.move_person(
            name=found.name, location_identifier=found.location_after_meeting
        )

    def propose_candidates(
        self, *, state: SymbolicState, search: CommandSearch
    ) -> Iterator[FindPersonStep]:
        for name in search.described_person_names:
            yield FindPersonStep(person=name)


@dataclass(kw_only=True)
class CountPeopleAction(ActionDefinition[CountPeopleStep]):
    """
    Leaves the number of people the robot sees for the words as the result.
    """

    def apply(
        self,
        *,
        step: CountPeopleStep,
        state: SymbolicState,
        engine: ActionTransitionEngine,
    ) -> SymbolicState | FailureKind:
        matches = engine.perceive_people(state=state, words=step.person)
        return replace(
            state, last_result=engine.oracle.read_result(value=str(len(matches)))
        )

    def propose_candidates(
        self, *, state: SymbolicState, search: CommandSearch
    ) -> Iterator[CountPeopleStep]:
        for request in search.people_counts:
            if request.location_identifier == state.robot_location:
                yield CountPeopleStep(person=request.words)


# %% handling objects
@dataclass(kw_only=True)
class PickUpAction(ActionDefinition[PickUpStep]):
    """
    Takes the object the words name into the empty hand, from the place the robot stands
    at, if a search found it or the map puts it there.

    Words a search bound name the first object it found.
    """

    def apply(
        self, *, step: PickUpStep, state: SymbolicState, engine: ActionTransitionEngine
    ) -> SymbolicState | FailureKind:
        if state.held_object_identifier is not None:
            return FailureKind.HAND_NOT_EMPTY
        places = engine.oracle.read_object_places(state=state)
        candidates = state.discovered_identifiers.get(step.item_name.casefold())
        if candidates is None and step.item_name not in engine.items_by_identifier:
            return FailureKind.OBJECT_NOT_DISCOVERED
        identifier = step.item_name if candidates is None else candidates[0]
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

    def propose_candidates(
        self, *, state: SymbolicState, search: CommandSearch
    ) -> Iterator[PickUpStep]:
        if state.held_object_identifier is None:
            for name in search.object_names:
                yield PickUpStep(item_name=name)


@dataclass(kw_only=True)
class ObjectRelease(ABC):
    """
    Lets go of the object in the hand of the robot.
    """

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


@dataclass(kw_only=True)
class PlaceAction(ObjectRelease, ActionDefinition[PlaceStep]):
    """
    Puts the held object onto the place the robot stands at, or into it if the place
    opens.
    """

    def apply(
        self, *, step: PlaceStep, state: SymbolicState, engine: ActionTransitionEngine
    ) -> SymbolicState | FailureKind:
        identifier = engine.find_held_object(state=state, words=step.item_name)
        if isinstance(identifier, FailureKind):
            return identifier
        location = step.location
        if location not in engine.world_graph.places_by_identifier:
            return FailureKind.NOT_A_PLACE
        if location != state.robot_location:
            return FailureKind.WRONG_LOCATION
        opens = engine.is_openable_place(location_identifier=location)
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

    def propose_candidates(
        self, *, state: SymbolicState, search: CommandSearch
    ) -> Iterator[PlaceStep]:
        if state.held_object_identifier is None:
            return
        place = search.engine.world_graph.places_by_identifier.get(state.robot_location)
        if state.held_object_identifier in search.objects_to_place or (
            place is not None
            and place.has_open_surface
            and state.person_beside_robot is None
        ):
            for name in search.object_names:
                yield PlaceStep(item_name=name, location=state.robot_location)


@dataclass(kw_only=True)
class GiveAction(ObjectRelease, ActionDefinition[GiveStep]):
    """
    Hands the held object to the person at the robot's location, who then stands beside
    it.
    """

    def apply(
        self, *, step: GiveStep, state: SymbolicState, engine: ActionTransitionEngine
    ) -> SymbolicState | FailureKind:
        identifier = engine.find_held_object(state=state, words=step.item_name)
        if isinstance(identifier, FailureKind):
            return identifier
        person = engine.reach_person(state=state, words=step.person)
        if isinstance(person, FailureKind):
            return person
        return self.release_held_object(
            state=state,
            location=ObjectLocation(
                object_identifier=identifier, location_identifier=person.name
            ),
            person_beside_robot=person.name,
        )

    def propose_candidates(
        self, *, state: SymbolicState, search: CommandSearch
    ) -> Iterator[GiveStep]:
        if state.held_object_identifier not in search.objects_to_give:
            return
        reachable = search.reachable_person_names(state=state)
        for name in search.object_names:
            for person in reachable:
                yield GiveStep(item_name=name, person=person)


# %% people
@dataclass(kw_only=True)
class FindOutAction(ActionDefinition[FindOutStep]):
    """
    Leaves the feature of the person where the robot stands as the result, with that
    person beside the robot.
    """

    def apply(
        self, *, step: FindOutStep, state: SymbolicState, engine: ActionTransitionEngine
    ) -> SymbolicState | FailureKind:
        person = engine.reach_person(state=state, words=step.person)
        if isinstance(person, FailureKind):
            return person
        feature = engine.oracle.read_result(
            value=person.describe_feature(feature=step.feature)
        )
        if feature is None:
            return FailureKind.FEATURE_UNKNOWN
        return replace(
            state,
            last_result=feature,
            person_beside_robot=person.name,
            found_out_log=(
                *state.found_out_log,
                FoundOutRecord(person_name=person.name, feature=step.feature),
            ),
        )

    def propose_candidates(
        self, *, state: SymbolicState, search: CommandSearch
    ) -> Iterator[FindOutStep]:
        reachable = set(search.reachable_person_names(state=state))
        for person in search.described_person_names:
            if person in reachable:
                for feature in search.features:
                    yield FindOutStep(person=person, feature=feature)


@dataclass(kw_only=True)
class SayAction(ActionDefinition[SayStep]):
    """
    Speaks to the person beside the robot.

    Saying the result needs one and uses it up.
    """

    def apply(
        self, *, step: SayStep, state: SymbolicState, engine: ActionTransitionEngine
    ) -> SymbolicState | FailureKind:
        if state.person_beside_robot is None:
            return FailureKind.NO_LISTENER
        says_result = step.text == SayToken.RESULT
        if says_result and state.last_result is None:
            return FailureKind.MISSING_RESULT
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

    def propose_candidates(
        self, *, state: SymbolicState, search: CommandSearch
    ) -> Iterator[SayStep]:
        if state.person_beside_robot is None:
            return
        for text in search.texts:
            if text != SayToken.RESULT or state.last_result is not None:
                yield SayStep(text=text)


@dataclass(kw_only=True)
class AnswerQuestionAction(ActionDefinition[AnswerQuestionStep]):
    """
    Answers the question of the person where the robot stands, who then stands beside
    it.
    """

    def apply(
        self,
        *,
        step: AnswerQuestionStep,
        state: SymbolicState,
        engine: ActionTransitionEngine,
    ) -> SymbolicState | FailureKind:
        person = engine.reach_person(state=state, words=step.person)
        if isinstance(person, FailureKind):
            return person
        return replace(
            state,
            person_beside_robot=person.name,
            answered_people=(*state.answered_people, person.name),
        )

    def propose_candidates(
        self, *, state: SymbolicState, search: CommandSearch
    ) -> Iterator[AnswerQuestionStep]:
        if search.answers_questions:
            for person in search.reachable_person_names(state=state):
                yield AnswerQuestionStep(person=person)


@dataclass(kw_only=True)
class Escort(ABC):
    """
    Follows or guides the person where the robot stands, to the destination if the step
    names one, with that person beside the robot.
    """

    @staticmethod
    def escort(
        *,
        step: FollowStep | GuideStep,
        state: SymbolicState,
        engine: ActionTransitionEngine,
    ) -> SymbolicState | FailureKind:
        """
        :param step: The step that follows or guides.
        :param state: The moment before the step.
        :param engine: What the robot perceives in the world of the step.
        :return: The moment after the step, or why it cannot run.
        """
        person = engine.reach_person(state=state, words=step.person)
        if isinstance(person, FailureKind):
            return person
        escorted = replace(
            state,
            person_beside_robot=person.name,
            escort_log=(
                *state.escort_log,
                EscortRecord(
                    person_name=person.name,
                    action=step.action_name,
                    destination=step.destination,
                ),
            ),
        )
        if step.destination is None:
            return escorted
        return replace(
            escorted.move_person(
                name=person.name, location_identifier=step.destination
            ),
            robot_location=step.destination,
        )


@dataclass(kw_only=True)
class FollowAction(Escort, ActionDefinition[FollowStep]):
    """
    Follows the person where the robot stands.
    """

    def apply(
        self, *, step: FollowStep, state: SymbolicState, engine: ActionTransitionEngine
    ) -> SymbolicState | FailureKind:
        return self.escort(step=step, state=state, engine=engine)

    def propose_candidates(
        self, *, state: SymbolicState, search: CommandSearch
    ) -> Iterator[FollowStep]:
        if PlanAction.FOLLOW not in search.escort_actions:
            return
        for person in search.reachable_person_names(state=state):
            for location in (None, *search.location_identifiers):
                yield FollowStep(person=person, destination=location)


@dataclass(kw_only=True)
class GuideAction(Escort, ActionDefinition[GuideStep]):
    """
    Guides the person where the robot stands.
    """

    def apply(
        self, *, step: GuideStep, state: SymbolicState, engine: ActionTransitionEngine
    ) -> SymbolicState | FailureKind:
        return self.escort(step=step, state=state, engine=engine)

    def propose_candidates(
        self, *, state: SymbolicState, search: CommandSearch
    ) -> Iterator[GuideStep]:
        if PlanAction.GUIDE not in search.escort_actions:
            return
        for person in search.reachable_person_names(state=state):
            for location in search.location_identifiers:
                yield GuideStep(person=person, destination=location)
