"""
Binds the commands of the catalog to a world and draws whole instructions, so that every
choice keeps close to its share.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field, replace
from enum import StrEnum
from functools import cached_property
from itertools import count
from random import Random

from krrood.entity_query_language.verbalization.morphology import (
    ensure_plural,
    indefinite_article,
)
from krrood.patterns.classproperty import classproperty
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from typing_extensions import (
    Generic,
    Iterable,
    Iterator,
    TypeVar,
)

from cramspeech.plan_dataset.actions import (
    ActionTransitionEngine,
)
from cramspeech.plan_dataset.commands import (
    CommandCatalog,
    CommandDraft,
    CommandFamily,
    CommandTemplate,
    LocationSlot,
    ObjectMention,
    ObjectWordsSlot,
    PersonMention,
    PersonWordsOption,
    PersonWordsSlot,
    Placeholder,
    PrepositionSlot,
    SlotReference,
    SpokenLocation,
    TemplateSlot,
    WordsOption,
)
from cramspeech.plan_dataset.planner import (
    AStarPlanner,
    CommandGoal,
    CommandVocabulary,
    CompletedPlan,
    InstructionGoal,
    ObjectMovedGoal,
    NestedTupleJSONSerializer,
    PlanVerifier,
    RobotAtGoal,
)
from cramspeech.plan_dataset.simulation import (
    BeliefOracle,
    GuestSpawner,
    ObjectLocation,
    PersonState,
    PersonWord,
    Situation,
    SituationKind,
    SituationPerturber,
    SymbolicState,
    TruthOracle,
)
from cramspeech.planning_core.plan_language import (
    InstructionPlan,
    PersonName,
    SayToken,
)
from cramspeech.planning_core.world import (
    HouseholdItemNode,
    ObjectNode,
    ObjectWord,
    PlaceCapability,
    PlaceNode,
    WorldGraph,
)


# %% binding
@dataclass(frozen=True, kw_only=True)
class BoundCommand:
    """
    A command written about one world, with its goal.
    """

    path: tuple[str, ...]
    """
    The names of the template and of its follow-ups.
    """

    sentence: str
    """
    The command as the operator says it.
    """

    goal: CommandGoal
    """
    What the command asks for.
    """

    needs_world_query: bool
    """
    Whether the sentence names a place, an object or a person that a planner has to look
    up.
    """

    mentions: CommandVocabulary
    """
    The words and places the sentence names, also where the goal is to refuse it.
    """

    stands_alone: bool
    """
    Whether the sentence is a whole instruction, which no other command joins and no
    polite request wraps.
    """

    def compose(self, *, second: BoundCommand) -> BoundCommand | None:
        """
        :param second: The command the operator says after this one.
        :return: The command that asks for both, whose path lists the paths of both, or
            none if either has two stages. Both are done in any order, unless one only
            asks the robot to go somewhere.
        """
        if len(self.goal.stages) > 1 or len(second.goal.stages) > 1:
            return None
        stages = (*self.goal.stages, *second.goal.stages)
        if not any(isinstance(atom, RobotAtGoal) for stage in stages for atom in stage):
            stages = (tuple(atom for stage in stages for atom in stage),)
        return BoundCommand(
            path=(*self.path, *second.path),
            sentence=f"{self.sentence} and {second.sentence}",
            goal=CommandGoal(
                stages=stages,
                assumed_objects=(
                    *self.goal.assumed_objects,
                    *second.goal.assumed_objects,
                ),
                assumed_people=(
                    *self.goal.assumed_people,
                    *second.goal.assumed_people,
                ),
                vocabulary=self.goal.vocabulary.union(other=second.goal.vocabulary),
            ),
            needs_world_query=self.needs_world_query or second.needs_world_query,
            mentions=self.mentions.union(other=second.mentions),
            stands_alone=self.stands_alone or second.stands_alone,
        )

    def allow_releasing(self, *, object_identifier: str) -> BoundCommand:
        """
        :param object_identifier: The object the robot holds, which the sentence does not
            name.
        :return: The command whose plan may name the object, so that it can put it down
            where it goes anyway.
        """
        vocabulary = self.goal.vocabulary.union(
            other=CommandVocabulary(object_names=frozenset({object_identifier}))
        )
        return replace(self, goal=replace(self.goal, vocabulary=vocabulary))


@dataclass(kw_only=True)
class CommandBinder:
    """
    Writes template paths as sentences about the truth of one world, naming only what
    the world really holds, and turns them into goals.
    """

    catalog: CommandCatalog
    """
    The templates.
    """

    world_graph: WorldGraph
    """
    The rooms, places and objects of the world.
    """

    state: SymbolicState
    """
    The truth the sentences describe, guests included.
    """

    random_number_generator: Random
    """
    Chooses words and entities.
    """

    situation: Situation | None = None
    """
    How the map differs from the truth, or none on a clean map.
    """

    uses_everyday_words: bool = False
    """
    Whether the sentences may use the everyday words and topics besides the official
    ones.
    """

    placeholder_numbers: Iterator[int] = field(default_factory=lambda: count(1))
    """
    The numbers of the names of what a planner assumes, which no two commands share.
    """

    @cached_property
    def engine(self) -> ActionTransitionEngine:
        """
        Finds what the robot sees in the truth.
        """
        return ActionTransitionEngine(
            world_graph=self.world_graph, oracle=TruthOracle()
        )

    @cached_property
    def belief_engine(self) -> ActionTransitionEngine:
        """
        Finds what the robot sees on the map.
        """
        return ActionTransitionEngine(
            world_graph=self.world_graph, oracle=BeliefOracle()
        )

    @cached_property
    def removed_object(self) -> ObjectNode | None:
        """
        An object of the type that the situation removed from the world, or none if it
        removed no type.
        """
        if (
            self.situation is None
            or self.situation.kind is not SituationKind.UNFULFILLABLE_TARGET
        ):
            return None
        return self.world_graph.objects_by_identifier[self.situation.changed_identifier]

    @cached_property
    def spoken_locations(self) -> tuple[SpokenLocation, ...]:
        """
        The rooms whose kind no other has, and the furniture that a sentence can name
        without being ambiguous, by its type or, if the house has several of that type,
        by the room it stands in.
        """
        furniture = [
            place
            for place in self.world_graph.places
            if PlaceCapability.FLOOR not in place.capabilities
        ]
        kind_by_room = {room.identifier: room.kind for room in self.world_graph.rooms}
        room_kind_counts = Counter(kind_by_room.values())
        label_counts = Counter(place.label for place in furniture)
        label_counts_in_rooms = Counter(
            (place.room_identifier, place.label) for place in furniture
        )
        spoken_furniture = []
        for place in furniture:
            room_kind = kind_by_room[place.room_identifier]
            if label_counts[place.label] == 1:
                words = place.label
            elif (
                label_counts_in_rooms[(place.room_identifier, place.label)] == 1
                and room_kind_counts[room_kind] == 1
            ):
                words = f"{place.label} in the {room_kind}"
            else:
                continue
            spoken_furniture.append(
                SpokenLocation(
                    identifier=place.identifier,
                    words=words,
                    room_identifier=place.room_identifier,
                    has_open_surface=place.has_open_surface,
                    is_openable=PlaceCapability.OPENABLE in place.capabilities,
                )
            )
        return (
            *(
                SpokenLocation(
                    identifier=room.identifier,
                    words=room.kind,
                    room_identifier=room.identifier,
                    has_open_surface=False,
                )
                for room in self.world_graph.rooms
                if room_kind_counts[room.kind] == 1
            ),
            *spoken_furniture,
        )

    @cached_property
    def rooms_of_repeated_kind(self) -> tuple[SpokenLocation, ...]:
        """
        The rooms whose kind another room has too, which a sentence names only where
        what it names there is in no other room of that kind.
        """
        room_kind_counts = Counter(room.kind for room in self.world_graph.rooms)
        return tuple(
            SpokenLocation(
                identifier=room.identifier,
                words=room.kind,
                room_identifier=room.identifier,
                has_open_surface=False,
            )
            for room in self.world_graph.rooms
            if room_kind_counts[room.kind] > 1
        )

    def is_resolved_by_objects(self, *, location: SpokenLocation, words: str) -> bool:
        """
        :param location: A location a sentence can name.
        :param words: The words for the objects the sentence names there.
        :return: Whether the location and the words single out one room: always for a
            location that :attr:`spoken_locations` holds, and for a room of a repeated
            kind only if of the rooms of its kind it alone has objects for the words, in
            the world and on the map.
        """
        if location not in self.rooms_of_repeated_kind:
            return True
        same_kind_identifiers = {
            room.identifier
            for room in self.rooms_of_repeated_kind
            if room.words == location.words
        }
        real_room_identifiers = {
            identifier
            for identifier in same_kind_identifiers
            if self.engine.perceive_objects(
                state=self.seen_from(location_identifier=identifier), words=words
            )
        }
        believed_places = self.state.believed_object_places
        mapped_room_identifiers = same_kind_identifiers & {
            self.world_graph.places_by_identifier[
                believed_places[item.identifier].location_identifier
            ].room_identifier
            for item in self.named_objects(words=words, places=believed_places)
        }
        return real_room_identifiers == mapped_room_identifiers == {location.identifier}

    @cached_property
    def spoken_locations_by_identifier(self) -> dict[str, SpokenLocation]:
        """
        The locations a sentence can name, by identifier.
        """
        return {location.identifier: location for location in self.spoken_locations}

    @cached_property
    def floors_by_room(self) -> dict[str, PlaceNode]:
        """
        The floor of each room that has one.
        """
        return {
            place.room_identifier: place
            for place in self.world_graph.places
            if PlaceCapability.FLOOR in place.capabilities
        }

    def bind_command(self, *, path: tuple[str, ...]) -> BoundCommand | None:
        """
        :param path: The names of a template and of the follow-ups that complete it.
        :return: The command about the world, or none if the choices found nothing the
            path needs, such as a guest who walks away once met.
        """
        templates = tuple(self.catalog.templates_by_name[name] for name in path)
        draft = CommandDraft()
        for template in templates:
            draft.part_slot_values.append({})
            for meaning in template.meanings:
                if not meaning.bind(binder=self, draft=draft):
                    return None
        return BoundCommand(
            path=path,
            sentence=self.render_sentence(templates=templates, draft=draft),
            goal=draft.to_command_goal(),
            needs_world_query=draft.needs_world_query,
            mentions=draft.vocabulary,
            stands_alone=any(template.stands_alone for template in templates),
        )

    # %% choosing
    def next_placeholder_name(self, *, prefix: Placeholder) -> str:
        """
        :param prefix: What the placeholder stands for.
        :return: A name that no other placeholder of this binder has.
        """
        return f"{prefix} {next(self.placeholder_numbers)}"

    def can_move_objects(self, *, object_identifiers: frozenset[str]) -> bool:
        """
        :param object_identifiers: Objects the robot has to take.
        :return: Whether its hand is empty, holds exactly these, or may put down what it
            holds.
        """
        held_identifier = self.state.held_object_identifier
        return (
            held_identifier is None
            or object_identifiers == {held_identifier}
            or (
                self.situation is not None
                and self.situation.kind is SituationKind.OCCUPIED_HAND
            )
        )

    def places_of(self, *, object_identifiers: frozenset[str]) -> frozenset[str]:
        """
        :param object_identifiers: Real and assumed objects.
        :return: Where those that really are in the world lie.
        """
        return frozenset(
            self.state.object_places[identifier].location_identifier
            for identifier in object_identifiers
            if identifier in self.state.object_places
        )

    def allowed_identifiers(self, *, goals: tuple[CommandGoal, ...]) -> frozenset[str]:
        """
        :param goals: The goals of the commands of an instruction.
        :return: The identifiers a plan may name: the operator, the rooms and places,
            the objects the map shows and the one in the hand, and the people the
            commands name.
        """
        return frozenset(
            {
                PersonName.OPERATOR,
                *(room.identifier for room in self.world_graph.rooms),
                *(place.identifier for place in self.world_graph.places),
                *(
                    location.object_identifier
                    for location in self.state.believed_object_locations
                ),
                *(
                    identifier
                    for identifier in (self.state.held_object_identifier,)
                    if identifier is not None
                ),
                *(name for goal in goals for name in goal.vocabulary.person_names),
            }
        )

    def assume_object(
        self, *, words: str, place_identifier: str, is_enclosed: bool = False
    ) -> ObjectNode:
        """
        :param words: What the sentence calls the object.
        :param place_identifier: The room or place the sentence puts it at.
        :param is_enclosed: Whether the object lies inside the place, which opens.
        :return: An object that only a planner believes in, at that place.
        """
        return ObjectNode(
            identifier=self.next_placeholder_name(prefix=Placeholder.OBJECT),
            label=words,
            place_identifier=place_identifier,
            is_enclosed=is_enclosed,
        )

    def mapped_objects_in_sight(
        self, *, mention: ObjectMention
    ) -> tuple[HouseholdItemNode, ...]:
        """
        :param mention: Objects a sentence names at a location.
        :return: The objects the map shows there for the same words.
        """
        return self.belief_engine.perceive_objects(
            state=self.seen_from(
                location_identifier=mention.search_location_identifier
            ),
            words=mention.words,
        )

    def named_objects(
        self, *, words: str, places: dict[str, ObjectLocation]
    ) -> tuple[ObjectNode, ...]:
        """
        :param words: Spoken words for objects.
        :param places: Where objects are, as the truth or the map has it.
        :return: The objects the words name that no closed container hides, in the order
            of the world.
        """
        return tuple(
            item
            for item in self.world_graph.objects
            if item.identifier in places
            and words.casefold() in item.names
            and self.state.is_reachable(location=places[item.identifier])
        )

    def choose_unlocated_words(
        self, *, words_slot: ObjectWordsSlot
    ) -> WordsOption | None:
        """
        :param words_slot: The slot that names the object.
        :return: Words for an object the robot could see, or for one that the situation
            removed from the world, or none if there is none.
        """
        items = (
            self.named_objects(words=ObjectWord.OBJECT, places=self.state.object_places)
            if self.removed_object is None
            else (self.removed_object,)
        )
        options = [
            option
            for item in items
            for option in self.object_words(item=item, words_slot=words_slot)
        ]
        return self.random_number_generator.choice(options) if options else None

    def plausible_room_identifier(
        self, *, visible_objects: tuple[ObjectNode, ...]
    ) -> str | None:
        """
        :param visible_objects: Objects of one type that the map does not show.
        :return: The room whose mapped objects share the most categories with them, the
            first of such rooms in the world, provided one of the objects really is
            there, or none.
        """
        categories = {
            category for item in visible_objects for category in item.category_labels
        }
        neighbours = Counter(
            self.world_graph.places_by_identifier[
                location.location_identifier
            ].room_identifier
            for location in self.state.believed_object_locations
            if location.location_identifier in self.world_graph.places_by_identifier
            and categories.intersection(
                self.world_graph.objects_by_identifier[
                    location.object_identifier
                ].category_labels
            )
        )
        room_identifier = max(
            (room.identifier for room in self.world_graph.rooms),
            key=neighbours.__getitem__,
            default=None,
        )
        visible_room_identifiers = {
            self.world_graph.places_by_identifier[
                self.state.object_places[item.identifier].location_identifier
            ].room_identifier
            for item in visible_objects
        }
        if (
            neighbours[room_identifier] == 0
            or room_identifier not in visible_room_identifiers
        ):
            return None
        return room_identifier

    def seen_from(self, *, location_identifier: str) -> SymbolicState:
        """
        :param location_identifier: A room or place.
        :return: The truth with the robot there.
        """
        return replace(self.state, robot_location=location_identifier)

    def seen_inside(self, *, location_identifier: str) -> SymbolicState:
        """
        :param location_identifier: A room or place.
        :return: The truth with the robot there and the place open if it opens.
        """
        if not self.engine.is_openable_place(location_identifier=location_identifier):
            return self.seen_from(location_identifier=location_identifier)
        return replace(
            self.seen_from(location_identifier=location_identifier),
            open_containers=self.state.open_containers | {location_identifier},
        )

    def choose_location(
        self, *, reference: SlotReference, excluded_identifiers: frozenset[str]
    ) -> SpokenLocation | None:
        """
        :param reference: The slot to fill.
        :param excluded_identifiers: The rooms and places the slot may not name, nor
            anything in them.
        :return: A location the slot names, or none if no location fits.
        """
        candidates = [
            location
            for location in self.spoken_locations
            if reference.accepts(location=location)
            and location.identifier not in excluded_identifiers
            and location.room_identifier not in excluded_identifiers
        ]
        if not candidates:
            return None
        location = self.random_number_generator.choice(candidates)
        self.fill_location_slot(reference=reference, location=location)
        return location

    def fill_location_slot(
        self, *, reference: SlotReference, location: SpokenLocation
    ) -> None:
        """
        :param reference: The slot to fill.
        :param location: The location it names.
        """
        text = location.words
        if reference.slot is LocationSlot.ROOM_OR_LOCATION_PHRASE:
            preposition = self.words_of_slot(
                slot=PrepositionSlot.IN if location.is_room else PrepositionSlot.AT
            )
            text = f"{preposition} the {location.words}"
        reference.slot_values[reference.slot] = text
        reference.named_identifiers.add(location.identifier)

    def words_of_slot(self, *, slot: str) -> str:
        """
        :param slot: A slot with a word list, such as ``goVerb``.
        :return: One of its words.
        """
        words = self.catalog.words[slot]
        if self.uses_everyday_words:
            words += self.catalog.everyday_words.get(slot, ())
        return self.random_number_generator.choice(words)

    @cached_property
    def talk_topics(self) -> dict[str, SayToken]:
        """
        What the robot says for each topic of the slot ``{talk}`` that the sentences may
        name.
        """
        if not self.uses_everyday_words:
            return self.catalog.talk
        return {**self.catalog.talk, **self.catalog.everyday_talk}

    def choose_object_mention(
        self, *, reference: SlotReference, words_slot: ObjectWordsSlot, on_floor: bool
    ) -> ObjectMention | None:
        """
        :param reference: The slot that names where the objects are.
        :param words_slot: The slot that names the objects.
        :param on_floor: Whether the objects lie on the floor of the named room.
        :return: Objects the robot sees at a location the slot names, or none if there
            are none.
        """
        candidates = [
            (location, search_location, option)
            for location in (*self.spoken_locations, *self.rooms_of_repeated_kind)
            if reference.accepts(location=location)
            for search_location in self.search_locations(
                location=location, on_floor=on_floor
            )
            for item in self.engine.perceive_objects(
                state=self.seen_inside(location_identifier=search_location),
                words=ObjectWord.OBJECT,
            )
            for option in self.object_words(item=item, words_slot=words_slot)
            if self.is_resolved_by_objects(location=location, words=option.words)
        ]
        if not candidates:
            return None
        location, search_location, option = self.random_number_generator.choice(
            candidates
        )
        self.fill_location_slot(reference=reference, location=location)
        found_objects = self.engine.perceive_objects(
            state=self.seen_inside(location_identifier=search_location),
            words=option.words,
        )
        return ObjectMention(
            location=location,
            slot_text=option.slot_text,
            search_location_identifier=search_location,
            words=option.words,
            found_objects=found_objects,
            is_inside_furniture=any(
                self.state.object_places[item.identifier].is_enclosed
                for item in found_objects
                if item.identifier in self.state.object_places
            ),
        )

    def search_locations(
        self, *, location: SpokenLocation, on_floor: bool
    ) -> tuple[str, ...]:
        """
        :param location: A location a sentence names.
        :param on_floor: Whether only the floor of the location counts.
        :return: Where the robot looks for what the sentence names there.
        """
        if not on_floor:
            return (location.identifier,)
        floor = self.floors_by_room.get(location.identifier)
        return () if floor is None or not location.is_room else (floor.identifier,)

    @staticmethod
    def object_words(
        *, item: HouseholdItemNode, words_slot: ObjectWordsSlot
    ) -> tuple[WordsOption, ...]:
        """
        :param item: An object.
        :param words_slot: A slot that names objects.
        :return: Every way the slot can name the object.
        """
        name = (WordsOption(slot_text=item.label, words=item.label),)
        categories = tuple(
            WordsOption(slot_text=category, words=category)
            for category in item.category_labels
        )
        return {
            ObjectWordsSlot.NAME: name,
            ObjectWordsSlot.CATEGORY: categories,
            ObjectWordsSlot.NAME_OR_CATEGORY: name + categories,
            ObjectWordsSlot.PLURAL_CATEGORY: tuple(
                WordsOption(slot_text=ensure_plural(category), words=category)
                for category in item.category_labels
            ),
            ObjectWordsSlot.ANY: (
                WordsOption(slot_text=ObjectWord.OBJECT, words=ObjectWord.OBJECT),
            ),
        }[words_slot]

    def choose_person_mention(
        self,
        *,
        reference: SlotReference,
        words_slot: PersonWordsSlot,
        walks: bool,
        placeholder_name: str,
    ) -> PersonMention | None:
        """
        :param reference: The slot that names where the people are.
        :param words_slot: The slot that names or describes them.
        :param walks: Whether the people walk to a room a sentence can name once met.
        :param placeholder_name: The name of the assumed person unless the slot names
            them.
        :return: People the robot finds at a location the slot names, all of whom walk
            or all of whom stay, and the same people from anywhere in the room, or none
            if there are none.
        """
        candidates = [
            (location, option)
            for guest in self.state.people
            if guest.name != PersonName.OPERATOR
            and (guest.location_after_meeting in self.spoken_locations_by_identifier)
            == walks
            for location in self.spoken_locations
            if reference.accepts(location=location)
            and (
                words_slot is not PersonWordsSlot.NAME
                or guest.location_identifier == location.identifier
            )
            and self.engine.is_in_sight(
                state=self.seen_from(location_identifier=location.identifier),
                location_identifier=guest.location_identifier,
            )
            for option in self.person_words(
                guest=guest,
                words_slot=words_slot,
                believed_person=PersonState(
                    name=(
                        guest.name
                        if words_slot is PersonWordsSlot.NAME
                        else placeholder_name
                    ),
                    location_identifier=location.identifier,
                    location_after_meeting=guest.location_after_meeting,
                ),
            )
        ]
        self.random_number_generator.shuffle(candidates)
        for location, option in candidates:
            mention = PersonMention(
                location=location,
                slot_text=option.slot_text,
                words=option.words,
                found_people=self.engine.perceive_people(
                    state=self.seen_from(location_identifier=location.identifier),
                    words=option.words,
                ),
                believed_person=option.believed_person,
            )
            if self.is_unambiguous(mention=mention, walks=walks):
                self.fill_location_slot(reference=reference, location=location)
                return mention
        return None

    def is_unambiguous(self, *, mention: PersonMention, walks: bool) -> bool:
        """
        :param mention: People a sentence names at a location.
        :param walks: Whether the people have to walk once met.
        :return: Whether all of them walk or all of them stay, and a search from
            anywhere in their room finds the same people.
        """
        from_room = self.engine.perceive_people(
            state=self.seen_from(location_identifier=mention.location.room_identifier),
            words=mention.words,
        )
        return from_room == mention.found_people and all(
            (person.location_after_meeting is not None) == walks
            for person in mention.found_people
        )

    @staticmethod
    def person_words(
        *, guest: PersonState, words_slot: PersonWordsSlot, believed_person: PersonState
    ) -> tuple[PersonWordsOption, ...]:
        """
        :param guest: A person.
        :param words_slot: A slot that names or describes people.
        :param believed_person: The person a planner assumes, without attributes.
        :return: Every way the slot can name the guest, each with the assumed person
            the words describe.
        """
        gesture = PersonState.gesture_descriptions.get(guest.gesture)
        posture = PersonState.posture_descriptions.get(guest.posture)
        clothing = guest.clothing_description
        gestures = (
            ()
            if gesture is None
            else (
                PersonWordsOption(
                    slot_text=gesture.singular,
                    words=gesture.singular,
                    believed_person=replace(believed_person, gesture=guest.gesture),
                ),
            )
        )
        postures = (
            ()
            if posture is None
            else (
                PersonWordsOption(
                    slot_text=posture.singular,
                    words=posture.singular,
                    believed_person=replace(believed_person, posture=guest.posture),
                ),
            )
        )
        options = {
            PersonWordsSlot.NAME: (
                PersonWordsOption(
                    slot_text=guest.name,
                    words=guest.name,
                    believed_person=believed_person,
                ),
            ),
            PersonWordsSlot.GESTURE: gestures,
            PersonWordsSlot.GESTURE_OR_POSTURE: gestures + postures,
            PersonWordsSlot.PLURAL_GESTURE_OR_POSTURE: tuple(
                PersonWordsOption(
                    slot_text=description.plural,
                    words=description.plural,
                    believed_person=believed_person,
                )
                for description in (gesture, posture)
                if description is not None
            ),
            PersonWordsSlot.ANYONE: (
                PersonWordsOption(
                    slot_text=PersonWord.PERSON,
                    words=PersonWord.PERSON,
                    believed_person=believed_person,
                ),
            ),
        }
        if clothing is not None:
            options[PersonWordsSlot.CLOTHING] = (
                PersonWordsOption(
                    slot_text=guest.clothing,
                    words=clothing.singular,
                    believed_person=replace(
                        believed_person,
                        clothing_color=guest.clothing_color,
                        clothing_item=guest.clothing_item,
                    ),
                ),
            )
            options[PersonWordsSlot.PLURAL_CLOTHING] = (
                PersonWordsOption(
                    slot_text=guest.plural_clothing,
                    words=clothing.plural,
                    believed_person=believed_person,
                ),
            )
        return options.get(words_slot, ())

    # %% sentence
    def render_sentence(
        self, *, templates: tuple[CommandTemplate, ...], draft: CommandDraft
    ) -> str:
        """
        :param templates: The template and its follow-ups.
        :param draft: Their bound slots.
        :return: The sentence, each follow-up written into the part before it.
        """
        text = ""
        for template, slot_values in reversed(
            list(zip(templates, draft.part_slot_values))
        ):
            text = CommandTemplate.slot_pattern.sub(
                lambda match: self.render_slot(
                    match=match, slot_values=slot_values, followup_text=text
                ),
                template.text,
            )
        return CommandTemplate.article_pattern.sub(
            lambda match: f"{indefinite_article(match[1])} {match[1]}", text
        )

    def render_slot(
        self, *, match: re.Match[str], slot_values: dict[str, str], followup_text: str
    ) -> str:
        """
        :param match: A slot of a template text.
        :param slot_values: The bound slots of its part.
        :param followup_text: The text of the follow-up of the part.
        :return: The text of the slot, which keeps an article for later.
        """
        slot = match[1]
        if slot == TemplateSlot.FOLLOWUP:
            return followup_text
        if slot == TemplateSlot.ARTICLE:
            return match[0]
        if slot == TemplateSlot.OBJECT_ARTICLE:
            is_definite = self.uses_everyday_words and (
                self.random_number_generator.choice((True, False))
            )
            return "the" if is_definite else f"{{{TemplateSlot.ARTICLE}}}"
        if slot in slot_values:
            return slot_values[slot]
        return self.words_of_slot(slot=slot)


# %% styles
class UtteranceStyle(StrEnum):
    """
    How an operator says an instruction.
    """

    OFFICIAL = "official"
    """
    The sentence as the official generator writes it.
    """

    POLITE = "polite"
    """
    The sentence as a request.
    """

    TRANSCRIBED = "transcribed"
    """
    The sentence as speech recognition writes it, in lower case and without punctuation.
    """

    WHISPER = "whisper"
    """
    The sentence as the Whisper speech recognition writes it, which is what the robot
    really hears: it starts with a capital letter and ends with a full stop.
    """

    @classproperty
    def punctuation_pattern(cls) -> re.Pattern[str]:
        """
        A character that speech recognition leaves out.
        """
        return re.compile(r"[^\w\s]")

    def write(self, *, sentence: str, request_pattern: str | None) -> str:
        """
        :param sentence: The commands of an instruction.
        :param request_pattern: How a polite request wraps the commands, with the
            commands as ``{command}``, or none to leave them unwrapped.
        :return: What the operator says.
        """
        if request_pattern is not None:
            sentence = request_pattern.format(command=sentence)
        if self is UtteranceStyle.TRANSCRIBED:
            return self.punctuation_pattern.sub("", sentence.casefold())
        if self is UtteranceStyle.WHISPER:
            sentence = sentence[0].upper() + sentence[1:]
            return sentence if sentence.endswith((".", "?")) else f"{sentence}."
        return sentence


# %% balance
ChoiceType = TypeVar("ChoiceType")


@dataclass(kw_only=True)
class ChoiceBalance(Generic[ChoiceType], SubClassSafeGeneric):
    """
    Keeps what a stream chooses close to the share it wants for each choice.
    """

    shares: dict[ChoiceType, float]
    """
    The share of all draws that each choice should get.
    """

    counts: Counter[ChoiceType] = field(default_factory=Counter)
    """
    How often each choice was recorded.
    """

    @classmethod
    def from_equal_shares(
        cls, *, choices: Iterable[ChoiceType]
    ) -> ChoiceBalance[ChoiceType]:
        """
        :param choices: The choices of a draw.
        :return: A balance that wants every choice equally often.
        """
        choice_list = list(choices)
        return cls(shares={choice: 1 / len(choice_list) for choice in choice_list})

    def rank_choices(self, *, random_number_generator: Random) -> list[ChoiceType]:
        """
        :param random_number_generator: Breaks ties.
        :return: Every choice with a share, the one furthest below its share first.
        """
        choices = [choice for choice, share in self.shares.items() if share > 0]
        random_number_generator.shuffle(choices)
        return sorted(
            choices, key=lambda choice: self.counts[choice] / self.shares[choice]
        )

    def choose_rarest(self, *, random_number_generator: Random) -> ChoiceType:
        """
        :param random_number_generator: Breaks ties.
        :return: The choice furthest below its share.
        """
        return self.rank_choices(random_number_generator=random_number_generator)[0]

    def record_choice(self, *, choice: ChoiceType) -> None:
        """
        :param choice: A choice that a kept draw made.
        """
        self.counts[choice] += 1


# %% stream
@dataclass(frozen=True, kw_only=True)
class CommandRequirements:
    """
    What the next command of an instruction has to be like.
    """

    used_paths: frozenset[tuple[str, ...]]
    """
    The paths the instruction has used, which no command repeats.
    """

    is_single_stage: bool
    """
    Whether the command has to have one stage, so that it can be composed.
    """

    is_query_free: bool
    """
    Whether the command has to name no place, object or person that a planner looks up.
    """

    allows_stand_alone: bool
    """
    Whether the command may be one that stands alone, because it is the only command of
    an instruction that no polite request wraps.
    """

    required_mentions: frozenset[str] = frozenset()
    """
    The identifiers and names of which the command has to mention one, or none if it may
    mention anything.
    """

    forbidden_object_names: frozenset[str] = frozenset()
    """
    The names by which the command may mention no object.
    """

    moves_object: bool = False
    """
    Whether the command has to make the robot take an object into its hand.
    """

    def drop_first_command_rules(self) -> CommandRequirements:
        """
        :return: The requirements for the commands after the first, which alone has to
            be about what the situation changed.
        """
        return replace(self, required_mentions=frozenset(), moves_object=False)

    def accepts(self, *, command: BoundCommand) -> bool:
        """
        :param command: A bound command.
        :return: Whether the command meets the requirements.
        """
        return (
            command.path not in self.used_paths
            and not (self.is_single_stage and len(command.goal.stages) > 1)
            and not (self.is_query_free and command.needs_world_query)
            and (self.allows_stand_alone or not command.stands_alone)
            and (
                not self.required_mentions
                or not self.required_mentions.isdisjoint(
                    command.mentions.location_identifiers
                    | command.mentions.object_names
                )
            )
            and self.forbidden_object_names.isdisjoint(command.mentions.object_names)
            and (
                not self.moves_object
                or any(
                    isinstance(atom, ObjectMovedGoal)
                    for stage in command.goal.stages
                    for atom in stage
                )
            )
        )


@dataclass(frozen=True, kw_only=True)
class DrawnInstruction(NestedTupleJSONSerializer):
    """
    An instruction an operator says in a world, with a plan that reaches its goal.
    """

    sentence: str
    """
    What the operator says.
    """

    goal: InstructionGoal
    """
    What the instruction asks for.
    """

    state: SymbolicState
    """
    The moment before the first step.
    """

    allowed_identifiers: frozenset[str]
    """
    The identifiers the plan may name, the operator included.
    """

    plan: InstructionPlan
    """
    The shortest plan, which the truth accepts.
    """

    situation_kind: SituationKind
    """
    How the map differs from the truth.
    """

    style: UtteranceStyle
    """
    How the operator says the instruction.
    """

    command_paths: tuple[tuple[str, ...], ...]
    """
    The path of every command, with a composed command counted by both of its paths.
    """

    composed_command_count: int
    """
    How many of the commands merge two commands.
    """

    needs_world_query: bool
    """
    Whether some command names a place, an object or a person that a planner looks up.
    """

    command_mentions: tuple[CommandVocabulary, ...]
    """
    What the sentence names for each command of the goal, also for a refused one.
    """


@dataclass(kw_only=True)
class InstructionDrawer:
    """
    Draws instructions, each in a world of its own choice of situation, commands and
    style, so that every choice keeps close to its share.
    """

    catalog: CommandCatalog
    """
    The commands.
    """

    random_number_generator: Random
    """
    Chooses where everyone is and which commands the operator gives.
    """

    query_free_share: float = 0.10
    """
    The share of instructions that name nothing a planner has to look up, with one or
    two commands that merge nothing, on a clean map.

    While it is missed, every other draw is of another kind, since earlier splits may
    have taken all the few sentences there are.
    """

    composed_share: float = 0.15
    """
    The share of commands that merge two commands.
    """

    maximum_expanded_states: int = 20000
    """
    How many nodes the search for the plan of one command expands before the draw is
    given up.
    """

    family_shares: dict[CommandFamily, float] = field(
        default_factory=lambda: {
            CommandFamily.GPSR: 0.63,
            CommandFamily.HOUSEHOLD: 0.24,
            CommandFamily.NAVIGATION: 0.05,
            CommandFamily.EGPSR: 0.08,
        }
    )
    """
    The share of all commands each family gets, split evenly over its paths.
    """

    situation_shares: dict[SituationKind, float] = field(
        default_factory=lambda: {
            SituationKind.CLEAN_MAP: 0.35,
            SituationKind.STALE_OBJECT_LOCATION: 0.12,
            SituationKind.UNMAPPED_OBJECT: 0.12,
            SituationKind.UNFULFILLABLE_TARGET: 0.12,
            SituationKind.OPEN_CONTAINER: 0.12,
            SituationKind.OCCUPIED_HAND: 0.12,
            SituationKind.ROBOT_HOLDING_OBJECT: 0.05,
        }
    )
    """
    The share of instructions in each situation.

    The one where the robot holds what the sentence is about is rarest, since only a few
    kinds of command fit it.
    """

    @cached_property
    def situation_balance(self) -> ChoiceBalance[SituationKind]:
        """
        How often each situation was drawn.
        """
        return ChoiceBalance(shares=self.situation_shares)

    @cached_property
    def query_free_balance(self) -> ChoiceBalance[bool]:
        """
        How often an instruction named nothing a planner has to look up.
        """
        return ChoiceBalance(
            shares={True: self.query_free_share, False: 1 - self.query_free_share}
        )

    @cached_property
    def composition_balance(self) -> ChoiceBalance[bool]:
        """
        How often a command merged two commands.
        """
        return ChoiceBalance(
            shares={True: self.composed_share, False: 1 - self.composed_share}
        )

    @cached_property
    def command_count_balance(self) -> ChoiceBalance[int]:
        """
        How often each number of commands was drawn.
        """
        return ChoiceBalance.from_equal_shares(
            choices=range(1, InstructionPlan.maximum_command_count + 1)
        )

    @cached_property
    def style_balance(self) -> ChoiceBalance[UtteranceStyle]:
        """
        How often each style was drawn.
        """
        return ChoiceBalance.from_equal_shares(choices=list(UtteranceStyle))

    @cached_property
    def path_balance(self) -> ChoiceBalance[tuple[str, ...]]:
        """
        How often each path of every family was drawn.
        """
        return ChoiceBalance(
            shares={
                path: share / len(self.catalog.paths_by_family[family])
                for family, share in self.family_shares.items()
                for path in self.catalog.paths_by_family[family]
            }
        )

    def draw(self, *, world_graph: WorldGraph) -> DrawnInstruction | None:
        """
        :param world_graph: The world the instruction is about.
        :return: An instruction whose plan reaches its goal on the truth, or none if the
            choices bind no such instruction. It counts for the balances only once
            :meth:`record_kept_instruction` records it.
        """
        style = self.style_balance.choose_rarest(
            random_number_generator=self.random_number_generator
        )
        is_query_free = self.query_free_balance.choose_rarest(
            random_number_generator=self.random_number_generator
        ) and self.random_number_generator.choice((True, False))
        situation = self.draw_situation(
            world_graph=world_graph, is_query_free=is_query_free
        )
        binder = CommandBinder(
            catalog=self.catalog,
            world_graph=world_graph,
            state=situation.state,
            random_number_generator=self.random_number_generator,
            situation=situation,
            uses_everyday_words=style is not UtteranceStyle.OFFICIAL,
        )
        compositions = (
            (False,) * self.random_number_generator.choice((1, 2))
            if is_query_free
            else self.choose_compositions(
                command_count=self.command_count_balance.choose_rarest(
                    random_number_generator=self.random_number_generator
                )
            )
        )
        hand_is_occupied = situation.kind is SituationKind.OCCUPIED_HAND
        situation_names = self.situation_mentions(
            world_graph=world_graph, situation=situation
        )
        command_groups = self.bind_command_groups(
            binder=binder,
            compositions=compositions,
            requirements=CommandRequirements(
                used_paths=frozenset(),
                is_single_stage=False,
                is_query_free=is_query_free,
                allows_stand_alone=compositions == (False,)
                and style is not UtteranceStyle.POLITE,
                required_mentions=frozenset() if hand_is_occupied else situation_names,
                forbidden_object_names=(
                    situation_names | {ObjectWord.OBJECT}
                    if hand_is_occupied
                    else frozenset()
                ),
                moves_object=hand_is_occupied,
            ),
        )
        if command_groups is None:
            return None
        commands = [
            group[0] if len(group) == 1 else group[0].compose(second=group[1])
            for group in command_groups
        ]
        if None in commands:
            return None
        if hand_is_occupied:
            commands[0] = commands[0].allow_releasing(
                object_identifier=situation.changed_identifier
            )
        goal = InstructionGoal(commands=tuple(command.goal for command in commands))
        allowed_identifiers = binder.allowed_identifiers(goals=goal.commands)
        plan = self.find_accepted_plan(
            world_graph=world_graph,
            goal=goal,
            state=situation.state,
            allowed_identifiers=allowed_identifiers,
        )
        if plan is None:
            return None
        paths = tuple(command.path for group in command_groups for command in group)
        return DrawnInstruction(
            sentence=self.write_sentence(commands=commands, style=style),
            goal=goal,
            state=situation.state,
            allowed_identifiers=allowed_identifiers,
            plan=plan,
            situation_kind=situation.kind,
            style=style,
            command_paths=paths,
            composed_command_count=sum(len(group) == 2 for group in command_groups),
            needs_world_query=any(command.needs_world_query for command in commands),
            command_mentions=tuple(command.mentions for command in commands),
        )

    def situation_mentions(
        self, *, world_graph: WorldGraph, situation: Situation
    ) -> frozenset[str]:
        """
        :param world_graph: The world of the instruction.
        :param situation: How the map differs from the truth.
        :return: The identifier of what the situation changed and, if it is an object, the
            names of the object, or nothing on a clean map. The first command has to
            mention one of them, unless the object is only in the way of it.
        """
        if situation.changed_identifier is None:
            return frozenset()
        item = world_graph.objects_by_identifier.get(situation.changed_identifier)
        names = frozenset() if item is None else item.names - {ObjectWord.OBJECT}
        return names | {situation.changed_identifier}

    def write_sentence(
        self, *, commands: list[BoundCommand], style: UtteranceStyle
    ) -> str:
        """
        :param commands: The commands of an instruction, as the official generator
            writes them.
        :param style: How the operator says the instruction.
        :return: What the operator says: the commands joined, in a polite request unless
            the style is official or a command stands alone, and with a filler if the
            style is transcribed.
        """
        is_wrapped = style is UtteranceStyle.POLITE or (
            style is not UtteranceStyle.OFFICIAL
            and self.random_number_generator.choice((True, False))
        )
        request_pattern = (
            self.random_number_generator.choice(self.catalog.polite_requests)
            if is_wrapped and not any(command.stands_alone for command in commands)
            else None
        )
        connectors = (
            (self.catalog.official_connector,)
            if style is UtteranceStyle.OFFICIAL
            else (
                *self.catalog.connectors,
                *(() if request_pattern else self.catalog.sentence_connectors),
            )
        )
        sentence = commands[0].sentence
        for command in commands[1:]:
            connector = self.random_number_generator.choice(connectors)
            sentence = f"{sentence}{connector}{command.sentence}"
        sentence = style.write(sentence=sentence, request_pattern=request_pattern)
        if style is UtteranceStyle.TRANSCRIBED:
            return self.add_filler(sentence=sentence)
        return sentence

    def add_filler(self, *, sentence: str) -> str:
        """
        :param sentence: A transcribed sentence.
        :return: The sentence, or the sentence with one filler of speech at its start or,
            for a hesitation, before a *the*.
        """
        filler = self.random_number_generator.choice(
            (None, *self.catalog.hesitations, *self.catalog.openers)
        )
        if filler is None:
            return sentence
        positions = [0]
        if filler in self.catalog.hesitations:
            positions += [match.start() for match in re.finditer(r"\bthe\b", sentence)]
        position = self.random_number_generator.choice(positions)
        return f"{sentence[:position]}{filler} {sentence[position:]}"

    def record_kept_instruction(self, *, drawn_instruction: DrawnInstruction) -> None:
        """
        Counts the choices of an instruction the dataset keeps for the balances.

        :param drawn_instruction: An instruction of :meth:`draw` that the dataset keeps.
        """
        command_count = len(drawn_instruction.goal.commands)
        composed_count = drawn_instruction.composed_command_count
        self.situation_balance.record_choice(choice=drawn_instruction.situation_kind)
        self.command_count_balance.record_choice(choice=command_count)
        self.style_balance.record_choice(choice=drawn_instruction.style)
        self.query_free_balance.record_choice(
            choice=not drawn_instruction.needs_world_query
        )
        for is_composed in (True,) * composed_count + (False,) * (
            command_count - composed_count
        ):
            self.composition_balance.record_choice(choice=is_composed)
        for path in drawn_instruction.command_paths:
            self.path_balance.record_choice(choice=path)

    def find_accepted_plan(
        self,
        *,
        world_graph: WorldGraph,
        goal: InstructionGoal,
        state: SymbolicState,
        allowed_identifiers: frozenset[str],
    ) -> InstructionPlan | None:
        """
        :param world_graph: The world of the instruction.
        :param goal: What the instruction asks for.
        :param state: The moment before the first step.
        :param allowed_identifiers: The identifiers the plan may name.
        :return: The shortest plan under the map if the truth accepts it, or none.
        """
        plan = AStarPlanner(
            world_graph=world_graph,
            maximum_expanded_states=self.maximum_expanded_states,
        ).plan_instruction(
            goal=goal, state=state, allowed_identifiers=allowed_identifiers
        )
        if plan is None:
            return None
        report = PlanVerifier(world_graph=world_graph).verify_plan(
            plan_text=plan.to_python_text(),
            goal=goal,
            state=state,
            allowed_identifiers=allowed_identifiers,
        )
        if isinstance(report, CompletedPlan) and report.is_goal_reached:
            return plan
        return None

    def draw_situation(
        self, *, world_graph: WorldGraph, is_query_free: bool
    ) -> Situation:
        """
        :param world_graph: The world of the instruction.
        :param is_query_free: Whether the instruction names nothing a planner looks up.
        :return: The first moment of an episode, with the robot, the guests and the
            operator somewhere, of whom the robot does not know where the operator is,
            on a clean map if the instruction is query-free, else in the rarest
            situation that the world allows.
        """
        locations = [
            *(room.identifier for room in world_graph.rooms),
            *(
                place.identifier
                for place in world_graph.places
                if PlaceCapability.FLOOR not in place.capabilities
            ),
        ]
        clean_state = GuestSpawner(world_graph=world_graph).spawn_guests(
            state=SymbolicState.from_world_graph(
                world_graph=world_graph,
                robot_location=self.random_number_generator.choice(locations),
                operator_location=self.random_number_generator.choice(locations),
            ).hide_operator_location(),
            random_number_generator=self.random_number_generator,
        )
        perturber = SituationPerturber(world_graph=world_graph)
        situations = (
            perturber.perturb_state(
                state=clean_state,
                kind=kind,
                random_number_generator=self.random_number_generator,
            )
            for kind in (
                [SituationKind.CLEAN_MAP]
                if is_query_free
                else self.situation_balance.rank_choices(
                    random_number_generator=self.random_number_generator
                )
            )
        )
        return next(situation for situation in situations if situation is not None)

    def choose_compositions(self, *, command_count: int) -> tuple[bool, ...]:
        """
        :param command_count: How many commands the instruction has.
        :return: Whether each command merges two commands, each chosen as if the ones
            before it were already kept.
        """
        planned = replace(
            self.composition_balance,
            counts=Counter(self.composition_balance.counts),
        )
        compositions = []
        for _ in range(command_count):
            is_composed = planned.choose_rarest(
                random_number_generator=self.random_number_generator
            )
            planned.record_choice(choice=is_composed)
            compositions.append(is_composed)
        return tuple(compositions)

    def bind_command_groups(
        self,
        *,
        binder: CommandBinder,
        compositions: tuple[bool, ...],
        requirements: CommandRequirements,
    ) -> tuple[tuple[BoundCommand, ...], ...] | None:
        """
        :param binder: Binds the commands of the instruction.
        :param compositions: Whether each command merges two commands.
        :param requirements: What the commands are like, of which the later commands
            meet only :meth:`CommandRequirements.drop_first_command_rules`.
        :return: For each command the one or two commands it is made of, or none if some
            command has no path that binds.
        """
        groups: list[tuple[BoundCommand, ...]] = []
        for is_composed in compositions:
            group = self.bind_command_group(
                binder=binder,
                is_composed=is_composed,
                requirements=replace(
                    requirements.drop_first_command_rules() if groups else requirements,
                    used_paths=frozenset(
                        command.path for earlier in groups for command in earlier
                    ),
                ),
            )
            if group is None:
                return None
            groups.append(group)
        return tuple(groups)

    def bind_command_group(
        self,
        *,
        binder: CommandBinder,
        is_composed: bool,
        requirements: CommandRequirements,
    ) -> tuple[BoundCommand, ...] | None:
        """
        :param binder: Binds the commands of the instruction.
        :param is_composed: Whether the command merges two commands.
        :param requirements: What the commands are like, whose used paths are those of the
            earlier commands.
        :return: The command, or the two single-stage commands that are composed into
            one, or none if some path is missing that binds.
        """
        group: list[BoundCommand] = []
        while len(group) < (2 if is_composed else 1):
            command = self.bind_next_command(
                binder=binder,
                requirements=replace(
                    requirements.drop_first_command_rules() if group else requirements,
                    used_paths=requirements.used_paths
                    | {earlier.path for earlier in group},
                    is_single_stage=is_composed,
                ),
            )
            if command is None:
                return None
            group.append(command)
        return tuple(group)

    def bind_next_command(
        self, *, binder: CommandBinder, requirements: CommandRequirements
    ) -> BoundCommand | None:
        """
        :param binder: Binds the commands of the instruction.
        :param requirements: What the command has to be like.
        :return: The command of the rarest path that binds under the requirements, or
            none if there is none.
        """
        for path in self.path_balance.rank_choices(
            random_number_generator=self.random_number_generator
        ):
            command = binder.bind_command(path=path)
            if command is not None and requirements.accepts(command=command):
                return command
        return None
