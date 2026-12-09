"""
The commands of the official GPSR and EGPSR command generator, and the binder that
writes one of their template paths as a sentence about a world together with the goal
of that sentence.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from enum import StrEnum
from functools import cached_property
from pathlib import Path
from random import Random

import yaml
from krrood.entity_query_language.verbalization.morphology import (
    ensure_plural,
    indefinite_article,
)
from krrood.patterns.classproperty import classproperty
from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import Any, Callable

from cramspeech.plan_dataset.domain import (
    ActionTransitionEngine,
    PersonState,
    PersonWord,
    SymbolicState,
    TruthOracle,
)
from cramspeech.plan_dataset.plan_language import (
    ObjectSuperlative,
    PersonFeature,
    PersonName,
    PlanAction,
    SayToken,
)
from cramspeech.plan_dataset.planning import (
    CommandGoal,
    CommandVocabulary,
    ComparisonRequest,
    CountRequest,
    EntityFoundGoal,
    FeatureFoundOutGoal,
    GoalAtom,
    ObjectDeliveredGoal,
    ObjectPlacedGoal,
    PersonEscortedGoal,
    RobotAtGoal,
    SpeechDeliveredGoal,
)
from cramspeech.plan_dataset.world import (
    HouseholdItemNode,
    ObjectWord,
    PlaceCapability,
    PlaceNode,
    WorldGraph,
)


# %% resources
class CommandResourcePath(PathEnumeration):
    """
    The data files of the commands.
    """

    COMMANDS = Path(__file__).parent / "resources" / "commands.yaml"
    """
    The templates, word lists and meanings of the official commands.
    """


class CommandResourceKey(StrEnum):
    """
    The keys of the command file.
    """

    WORDS = "words"
    """
    The word lists, by slot.
    """

    TALK = "talk"
    """
    What the robot says for each topic.
    """

    PERSON_INFORMATION = "person_information"
    """
    The features of a person a command asks for.
    """

    TEMPLATES = "templates"
    """
    The GPSR templates.
    """

    FOLLOWUPS = "followups"
    """
    The follow-ups.
    """

    FOLLOWUP_CHOICES = "followup_choices"
    """
    The names that complete each follow-up slot.
    """

    EGPSR_TEMPLATES = "egpsr_templates"
    """
    The EGPSR families.
    """

    TEXT = "text"
    """
    The wording of a template.
    """

    MEANINGS = "meanings"
    """
    What a template asks for.
    """


class TemplateSlot(StrEnum):
    """
    The slots of a template text that no meaning and no word list fills.
    """

    FOLLOWUP = "FOLLOWUP"
    """
    The text of the follow-up, written as ``{FOLLOWUP:key}``.
    """

    ARTICLE = "art"
    """
    The indefinite article of the word after it.
    """


class PrepositionSlot(StrEnum):
    """
    The word lists of the prepositions that a location phrase starts with.
    """

    IN = "inLocPrep"
    """
    Before a room.
    """

    AT = "atLocPrep"
    """
    Before a piece of furniture.
    """


# %% slots
class LocationSlot(StrEnum):
    """
    The slots of the official generator that name a location.
    """

    ROOM = "room"
    """
    A room.
    """

    LOCATION = "loc"
    """
    A piece of furniture.
    """

    SECOND_LOCATION = "loc2"
    """
    A piece of furniture the command did not name before.
    """

    PLACEMENT = "plcmtLoc"
    """
    A piece of furniture objects lie on in plain sight.
    """

    SECOND_PLACEMENT = "plcmtLoc2"
    """
    Such furniture the command did not name before.
    """

    LOCATION_OR_ROOM = "loc_room"
    """
    A piece of furniture or a room.
    """

    SECOND_LOCATION_OR_ROOM = "loc2_room2"
    """
    A piece of furniture or a room the command did not name before.
    """

    ROOM_OR_LOCATION_PHRASE = "inRoom_atLoc"
    """
    A room after *in the*, or a piece of furniture after *at the*.
    """

    HERE = "here"
    """
    The location slot of the part that sent the robot somewhere, which the object or
    person of the next part fills.
    """

    @property
    def takes_rooms(self) -> bool:
        """
        Whether the slot may name a room.
        """
        return self in (
            LocationSlot.ROOM,
            LocationSlot.LOCATION_OR_ROOM,
            LocationSlot.SECOND_LOCATION_OR_ROOM,
            LocationSlot.ROOM_OR_LOCATION_PHRASE,
        )

    @property
    def takes_places(self) -> bool:
        """
        Whether the slot may name a piece of furniture.
        """
        return self is not LocationSlot.ROOM

    @property
    def is_second(self) -> bool:
        """
        Whether the slot names a location other than those the command named before.
        """
        return self in (
            LocationSlot.SECOND_LOCATION,
            LocationSlot.SECOND_PLACEMENT,
            LocationSlot.SECOND_LOCATION_OR_ROOM,
        )

    @property
    def takes_only_open_surfaces(self) -> bool:
        """
        Whether the slot names only furniture objects lie on in plain sight.
        """
        return self in (LocationSlot.PLACEMENT, LocationSlot.SECOND_PLACEMENT)


class ObjectWordsSlot(StrEnum):
    """
    The slots of the official generator that name objects.
    """

    NAME = "obj"
    """
    The type of an object, such as *apple*.
    """

    CATEGORY = "singCat"
    """
    A more general type, such as *fruit*.
    """

    NAME_OR_CATEGORY = "obj_singCat"
    """
    The type or a more general type.
    """

    PLURAL_CATEGORY = "plurCat"
    """
    A more general type in the plural, such as *fruits*.
    """

    ANY = "object"
    """
    The word *object*, which the text spells out.
    """


class PersonWordsSlot(StrEnum):
    """
    The slots of the official generator that name or describe people.
    """

    NAME = "name"
    """
    The name of a guest.
    """

    GESTURE = "gestPers"
    """
    One person by gesture, such as *waving person*.
    """

    GESTURE_OR_POSTURE = "gestPers_posePers"
    """
    One person by gesture or posture, such as *sitting person*.
    """

    PLURAL_GESTURE_OR_POSTURE = "gestPersPlur_posePersPlur"
    """
    People by gesture or posture, such as *sitting persons*.
    """

    CLOTHING = "colorClothe"
    """
    The clothing of one person, such as *red jacket*.
    """

    PLURAL_CLOTHING = "colorClothes"
    """
    The clothing of people, such as *red jackets*.
    """

    ANYONE = "person"
    """
    The word *person*, which the text spells out.
    """


class MeaningSlot(StrEnum):
    """
    The slots of the official generator that a meaning fills with what it asks for.
    """

    FEATURE = "persInfo"
    """
    The feature to find out, such as *pose*.
    """

    SUPERLATIVE = "objComp"
    """
    The property to compare by, such as *biggest*.
    """

    TALK = "talk"
    """
    The topic to talk about, such as *the time*.
    """


class SpokenWords(StrEnum):
    """
    What the robot says to a listener.
    """

    TALK = "talk"
    """
    The answer to the topic of the slot ``{talk}``.
    """

    GREETING = "greeting"
    """
    A greeting.
    """

    RESULT = "result"
    """
    What an earlier part counted, compared or found out.
    """


class Addressee(StrEnum):
    """
    Whom the robot speaks to or hands an object to.
    """

    OPERATOR = "operator"
    """
    The person who speaks the command.
    """

    PERSON = "person"
    """
    The person an earlier part of the command named.
    """


# %% what the world offers
@dataclass(frozen=True, kw_only=True)
class SpokenLocation:
    """
    A room or a piece of furniture that one name picks out of its world.
    """

    identifier: str
    """
    The room or place.
    """

    words: str
    """
    The name a sentence calls it by.
    """

    room_identifier: str
    """
    The room it is, or the room it stands in.
    """

    has_open_surface: bool
    """
    Whether objects on it lie in plain sight.
    """

    @property
    def is_room(self) -> bool:
        """
        Whether the location is a room.
        """
        return self.identifier == self.room_identifier

    def fits(self, *, slot: LocationSlot) -> bool:
        """
        :param slot: A slot of a template.
        :return: Whether the slot may name this location.
        """
        if self.is_room:
            return slot.takes_rooms
        return slot.takes_places and (
            self.has_open_surface or not slot.takes_only_open_surfaces
        )


@dataclass(frozen=True, kw_only=True)
class SlotReference:
    """
    A location slot of one part of a command.
    """

    slot_values: dict[str, str]
    """
    The values of the slots of that part.
    """

    slot: LocationSlot
    """
    The slot.
    """

    named_identifiers: set[str]
    """
    The locations the command named so far.
    """

    def accepts(self, *, location: SpokenLocation) -> bool:
        """
        :param location: A location a sentence can name.
        :return: Whether the slot may name it.
        """
        return location.fits(slot=self.slot) and not (
            self.slot.is_second and location.identifier in self.named_identifiers
        )


@dataclass(frozen=True, kw_only=True)
class WordsOption:
    """
    One way a sentence can name an entity.
    """

    slot_text: str
    """
    The text of the slot.
    """

    words: str
    """
    The words a plan searches for, which may differ from the slot text, such as
    *person wearing a red jacket* for *red jacket*.
    """


@dataclass(frozen=True, kw_only=True)
class PersonWordsOption(WordsOption):
    """
    One way a sentence can name a person.
    """

    believed_person: PersonState
    """
    The person as the sentence describes them, with no attribute it leaves out.
    """


@dataclass(frozen=True, kw_only=True)
class ObjectMention:
    """
    Objects a part of a command names, and where.
    """

    location: SpokenLocation
    """
    The location the sentence names.
    """

    slot_text: str
    """
    The text of the slot that names the objects.
    """

    search_location_identifier: str
    """
    The room or place where the robot sees the objects.
    """

    words: str
    """
    The words a plan searches for.
    """

    found_objects: tuple[HouseholdItemNode, ...]
    """
    The objects the robot finds there for the words, the first it goes to first.
    """


@dataclass(frozen=True, kw_only=True)
class PersonMention:
    """
    People a part of a command names, and where.
    """

    location: SpokenLocation
    """
    The location the sentence names.
    """

    slot_text: str
    """
    The text of the slot that names or describes the people.
    """

    words: str
    """
    The name or description a plan searches for.
    """

    found_people: tuple[PersonState, ...]
    """
    The people the robot finds there for the words, the first it goes to first.
    """

    believed_person: PersonState
    """
    The person as a planner assumes them from the sentence.
    """

    @property
    def names(self) -> frozenset[str]:
        """
        The names of the found people and of the assumed one.
        """
        return frozenset(
            {*(person.name for person in self.found_people), self.believed_person.name}
        )


# %% draft
@dataclass(kw_only=True)
class CommandDraft:
    """
    What the parts of one command bound so far.
    """

    part_slot_values: list[dict[str, str]] = field(default_factory=list)
    """
    The slot values of each part, in the order of the path.
    """

    stages: list[list[GoalAtom]] = field(default_factory=lambda: [[]])
    """
    The facts of each stage of the goal.
    """

    vocabulary: CommandVocabulary = field(default_factory=CommandVocabulary)
    """
    What the sentence names.
    """

    assumed_people: list[PersonState] = field(default_factory=list)
    """
    The people the sentence describes, as a planner assumes them.
    """

    named_location_identifiers: set[str] = field(default_factory=set)
    """
    The locations the slots of the command named so far.
    """

    pending_location: SlotReference | None = None
    """
    The location slot that the next object or person fills.
    """

    object_focus: ObjectMention | None = None
    """
    The objects the latest part named.
    """

    person_focus: PersonMention | None = None
    """
    The people the latest part named.
    """

    result_texts: frozenset[str] = frozenset()
    """
    What the robot can truly say after it counted, compared or found out.
    """

    @property
    def slot_values(self) -> dict[str, str]:
        """
        The slot values of the part that is being bound.
        """
        return self.part_slot_values[-1]

    def reference_slot(self, *, slot: LocationSlot) -> SlotReference:
        """
        :param slot: A location slot of the part that is being bound.
        :return: The slot to fill, which for :attr:`LocationSlot.HERE` is the pending
            one of an earlier part.
        """
        if slot is LocationSlot.HERE:
            return self.pending_location
        return SlotReference(
            slot_values=self.slot_values,
            slot=slot,
            named_identifiers=self.named_location_identifiers,
        )

    @property
    def focus_object_identifiers(self) -> frozenset[str]:
        """
        The objects the latest part that named objects named.
        """
        return frozenset(item.identifier for item in self.object_focus.found_objects)

    def addressee_names(self, *, addressee: Addressee) -> frozenset[str]:
        """
        :param addressee: Whom the robot addresses.
        :return: The names of the people who count as the addressee.
        """
        if addressee is Addressee.OPERATOR:
            return frozenset({PersonName.OPERATOR})
        return self.person_focus.names

    def add_vocabulary(self, *, vocabulary: CommandVocabulary) -> None:
        """
        :param vocabulary: More words and places the sentence names.
        """
        self.vocabulary = self.vocabulary.union(other=vocabulary)

    def to_command_goal(self) -> CommandGoal:
        """
        :return: The goal of the command.
        """
        return CommandGoal(
            stages=tuple(tuple(stage) for stage in self.stages),
            assumed_people=tuple(self.assumed_people),
            vocabulary=self.vocabulary,
        )


# %% meanings
class MeaningKind(StrEnum):
    """
    What a part of a command means, as the command file names it.
    """

    GO_TO = "go_to"
    """
    Read as :class:`GoToMeaning`.
    """

    OBJECT = "object"
    """
    Read as :class:`ObjectMeaning`.
    """

    PERSON = "person"
    """
    Read as :class:`PersonMeaning`.
    """

    OPERATOR = "operator"
    """
    Read as :class:`OperatorMeaning`.
    """

    COUNT_OBJECTS = "count_objects"
    """
    Read as :class:`CountObjectsMeaning`.
    """

    COUNT_PEOPLE = "count_people"
    """
    Read as :class:`CountPeopleMeaning`.
    """

    COMPARE_OBJECTS = "compare_objects"
    """
    Read as :class:`CompareObjectsMeaning`.
    """

    FIND_OUT = "find_out"
    """
    Read as :class:`FindOutMeaning`.
    """

    TELL = "tell"
    """
    Read as :class:`TellMeaning`.
    """

    DELIVER = "deliver"
    """
    Read as :class:`DeliverMeaning`.
    """

    PLACE = "place"
    """
    Read as :class:`PlaceMeaning`.
    """

    THROW_AWAY = "throw_away"
    """
    Read as :class:`ThrowAwayMeaning`.
    """

    ESCORT = "escort"
    """
    Read as :class:`EscortMeaning`.
    """


class MeaningField(StrEnum):
    """
    The keys of a meaning in the command file.
    """

    KIND = "kind"
    """
    Which :class:`MeaningKind` the meaning is.
    """

    LOCATION = "location"
    """
    The slot that names where, read as :class:`LocationSlot`.
    """

    DESTINATION = "destination"
    """
    The slot that names where an escort ends.
    """

    WALKS_TO = "walks_to"
    """
    The slot that names the room a person walks to once met.
    """

    OBJECT_WORDS = "object_words"
    """
    The slot that names objects, read as :class:`ObjectWordsSlot`.
    """

    PERSON_WORDS = "person_words"
    """
    The slot that names people, read as :class:`PersonWordsSlot`.
    """

    TEXT = "text"
    """
    What the robot says, read as :class:`SpokenWords`.
    """

    LISTENER = "listener"
    """
    Whom the robot speaks to, read as :class:`Addressee`.
    """

    RECIPIENT = "recipient"
    """
    Whom the robot hands objects to, read as :class:`Addressee`.
    """

    ACTION = "action"
    """
    Whether the robot follows or guides.
    """

    ON_FLOOR = "on_floor"
    """
    Whether the objects lie on the floor.
    """


@dataclass(frozen=True, kw_only=True)
class Meaning(ABC):
    """
    What one part of a command asks for, which binds its slots to a world.
    """

    @abstractmethod
    def bind(self, *, binder: CommandBinder, draft: CommandDraft) -> bool:
        """
        Fills the slots of the part and adds to the goal of the draft.

        :param binder: The world and the choices.
        :param draft: The command so far.
        :return: Whether the world has what the meaning needs.
        """

    @classproperty
    def meaning_classes(cls) -> dict[MeaningKind, type[Meaning]]:
        """
        The class of each kind of meaning.
        """
        return {
            MeaningKind.GO_TO: GoToMeaning,
            MeaningKind.OBJECT: ObjectMeaning,
            MeaningKind.PERSON: PersonMeaning,
            MeaningKind.OPERATOR: OperatorMeaning,
            MeaningKind.COUNT_OBJECTS: CountObjectsMeaning,
            MeaningKind.COUNT_PEOPLE: CountPeopleMeaning,
            MeaningKind.COMPARE_OBJECTS: CompareObjectsMeaning,
            MeaningKind.FIND_OUT: FindOutMeaning,
            MeaningKind.TELL: TellMeaning,
            MeaningKind.DELIVER: DeliverMeaning,
            MeaningKind.PLACE: PlaceMeaning,
            MeaningKind.THROW_AWAY: ThrowAwayMeaning,
            MeaningKind.ESCORT: EscortMeaning,
        }

    @classproperty
    def field_types(cls) -> dict[MeaningField, Callable[[Any], Any]]:
        """
        The type each value of a meaning in the command file is read as.
        """
        return {
            MeaningField.KIND: MeaningKind,
            MeaningField.LOCATION: LocationSlot,
            MeaningField.DESTINATION: LocationSlot,
            MeaningField.WALKS_TO: LocationSlot,
            MeaningField.OBJECT_WORDS: ObjectWordsSlot,
            MeaningField.PERSON_WORDS: PersonWordsSlot,
            MeaningField.TEXT: SpokenWords,
            MeaningField.LISTENER: Addressee,
            MeaningField.RECIPIENT: Addressee,
            MeaningField.ACTION: PlanAction,
            MeaningField.ON_FLOOR: bool,
        }

    @classmethod
    def from_json(cls, *, data: dict[str, Any]) -> Meaning:
        """
        :param data: One meaning of the command file.
        :return: The meaning.
        """
        values = {key: cls.field_types[key](value) for key, value in data.items()}
        kind = values.pop(MeaningField.KIND)
        return cls.meaning_classes[kind](**values)


@dataclass(frozen=True, kw_only=True)
class GoToMeaning(Meaning):
    """
    The robot goes to the location where the next part finds its object or person.
    """

    location: LocationSlot
    """
    The slot that names the location.
    """

    def bind(self, *, binder: CommandBinder, draft: CommandDraft) -> bool:
        draft.pending_location = draft.reference_slot(slot=self.location)
        return True


@dataclass(frozen=True, kw_only=True)
class ObjectMeaning(Meaning):
    """
    The part names objects at a location, which later parts act on.
    """

    object_words: ObjectWordsSlot
    """
    The slot that names the objects.
    """

    location: LocationSlot
    """
    The slot that names where they are.
    """

    on_floor: bool = False
    """
    Whether the objects lie on the floor of the room the slot names.
    """

    def bind(self, *, binder: CommandBinder, draft: CommandDraft) -> bool:
        mention = binder.choose_object_mention(
            reference=draft.reference_slot(slot=self.location),
            words_slot=self.object_words,
            on_floor=self.on_floor,
        )
        if mention is None:
            return False
        draft.slot_values[self.object_words] = mention.slot_text
        draft.object_focus = mention
        draft.add_vocabulary(
            vocabulary=CommandVocabulary(
                location_identifiers=frozenset(
                    {mention.location.identifier, mention.search_location_identifier}
                ),
                object_names=frozenset({mention.words}),
            )
        )
        return True


@dataclass(frozen=True, kw_only=True)
class PersonMeaning(Meaning):
    """
    The part names people at a location, whom later parts act on.
    """

    person_words: PersonWordsSlot
    """
    The slot that names or describes the people.
    """

    location: LocationSlot
    """
    The slot that names where they are.
    """

    walks_to: LocationSlot | None = None
    """
    The slot that names the room the person walks to once met, and where the robot
    finds them again, or none if they stay.
    """

    def bind(self, *, binder: CommandBinder, draft: CommandDraft) -> bool:
        mention = binder.choose_person_mention(
            reference=draft.reference_slot(slot=self.location),
            words_slot=self.person_words,
            walks=self.walks_to is not None,
            placeholder_name=f"{binder.placeholder_name_prefix} "
            f"{len(draft.assumed_people) + 1}",
        )
        if mention is None:
            return False
        draft.slot_values[self.person_words] = mention.slot_text
        draft.person_focus = mention
        draft.assumed_people.append(mention.believed_person)
        draft.add_vocabulary(
            vocabulary=CommandVocabulary(
                location_identifiers=frozenset({mention.location.identifier}),
                person_names=frozenset({mention.words}),
            )
        )
        if self.walks_to is not None:
            self.add_walk(binder=binder, draft=draft, mention=mention)
        return True

    def add_walk(
        self, *, binder: CommandBinder, draft: CommandDraft, mention: PersonMention
    ) -> None:
        """
        Asks to meet the person first and to stand beside them in the room they walked
        to last.

        :param binder: The world and the choices.
        :param draft: The command so far.
        :param mention: The person who walks.
        """
        room = binder.spoken_locations_by_identifier[
            mention.believed_person.location_after_meeting
        ]
        binder.fill_location_slot(
            reference=draft.reference_slot(slot=self.walks_to), location=room
        )
        draft.stages[-1].append(EntityFoundGoal(entity_identifiers=mention.names))
        draft.stages.append([RobotAtGoal(target_identifiers=mention.names)])
        draft.add_vocabulary(
            vocabulary=CommandVocabulary(
                location_identifiers=frozenset({room.identifier})
            )
        )


@dataclass(frozen=True, kw_only=True)
class OperatorMeaning(Meaning):
    """
    The part names where the person who speaks the command waits.
    """

    location: LocationSlot
    """
    The slot that names the location.
    """

    def bind(self, *, binder: CommandBinder, draft: CommandDraft) -> bool:
        operator = binder.state.people_by_name[PersonName.OPERATOR]
        location = binder.spoken_locations_by_identifier.get(
            operator.location_identifier
        )
        if location is None or not location.fits(slot=self.location):
            return False
        binder.fill_location_slot(
            reference=draft.reference_slot(slot=self.location), location=location
        )
        return True


@dataclass(frozen=True, kw_only=True)
class CountObjectsMeaning(Meaning):
    """
    The robot counts objects at a location.
    """

    object_words: ObjectWordsSlot
    """
    The slot that names the objects.
    """

    location: LocationSlot
    """
    The slot that names where the robot counts.
    """

    def bind(self, *, binder: CommandBinder, draft: CommandDraft) -> bool:
        mention = binder.choose_object_mention(
            reference=draft.reference_slot(slot=self.location),
            words_slot=self.object_words,
            on_floor=False,
        )
        if mention is None:
            return False
        draft.slot_values[self.object_words] = mention.slot_text
        draft.result_texts = frozenset({str(len(mention.found_objects))})
        draft.add_vocabulary(
            vocabulary=CommandVocabulary(
                location_identifiers=frozenset({mention.location.identifier}),
                object_counts=frozenset(
                    {
                        CountRequest(
                            location_identifier=mention.location.identifier,
                            words=mention.words,
                        )
                    }
                ),
            )
        )
        return True


@dataclass(frozen=True, kw_only=True)
class CountPeopleMeaning(Meaning):
    """
    The robot counts people in a room.
    """

    person_words: PersonWordsSlot
    """
    The slot that describes the people.
    """

    location: LocationSlot
    """
    The slot that names where the robot counts.
    """

    def bind(self, *, binder: CommandBinder, draft: CommandDraft) -> bool:
        mention = binder.choose_person_mention(
            reference=draft.reference_slot(slot=self.location),
            words_slot=self.person_words,
            walks=False,
            placeholder_name=binder.placeholder_name_prefix,
        )
        if mention is None:
            return False
        draft.slot_values[self.person_words] = mention.slot_text
        draft.result_texts = frozenset({str(len(mention.found_people))})
        draft.add_vocabulary(
            vocabulary=CommandVocabulary(
                location_identifiers=frozenset({mention.location.identifier}),
                people_counts=frozenset(
                    {
                        CountRequest(
                            location_identifier=mention.location.identifier,
                            words=mention.words,
                        )
                    }
                ),
            )
        )
        return True


@dataclass(frozen=True, kw_only=True)
class CompareObjectsMeaning(Meaning):
    """
    The robot finds the object at a location that has the most or the least of a
    property, whose type is the result.
    """

    object_words: ObjectWordsSlot
    """
    The slot that names the objects.
    """

    location: LocationSlot
    """
    The slot that names where the robot compares.
    """

    def bind(self, *, binder: CommandBinder, draft: CommandDraft) -> bool:
        mention = binder.choose_object_mention(
            reference=draft.reference_slot(slot=self.location),
            words_slot=self.object_words,
            on_floor=False,
        )
        if mention is None:
            return False
        draft.slot_values[self.object_words] = mention.slot_text
        superlative = binder.random_number_generator.choice(list(ObjectSuperlative))
        draft.slot_values[MeaningSlot.SUPERLATIVE] = superlative
        draft.result_texts = frozenset(item.label for item in mention.found_objects)
        draft.add_vocabulary(
            vocabulary=CommandVocabulary(
                location_identifiers=frozenset({mention.location.identifier}),
                object_comparisons=frozenset(
                    {
                        ComparisonRequest(
                            location_identifier=mention.location.identifier,
                            words=mention.words,
                            superlative=superlative,
                        )
                    }
                ),
            )
        )
        return True


@dataclass(frozen=True, kw_only=True)
class FindOutMeaning(Meaning):
    """
    The robot finds out a feature of the people the part before named.
    """

    def bind(self, *, binder: CommandBinder, draft: CommandDraft) -> bool:
        people = draft.person_focus.found_people
        features = [
            feature
            for feature in binder.catalog.person_information
            if all(person.describe_feature(feature=feature) for person in people)
        ]
        if not features:
            return False
        feature = binder.random_number_generator.choice(features)
        draft.slot_values[MeaningSlot.FEATURE] = feature
        draft.stages[-1].append(
            FeatureFoundOutGoal(person_names=draft.person_focus.names, feature=feature)
        )
        draft.result_texts = frozenset(
            person.describe_feature(feature=feature) for person in people
        )
        draft.add_vocabulary(
            vocabulary=CommandVocabulary(features=frozenset({feature}))
        )
        return True


@dataclass(frozen=True, kw_only=True)
class TellMeaning(Meaning):
    """
    The robot says something to a listener.
    """

    text: SpokenWords
    """
    What the robot says.
    """

    listener: Addressee
    """
    Whom the robot says it to.
    """

    def bind(self, *, binder: CommandBinder, draft: CommandDraft) -> bool:
        texts = self.spoken_texts(binder=binder, draft=draft)
        draft.stages[-1].append(
            SpeechDeliveredGoal(
                texts=texts,
                listener_names=draft.addressee_names(addressee=self.listener),
            )
        )
        draft.add_vocabulary(
            vocabulary=CommandVocabulary(
                texts=frozenset() if self.text is SpokenWords.RESULT else texts
            )
        )
        return True

    def spoken_texts(
        self, *, binder: CommandBinder, draft: CommandDraft
    ) -> frozenset[str]:
        """
        :param binder: The world and the choices.
        :param draft: The command so far.
        :return: The texts that count as said, which for a topic fill its slot.
        """
        if self.text is SpokenWords.GREETING:
            return frozenset({SayToken.GREETING})
        if self.text is SpokenWords.RESULT:
            return draft.result_texts | {SayToken.RESULT}
        topic = binder.random_number_generator.choice(list(binder.catalog.talk))
        draft.slot_values[MeaningSlot.TALK] = topic
        return frozenset({binder.catalog.talk[topic]})


@dataclass(frozen=True, kw_only=True)
class DeliverMeaning(Meaning):
    """
    The robot hands the objects an earlier part named to a person.
    """

    recipient: Addressee
    """
    Whom the robot hands them to.
    """

    def bind(self, *, binder: CommandBinder, draft: CommandDraft) -> bool:
        draft.stages[-1].append(
            ObjectDeliveredGoal(
                object_identifiers=draft.focus_object_identifiers,
                person_names=draft.addressee_names(addressee=self.recipient),
            )
        )
        return True


@dataclass(frozen=True, kw_only=True)
class PlaceMeaning(Meaning):
    """
    The robot puts the objects an earlier part named on other furniture.
    """

    location: LocationSlot
    """
    The slot that names the furniture.
    """

    def bind(self, *, binder: CommandBinder, draft: CommandDraft) -> bool:
        objects = draft.focus_object_identifiers
        location = binder.choose_location(
            reference=draft.reference_slot(slot=self.location),
            excluded_identifiers=frozenset(
                binder.state.object_places[identifier].location_identifier
                for identifier in objects
            ),
        )
        if location is None:
            return False
        draft.stages[-1].append(
            ObjectPlacedGoal(
                object_identifiers=objects,
                place_identifiers=frozenset({location.identifier}),
            )
        )
        draft.add_vocabulary(
            vocabulary=CommandVocabulary(
                location_identifiers=frozenset({location.identifier})
            )
        )
        return True


@dataclass(frozen=True, kw_only=True)
class ThrowAwayMeaning(Meaning):
    """
    The robot puts the objects an earlier part named into any trash can.
    """

    def bind(self, *, binder: CommandBinder, draft: CommandDraft) -> bool:
        trash_cans = frozenset(
            place.identifier
            for place in binder.world_graph.places
            if PlaceCapability.TRASH_RECEPTACLE in place.capabilities
        )
        objects = draft.focus_object_identifiers
        if not trash_cans or any(
            binder.state.object_places[identifier].location_identifier in trash_cans
            for identifier in objects
        ):
            return False
        draft.stages[-1].append(
            ObjectPlacedGoal(
                object_identifiers=objects,
                place_identifiers=trash_cans,
            )
        )
        draft.add_vocabulary(
            vocabulary=CommandVocabulary(location_identifiers=trash_cans)
        )
        return True


@dataclass(frozen=True, kw_only=True)
class EscortMeaning(Meaning):
    """
    The robot follows or guides the people an earlier part named.
    """

    action: PlanAction
    """
    Whether the robot follows or guides.
    """

    destination: LocationSlot | None = None
    """
    The slot that names where the escort ends, in another room than it starts, or none
    if it may end anywhere.
    """

    def bind(self, *, binder: CommandBinder, draft: CommandDraft) -> bool:
        mention = draft.person_focus
        destination = None
        if self.destination is not None:
            destination = binder.choose_location(
                reference=draft.reference_slot(slot=self.destination),
                excluded_identifiers=frozenset({mention.location.room_identifier}),
            )
            if destination is None:
                return False
            draft.add_vocabulary(
                vocabulary=CommandVocabulary(
                    location_identifiers=frozenset({destination.identifier})
                )
            )
        draft.stages[-1].append(
            PersonEscortedGoal(
                person_names=mention.names,
                action=self.action,
                destination_identifiers=(
                    None if destination is None else frozenset({destination.identifier})
                ),
            )
        )
        return True


# %% catalog
@dataclass(frozen=True, kw_only=True)
class CommandTemplate:
    """
    One template or follow-up of the official generator.
    """

    text: str
    """
    The wording, with its slots in braces.
    """

    meanings: tuple[Meaning, ...]
    """
    What the part asks for, in order.
    """

    @classproperty
    def slot_pattern(cls) -> re.Pattern[str]:
        """
        A slot of a template text, with the key of a follow-up slot as second group.
        """
        return re.compile(r"\{(\w+)(?::(\w+))?\}")

    @classproperty
    def article_pattern(cls) -> re.Pattern[str]:
        """
        An article slot and the word after it as first group.
        """
        return re.compile(rf"\{{{TemplateSlot.ARTICLE}\}} (\S+)")

    @cached_property
    def followup_key(self) -> str | None:
        """
        The key of the follow-ups that complete the text, or none if it is complete.
        """
        return next(
            (
                match[2]
                for match in self.slot_pattern.finditer(self.text)
                if match[1] == TemplateSlot.FOLLOWUP
            ),
            None,
        )

    @classmethod
    def from_json(cls, *, data: dict[str, Any]) -> CommandTemplate:
        """
        :param data: One template of the command file.
        :return: The template.
        """
        return cls(
            text=data[CommandResourceKey.TEXT],
            meanings=tuple(
                Meaning.from_json(data=meaning)
                for meaning in data[CommandResourceKey.MEANINGS]
            ),
        )


@dataclass(frozen=True, kw_only=True)
class CommandCatalog:
    """
    All templates, follow-ups and word lists of the official commands.
    """

    words: dict[str, tuple[str, ...]]
    """
    The words of each slot that any of them fills, such as the verbs of ``goVerb``.
    """

    talk: dict[str, SayToken]
    """
    What the robot says for each topic of the slot ``{talk}``.
    """

    person_information: tuple[PersonFeature, ...]
    """
    The features of a person a command asks for.
    """

    templates: dict[str, CommandTemplate]
    """
    The GPSR templates a command starts with, by their official names.
    """

    followups: dict[str, CommandTemplate]
    """
    The follow-ups, by their official names.
    """

    followup_choices: dict[str, tuple[str, ...]]
    """
    The names of the follow-ups or templates that complete each follow-up slot.
    """

    egpsr_templates: dict[str, CommandTemplate]
    """
    The EGPSR families a command starts with, by name.
    """

    @classmethod
    def from_json(cls, *, data: dict[str, Any]) -> CommandCatalog:
        """
        :param data: The content of the command file.
        :return: The catalog.
        """
        read_templates = lambda key: {
            name: CommandTemplate.from_json(data=template)
            for name, template in data[key].items()
        }
        return cls(
            words={
                slot: tuple(words)
                for slot, words in data[CommandResourceKey.WORDS].items()
            },
            talk={
                topic: SayToken(token)
                for topic, token in data[CommandResourceKey.TALK].items()
            },
            person_information=tuple(
                PersonFeature(feature)
                for feature in data[CommandResourceKey.PERSON_INFORMATION]
            ),
            templates=read_templates(CommandResourceKey.TEMPLATES),
            followups=read_templates(CommandResourceKey.FOLLOWUPS),
            followup_choices={
                key: tuple(names)
                for key, names in data[CommandResourceKey.FOLLOWUP_CHOICES].items()
            },
            egpsr_templates=read_templates(CommandResourceKey.EGPSR_TEMPLATES),
        )

    @classmethod
    def from_resource(cls) -> CommandCatalog:
        """
        :return: The catalog of the command file of this package.
        """
        return cls.from_json(
            data=yaml.safe_load(CommandResourcePath.COMMANDS.read_text())
        )

    @cached_property
    def templates_by_name(self) -> dict[str, CommandTemplate]:
        """
        Every template, follow-up and family, by name.
        """
        return {**self.templates, **self.followups, **self.egpsr_templates}

    def complete_paths(
        self, *, template: CommandTemplate
    ) -> tuple[tuple[str, ...], ...]:
        """
        :param template: A template or follow-up.
        :return: Every sequence of follow-up names that completes its text.
        """
        if template.followup_key is None:
            return ((),)
        return tuple(
            (name, *rest)
            for name in self.followup_choices[template.followup_key]
            for rest in self.complete_paths(template=self.templates_by_name[name])
        )

    def expand_paths(
        self, *, templates: dict[str, CommandTemplate]
    ) -> tuple[tuple[str, ...], ...]:
        """
        :param templates: Templates a command starts with.
        :return: Every complete path of names that starts with one of them.
        """
        return tuple(
            (name, *rest)
            for name, template in templates.items()
            for rest in self.complete_paths(template=template)
        )

    @cached_property
    def gpsr_paths(self) -> tuple[tuple[str, ...], ...]:
        """
        Every complete path of the GPSR templates.
        """
        return self.expand_paths(templates=self.templates)

    @cached_property
    def egpsr_paths(self) -> tuple[tuple[str, ...], ...]:
        """
        Every complete path of the EGPSR families.
        """
        return self.expand_paths(templates=self.egpsr_templates)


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

    placeholder_name_prefix: str = "assumed person"
    """
    The start of the name of a person a planner assumes from a description.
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
    def spoken_locations(self) -> tuple[SpokenLocation, ...]:
        """
        The rooms whose kind and the furniture whose type no other has, which a sentence
        can name without being ambiguous.
        """
        furniture = [
            place
            for place in self.world_graph.places
            if PlaceCapability.FLOOR not in place.capabilities
        ]
        room_kinds = [room.kind for room in self.world_graph.rooms]
        labels = [place.label for place in furniture]
        return (
            *(
                SpokenLocation(
                    identifier=room.identifier,
                    words=room.kind,
                    room_identifier=room.identifier,
                    has_open_surface=False,
                )
                for room in self.world_graph.rooms
                if room_kinds.count(room.kind) == 1
            ),
            *(
                SpokenLocation(
                    identifier=place.identifier,
                    words=place.label,
                    room_identifier=place.room_identifier,
                    has_open_surface=place.has_open_surface,
                )
                for place in furniture
                if labels.count(place.label) == 1
            ),
        )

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
        )

    # %% choosing
    def seen_from(self, *, location_identifier: str) -> SymbolicState:
        """
        :param location_identifier: A room or place.
        :return: The truth with the robot there.
        """
        return replace(self.state, robot_location=location_identifier)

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
        return self.random_number_generator.choice(self.catalog.words[slot])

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
            for location in self.spoken_locations
            if reference.accepts(location=location)
            for search_location in self.search_locations(
                location=location, on_floor=on_floor
            )
            for item in self.engine.perceive_objects(
                state=self.seen_from(location_identifier=search_location),
                words=ObjectWord.OBJECT,
            )
            for option in self.object_words(item=item, words_slot=words_slot)
        ]
        if not candidates:
            return None
        location, search_location, option = self.random_number_generator.choice(
            candidates
        )
        self.fill_location_slot(reference=reference, location=location)
        return ObjectMention(
            location=location,
            slot_text=option.slot_text,
            search_location_identifier=search_location,
            words=option.words,
            found_objects=self.engine.perceive_objects(
                state=self.seen_from(location_identifier=search_location),
                words=option.words,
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
        if slot in slot_values:
            return slot_values[slot]
        return self.words_of_slot(slot=slot)
