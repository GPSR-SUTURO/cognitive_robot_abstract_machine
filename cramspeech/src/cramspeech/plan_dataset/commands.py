"""
The commands of the official GPSR and EGPSR command generator, and the binder that
writes one of their template paths as a sentence about a world together with the goal
of that sentence.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum
from functools import cached_property
from pathlib import Path
from types import NoneType

import yaml
from krrood.code_generation.naming import to_snake_case
from krrood.patterns.caching import memoize
from krrood.patterns.classproperty import classproperty
from krrood.patterns.path_enumeration import PathEnumeration
from krrood.utils import recursive_subclasses
from typing_extensions import (
    TYPE_CHECKING,
    Any,
    get_args,
    get_type_hints,
)

from cramspeech.plan_dataset.planner import (
    CommandGoal,
    CommandVocabulary,
    ComparisonRequest,
    ContainerStateGoal,
    CountRequest,
    EntityFoundGoal,
    FeatureFoundOutGoal,
    GoalAtom,
    ObjectDeliveredGoal,
    ObjectPlacedGoal,
    PersonEscortedGoal,
    QuestionAnsweredGoal,
    RobotAtGoal,
    SpeechDeliveredGoal,
)
from cramspeech.plan_dataset.simulation import (
    PersonState,
)
from cramspeech.planning_core.plan_language import (
    ObjectSuperlative,
    PersonFeature,
    PersonName,
    PlanAction,
    SayToken,
)
from cramspeech.planning_core.world import (
    HouseholdItemNode,
    ObjectNode,
    PlaceCapability,
)

if TYPE_CHECKING:
    from cramspeech.plan_dataset.command_binder import CommandBinder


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

    EVERYDAY_WORDS = "everyday_words"
    """
    Further words of some slots, which every style but the official one adds.
    """

    TALK = "talk"
    """
    What the robot says for each topic.
    """

    EVERYDAY_TALK = "everyday_talk"
    """
    Further topics, which every style but the official one adds.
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

    NAVIGATION_TEMPLATES = "navigation_templates"
    """
    The commands that only send the robot somewhere.
    """

    HOUSEHOLD_TEMPLATES = "household_templates"
    """
    The household commands, which the official generator does not know.
    """

    POLITE_REQUESTS = "polite_requests"
    """
    The patterns that turn a command into a polite request.
    """

    OFFICIAL_CONNECTOR = "official_connector"
    """
    What joins two commands in the official style.
    """

    CONNECTORS = "connectors"
    """
    What may join two commands inside one sentence.
    """

    SENTENCE_CONNECTORS = "sentence_connectors"
    """
    What may join two commands by ending the sentence of the first.
    """

    HESITATIONS = "hesitations"
    """
    The fillers a speaker says before a word of the sentence.
    """

    OPENERS = "openers"
    """
    The fillers a speaker says before the sentence.
    """

    STANDS_ALONE = "stands_alone"
    """
    Whether a template is a whole instruction that no other command joins.
    """

    TEXT = "text"
    """
    The wording of a template.
    """

    MEANINGS = "meanings"
    """
    What a template asks for.
    """

    MEANING_KIND = "kind"
    """
    Which :class:`Meaning` subclass a meaning of a template is.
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

    OBJECT_ARTICLE = "objArt"
    """
    The article of the object after it that the robot has to fetch, which everyday
    speech calls *the* apple as well as *an* apple.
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

    CONTAINER = "container"
    """
    A piece of furniture that opens.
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

    @property
    def takes_only_containers(self) -> bool:
        """
        Whether the slot names only furniture that opens.
        """
        return self is LocationSlot.CONTAINER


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

    is_openable: bool = False
    """
    Whether it is furniture that opens.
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
        if slot.takes_only_containers:
            return self.is_openable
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

    accepts_containers: bool = False
    """
    Whether a slot of furniture may also name furniture that opens, since the robot
    takes objects out of it or puts them into it.
    """

    def accepts(self, *, location: SpokenLocation) -> bool:
        """
        :param location: A location a sentence can name.
        :return: Whether the slot may name it.
        """
        fits = location.fits(slot=self.slot) or (
            self.accepts_containers and location.is_openable and self.slot.takes_places
        )
        return fits and not (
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

    is_inside_furniture: bool = False
    """
    Whether the objects lie inside the furniture that opens, so that the robot opens it
    to find them.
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


class Placeholder(StrEnum):
    """
    The start of the name of what a planner assumes from a sentence.
    """

    PERSON = "assumed person"
    """
    A person the sentence describes.
    """

    OBJECT = "assumed object"
    """
    An object the sentence names that the map does not show.
    """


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

    assumed_objects: list[ObjectNode] = field(default_factory=list)
    """
    The objects the sentence names that the map does not show where it names them.
    """

    refusal: SayToken | None = None
    """
    What the robot says instead of doing what the sentence asks, or none if it can do
    it.
    """

    named_location_identifiers: set[str] = field(default_factory=set)
    """
    The locations the slots of the command named so far.
    """

    pending_location: SlotReference | None = None
    """
    The location slot that the next object or person fills.
    """

    focus_object_identifiers: frozenset[str] = frozenset()
    """
    The real and the assumed objects the latest part that named objects named.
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

    def reference_slot(
        self, *, slot: LocationSlot, accepts_containers: bool = False
    ) -> SlotReference:
        """
        :param slot: A location slot of the part that is being bound.
        :param accepts_containers: Whether a slot of furniture may also name furniture
            that opens.
        :return: The slot to fill, which for :attr:`LocationSlot.HERE` is the pending
            one of an earlier part.
        """
        if slot is LocationSlot.HERE:
            return self.pending_location
        return SlotReference(
            slot_values=self.slot_values,
            slot=slot,
            named_identifiers=self.named_location_identifiers,
            accepts_containers=accepts_containers,
        )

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

    @property
    def needs_world_query(self) -> bool:
        """
        Whether the sentence names a place, an object or a person that a planner has to
        look up.
        """
        return bool(
            self.vocabulary.location_identifiers
            or self.vocabulary.object_names
            or self.vocabulary.person_names
        )

    def to_command_goal(self) -> CommandGoal:
        """
        :return: The goal of the command, which for a refusal is to say so to the
            operator.
        """
        if self.refusal is not None:
            return CommandGoal(
                stages=(
                    (
                        SpeechDeliveredGoal(
                            texts=frozenset({self.refusal}),
                            listener_names=self.addressee_names(
                                addressee=Addressee.OPERATOR
                            ),
                        ),
                    ),
                ),
                vocabulary=CommandVocabulary(texts=frozenset({self.refusal})),
            )
        return CommandGoal(
            stages=tuple(tuple(stage) for stage in self.stages),
            assumed_objects=tuple(self.assumed_objects),
            assumed_people=tuple(self.assumed_people),
            vocabulary=self.vocabulary,
        )


# %% meanings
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
    @memoize
    def classes_by_kind(cls) -> dict[str, type[Meaning]]:
        """
        Every meaning class by the kind the command file names it with: its class name
        without ``Meaning``, in snake case.
        """
        return {
            to_snake_case(meaning_class.__name__.removesuffix("Meaning")): meaning_class
            for meaning_class in recursive_subclasses(Meaning)
        }

    @classmethod
    def from_json(cls, *, data: dict[str, Any]) -> Meaning:
        """
        :param data: One meaning of the command file, whose other keys are the fields
            of the meaning.
        :return: The meaning.
        """
        meaning_class = cls.classes_by_kind[data[CommandResourceKey.MEANING_KIND]]
        field_types = get_type_hints(meaning_class)
        return meaning_class(
            **{
                key: next(
                    (
                        value_type
                        for value_type in get_args(field_types[key])
                        if value_type is not NoneType
                    ),
                    field_types[key],
                )(value)
                for key, value in data.items()
                if key != CommandResourceKey.MEANING_KIND
            }
        )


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
class ArriveMeaning(Meaning):
    """
    The robot goes to a location where it does not stand yet and has nothing else to do
    there.
    """

    location: LocationSlot
    """
    The slot that names the location.
    """

    def bind(self, *, binder: CommandBinder, draft: CommandDraft) -> bool:
        location = binder.choose_location(
            reference=draft.reference_slot(slot=self.location),
            excluded_identifiers=frozenset(),
        )
        if location is None or location.identifier == binder.state.robot_location:
            return False
        target_identifiers = frozenset({location.identifier})
        draft.stages[-1].append(RobotAtGoal(target_identifiers=target_identifiers))
        draft.add_vocabulary(
            vocabulary=CommandVocabulary(location_identifiers=target_identifiers)
        )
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
            reference=draft.reference_slot(slot=self.location, accepts_containers=True),
            words_slot=self.object_words,
            on_floor=self.on_floor,
        )
        if mention is None:
            return False
        draft.slot_values[self.object_words] = mention.slot_text
        mapped_objects = binder.mapped_objects_in_sight(mention=mention)
        assumed_objects = (
            ()
            if mapped_objects
            else (
                binder.assume_object(
                    words=mention.words,
                    place_identifier=mention.search_location_identifier,
                    is_enclosed=mention.is_inside_furniture,
                ),
            )
        )
        draft.assumed_objects.extend(assumed_objects)
        draft.focus_object_identifiers = frozenset(
            item.identifier
            for item in (*mention.found_objects, *mapped_objects, *assumed_objects)
        )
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
            placeholder_name=binder.next_placeholder_name(prefix=Placeholder.PERSON),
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
            placeholder_name=binder.next_placeholder_name(prefix=Placeholder.PERSON),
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
        topic = binder.random_number_generator.choice(list(binder.talk_topics))
        draft.slot_values[MeaningSlot.TALK] = topic
        return frozenset({binder.talk_topics[topic]})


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
        if not binder.can_move_objects(
            object_identifiers=draft.focus_object_identifiers
        ):
            return False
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
        if not binder.can_move_objects(object_identifiers=objects):
            return False
        location = binder.choose_location(
            reference=draft.reference_slot(
                slot=self.location,
                accepts_containers=binder.state.held_object_identifier is None,
            ),
            excluded_identifiers=binder.places_of(object_identifiers=objects),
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
        if (
            not trash_cans
            or not binder.can_move_objects(object_identifiers=objects)
            or not trash_cans.isdisjoint(binder.places_of(object_identifiers=objects))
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


@dataclass(frozen=True, kw_only=True)
class UnlocatedObjectMeaning(Meaning):
    """
    The part names an object without saying where it is, which the robot looks for where
    the map shows objects of that name, or else in the room that fits it best.
    """

    object_words: ObjectWordsSlot
    """
    The slot that names the object.
    """

    def bind(self, *, binder: CommandBinder, draft: CommandDraft) -> bool:
        option = binder.choose_unlocated_words(words_slot=self.object_words)
        if option is None:
            return False
        draft.slot_values[self.object_words] = option.slot_text
        visible_objects = binder.named_objects(
            words=option.words, places=binder.state.object_places
        )
        mapped_objects = binder.named_objects(
            words=option.words, places=binder.state.believed_object_places
        )
        assumed_objects = ()
        if mapped_objects:
            location_identifiers = frozenset(
                binder.state.believed_object_places[item.identifier].location_identifier
                for item in mapped_objects
            )
        elif not visible_objects:
            draft.refusal = SayToken.NOT_FOUND
            location_identifiers = frozenset()
        else:
            room_identifier = binder.plausible_room_identifier(
                visible_objects=visible_objects
            )
            if room_identifier is None:
                return False
            assumed_objects = (
                binder.assume_object(
                    words=option.words, place_identifier=room_identifier
                ),
            )
            location_identifiers = frozenset({room_identifier})
        draft.assumed_objects.extend(assumed_objects)
        draft.focus_object_identifiers = frozenset(
            item.identifier
            for item in (*visible_objects, *mapped_objects, *assumed_objects)
        )
        draft.add_vocabulary(
            vocabulary=CommandVocabulary(
                location_identifiers=location_identifiers,
                object_names=frozenset({option.words}),
            )
        )
        return True


@dataclass(frozen=True, kw_only=True)
class HeldObjectMeaning(Meaning):
    """
    The part names the object the robot holds.
    """

    object_words: ObjectWordsSlot
    """
    The slot that names the object.
    """

    def bind(self, *, binder: CommandBinder, draft: CommandDraft) -> bool:
        held_identifier = binder.state.held_object_identifier
        if held_identifier is None:
            return False
        options = binder.object_words(
            item=binder.engine.items_by_identifier[held_identifier],
            words_slot=self.object_words,
        )
        if not options:
            return False
        option = binder.random_number_generator.choice(options)
        draft.slot_values[self.object_words] = option.slot_text
        draft.focus_object_identifiers = frozenset({held_identifier})
        draft.add_vocabulary(
            vocabulary=CommandVocabulary(object_names=frozenset({option.words}))
        )
        return True


@dataclass(frozen=True, kw_only=True)
class ContainerMeaning(Meaning):
    """
    The robot opens or closes a piece of furniture that opens.
    """

    location: LocationSlot
    """
    The slot that names the container.
    """

    is_open: bool
    """
    Whether the container has to stand open or closed.
    """

    def bind(self, *, binder: CommandBinder, draft: CommandDraft) -> bool:
        if self.is_open and binder.state.held_object_identifier is not None:
            return False
        containers = frozenset(
            location.identifier
            for location in binder.spoken_locations
            if location.is_openable
        )
        location = binder.choose_location(
            reference=draft.reference_slot(slot=self.location),
            excluded_identifiers=(
                containers & binder.state.open_containers
                if self.is_open
                else containers - binder.state.open_containers
            ),
        )
        if location is None:
            return False
        draft.stages[-1].append(
            ContainerStateGoal(
                container_identifier=location.identifier, is_open=self.is_open
            )
        )
        draft.add_vocabulary(
            vocabulary=CommandVocabulary(
                location_identifiers=frozenset({location.identifier})
            )
        )
        return True


@dataclass(frozen=True, kw_only=True)
class AnswerMeaning(Meaning):
    """
    The robot answers the question of a person.
    """

    listener: Addressee
    """
    Whose question the robot answers.
    """

    def bind(self, *, binder: CommandBinder, draft: CommandDraft) -> bool:
        draft.stages[-1].append(
            QuestionAnsweredGoal(
                person_names=draft.addressee_names(addressee=self.listener)
            )
        )
        return True


@dataclass(frozen=True, kw_only=True)
class RefusalMeaning(Meaning):
    """
    The part asks for something the robot cannot do, so it says so.
    """

    location: LocationSlot
    """
    The slot that names the furniture the request is about.
    """

    def bind(self, *, binder: CommandBinder, draft: CommandDraft) -> bool:
        location = binder.choose_location(
            reference=draft.reference_slot(slot=self.location),
            excluded_identifiers=frozenset(),
        )
        if location is None:
            return False
        draft.refusal = SayToken.CANNOT_DO
        draft.add_vocabulary(
            vocabulary=CommandVocabulary(
                location_identifiers=frozenset({location.identifier})
            )
        )
        return True


# %% catalog
class CommandFamily(StrEnum):
    """
    The groups of commands the catalog holds, each drawn in a share of its own.
    """

    GPSR = "gpsr"
    """
    The commands of the official GPSR generator.
    """

    EGPSR = "egpsr"
    """
    The EGPSR families: a person who waits with a request, and trash on the floor.
    """

    NAVIGATION = "navigation"
    """
    The commands that only send the robot somewhere.
    """

    HOUSEHOLD = "household"
    """
    The household commands, which the official generator does not know.
    """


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

    stands_alone: bool = False
    """
    Whether the text is a whole instruction, which no other command joins and no polite
    request wraps.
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
            stands_alone=data.get(CommandResourceKey.STANDS_ALONE, False),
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

    everyday_words: dict[str, tuple[str, ...]]
    """
    Further words of some slots, which every style but the official one adds to
    :attr:`words`.
    """

    talk: dict[str, SayToken]
    """
    What the robot says for each topic of the slot ``{talk}``.
    """

    everyday_talk: dict[str, SayToken]
    """
    Further topics of the slot ``{talk}``, which every style but the official one adds
    to :attr:`talk`.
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

    navigation_templates: dict[str, CommandTemplate]
    """
    The commands that only send the robot somewhere, by name.
    """

    household_templates: dict[str, CommandTemplate]
    """
    The household commands, by name, which the official generator does not know.
    """

    polite_requests: tuple[str, ...]
    """
    The patterns that turn a command into a polite request, with the command as
    ``{command}``.
    """

    official_connector: str
    """
    What joins two commands in the official style.
    """

    connectors: tuple[str, ...]
    """
    What may join two commands inside one sentence in the other styles.
    """

    sentence_connectors: tuple[str, ...]
    """
    What may join two commands in the other styles by ending the sentence of the first,
    where no polite request wraps them.
    """

    hesitations: tuple[str, ...]
    """
    The fillers of speech that may come before a word of a transcribed sentence.
    """

    openers: tuple[str, ...]
    """
    The fillers of speech that may start a transcribed sentence.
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
            everyday_words={
                slot: tuple(words)
                for slot, words in data[CommandResourceKey.EVERYDAY_WORDS].items()
            },
            talk={
                topic: SayToken(token)
                for topic, token in data[CommandResourceKey.TALK].items()
            },
            everyday_talk={
                topic: SayToken(token)
                for topic, token in data[CommandResourceKey.EVERYDAY_TALK].items()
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
            navigation_templates=read_templates(
                CommandResourceKey.NAVIGATION_TEMPLATES
            ),
            household_templates=read_templates(CommandResourceKey.HOUSEHOLD_TEMPLATES),
            polite_requests=tuple(data[CommandResourceKey.POLITE_REQUESTS]),
            official_connector=data[CommandResourceKey.OFFICIAL_CONNECTOR],
            connectors=tuple(data[CommandResourceKey.CONNECTORS]),
            sentence_connectors=tuple(data[CommandResourceKey.SENTENCE_CONNECTORS]),
            hesitations=tuple(data[CommandResourceKey.HESITATIONS]),
            openers=tuple(data[CommandResourceKey.OPENERS]),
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
        return {
            **self.templates,
            **self.followups,
            **self.egpsr_templates,
            **self.navigation_templates,
            **self.household_templates,
        }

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

    @cached_property
    def navigation_paths(self) -> tuple[tuple[str, ...], ...]:
        """
        Every complete path of the commands that only send the robot somewhere.
        """
        return self.expand_paths(templates=self.navigation_templates)

    @cached_property
    def household_paths(self) -> tuple[tuple[str, ...], ...]:
        """
        Every complete path of the household commands.
        """
        return self.expand_paths(templates=self.household_templates)

    @cached_property
    def paths_by_family(self) -> dict[CommandFamily, tuple[tuple[str, ...], ...]]:
        """
        Every complete path, by the family of its first template.
        """
        return {
            CommandFamily.GPSR: self.gpsr_paths,
            CommandFamily.EGPSR: self.egpsr_paths,
            CommandFamily.NAVIGATION: self.navigation_paths,
            CommandFamily.HOUSEHOLD: self.household_paths,
        }

    @cached_property
    def family_by_path(self) -> dict[tuple[str, ...], CommandFamily]:
        """
        The family of every complete path.
        """
        return {
            path: family
            for family, paths in self.paths_by_family.items()
            for path in paths
        }
