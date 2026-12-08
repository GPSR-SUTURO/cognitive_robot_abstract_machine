"""
The plan language of the dataset: one Python call per line, with double-quoted keyword
arguments, and a blank line between the commands of one instruction.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import Field, MISSING, asdict, dataclass, fields
from enum import StrEnum

from krrood.patterns.caching import memoize
from krrood.patterns.classproperty import classproperty
from krrood.utils import recursive_subclasses
from typing_extensions import Any, Self

from cramspeech.plan_dataset.exceptions import (
    MalformedPlanStatement,
    PlanLanguageError,
    UnknownPlanStep,
)


# %% vocabulary
class PlanAction(StrEnum):
    """
    The names of the actions a plan calls.
    """

    NAVIGATE = "navigate"
    """
    Drive to a location or to a person.
    """

    OPEN = "open"
    """
    Open a closed container.
    """

    CLOSE = "close"
    """
    Close an open container.
    """

    FIND = "find"
    """
    Look for a matching object or person at the current location.
    """

    PICK_UP = "pick_up"
    """
    Take an object into the hand.
    """

    PLACE = "place"
    """
    Set the held object down on or in a location.
    """

    GIVE = "give"
    """
    Hand the held object to a person.
    """

    COUNT = "count"
    """
    Count matching objects or people at the current location.
    """

    FIND_OUT = "find_out"
    """
    Observe or ask a feature of a person at the current location.
    """

    SAY = "say"
    """
    Speak text or a runtime speech token aloud.
    """

    ANSWER_QUESTION = "answer_question"
    """
    Listen to a question of a person and answer it.
    """

    FOLLOW = "follow"
    """
    Walk behind a person.
    """

    GUIDE = "guide"
    """
    Escort a person to a destination location.
    """


class PlanFieldName(StrEnum):
    """
    The Python dataclass field names used across :class:`PlanStep` subclasses.
    """

    LOCATION_NAME = "location_name"
    """
    The field holding a location identifier or phrase.
    """

    PERSON_NAME = "person_name"
    """
    The field holding a person name or role.
    """

    PERSON_DESCRIPTOR = "person_descriptor"
    """
    The field holding a spoken person description.
    """

    OBJECT_NAME = "object_name"
    """
    The field holding an object identifier or spoken phrase.
    """

    SUPERLATIVE = "superlative"
    """
    The field holding an object comparison attribute.
    """

    FEATURE = "feature"
    """
    The field holding a requested person feature.
    """

    TEXT = "text"
    """
    The field holding spoken text or a speech token.
    """

    DESTINATION = "destination"
    """
    The field holding an escort target location.
    """


class PlanKeyword(StrEnum):
    """
    The keyword arguments of a plan call.
    """

    LOCATION = "location"
    """
    The room or place a step acts on.
    """

    PERSON = "person"
    """
    The person or spoken person description a step acts on.
    """

    OBJECT = "object"
    """
    The object a step acts on.
    """

    SUPERLATIVE = "superlative"
    """
    The comparison attribute selecting one matching object.
    """

    FEATURE = "feature"
    """
    The person attribute to find out.
    """

    TEXT = "text"
    """
    The text or token to say aloud.
    """

    DESTINATION = "destination"
    """
    The target location for following or guiding a person.
    """


class ObjectSuperlative(StrEnum):
    """
    The comparison attributes supported by object search.
    """

    BIGGEST = "biggest"
    """
    Select the largest matching object.
    """

    LARGEST = "largest"
    """
    Select the largest matching object.
    """

    SMALLEST = "smallest"
    """
    Select the smallest matching object.
    """

    HEAVIEST = "heaviest"
    """
    Select the heaviest matching object.
    """

    LIGHTEST = "lightest"
    """
    Select the lightest matching object.
    """

    THINNEST = "thinnest"
    """
    Select the thinnest matching object.
    """


class PersonFeature(StrEnum):
    """
    The person attributes that :class:`FindOutStep` can inspect or ask.
    """

    NAME = "name"
    """
    The person's name.
    """

    POSE = "pose"
    """
    The person's posture.
    """

    GESTURE = "gesture"
    """
    The person's gesture.
    """

    CLOTHING = "clothing"
    """
    The person's clothing description.
    """


class SayToken(StrEnum):
    """
    The special tokens resolved by the runtime when speaking.
    """

    RESULT = "<result>"
    """
    The result stored by the preceding perception or count step.
    """

    GREETING = "<greeting>"
    """
    A greeting spoken by the robot.
    """

    TIME = "<time>"
    """
    The current time of day.
    """

    TODAY = "<today>"
    """
    Today's date.
    """

    TOMORROW = "<tomorrow>"
    """
    Tomorrow's date.
    """

    ABOUT_MYSELF = "<about_myself>"
    """
    A short self-introduction of the robot.
    """

    TEAM_NAME = "<team_name>"
    """
    The name of the robot's team.
    """

    TEAM_COUNTRY = "<team_country>"
    """
    The home country of the robot's team.
    """

    TEAM_AFFILIATION = "<team_affiliation>"
    """
    The affiliation of the robot's team.
    """

    WEEKDAY = "<weekday>"
    """
    The current day of the week.
    """

    DAY_OF_MONTH = "<day_of_month>"
    """
    The current day of the month.
    """

    NOT_FOUND = "<not_found>"
    """
    The message that the robot did not find the object or person it was asked for.
    """

    CANNOT_DO = "<cannot_do>"
    """
    The message that the robot is unable to do what it was asked for.
    """


class PlanCallPart(StrEnum):
    """
    The parts of a line of plan text, as the groups of the patterns that read it.
    """

    ACTION = "action"
    """
    The name of the called action.
    """

    ARGUMENTS = "arguments"
    """
    Every keyword argument between the parentheses.
    """

    KEYWORD = "keyword"
    """
    The keyword of one argument.
    """

    VALUE = "value"
    """
    The quoted value of one argument.
    """


class PersonName(StrEnum):
    """
    The names of people every map knows.
    """

    OPERATOR = "operator"
    """
    The person who gave the instruction.
    """


# %% steps
@dataclass(frozen=True, kw_only=True)
class PlanStep(ABC):
    """
    One call of the plan language.

    A subclass names its action and declares one string field per keyword argument, in
    the order the call writes them.
    """

    @classproperty
    @abstractmethod
    def action_name(cls) -> PlanAction:
        """
        The action this step calls.
        """

    @classproperty
    @memoize
    def field_keywords(cls) -> dict[PlanFieldName, PlanKeyword]:
        """
        Mapping from each :class:`PlanStep` field name to its DSL keyword.
        """
        return {
            PlanFieldName.LOCATION_NAME: PlanKeyword.LOCATION,
            PlanFieldName.PERSON_NAME: PlanKeyword.PERSON,
            PlanFieldName.PERSON_DESCRIPTOR: PlanKeyword.PERSON,
            PlanFieldName.OBJECT_NAME: PlanKeyword.OBJECT,
            PlanFieldName.SUPERLATIVE: PlanKeyword.SUPERLATIVE,
            PlanFieldName.FEATURE: PlanKeyword.FEATURE,
            PlanFieldName.TEXT: PlanKeyword.TEXT,
            PlanFieldName.DESTINATION: PlanKeyword.DESTINATION,
        }

    @classproperty
    @memoize
    def closed_keyword_enums(cls) -> dict[PlanKeyword, type[StrEnum]]:
        """
        Closed enum types that restrict valid string values for their keywords.
        """
        return {
            PlanKeyword.SUPERLATIVE: ObjectSuperlative,
            PlanKeyword.FEATURE: PersonFeature,
        }

    @classmethod
    def keyword_fields(cls) -> dict[PlanKeyword, Field[Any]]:
        """
        :return: The dataclass fields keyed by their plan keyword, in call order.
        """
        return {
            cls.field_keywords[PlanFieldName(step_field.name)]: step_field
            for step_field in fields(cls)
        }

    @classmethod
    def required_keywords(cls) -> frozenset[PlanKeyword]:
        """
        :return: The keywords every call of this step writes.
        """
        return frozenset(
            keyword
            for keyword, step_field in cls.keyword_fields().items()
            if step_field.default is MISSING and step_field.default_factory is MISSING
        )

    @classmethod
    def coerce_keyword_value(cls, *, keyword: PlanKeyword, value: str) -> str:
        """
        :param keyword: The keyword argument being parsed.
        :param value: The raw string value from the call.
        :return: The matching enum member or raw string value.
        """
        if keyword in cls.closed_keyword_enums:
            enum_type = cls.closed_keyword_enums[keyword]
            return enum_type(value)
        if keyword is PlanKeyword.TEXT and value in SayToken:
            return SayToken(value)
        return value

    @classproperty
    @memoize
    def parse_table(cls) -> dict[tuple[PlanAction, PlanKeyword], type[PlanStep]]:
        """
        Every step class by the action it calls and its first keyword, which together
        tell the steps of one action apart.
        """
        return {
            (
                step_class.action_name,
                next(iter(step_class.keyword_fields())),
            ): step_class
            for step_class in recursive_subclasses(PlanStep)
        }

    @classmethod
    def from_keyword_arguments(
        cls, *, keyword_arguments: dict[PlanKeyword, str]
    ) -> Self:
        """
        :param keyword_arguments: The value of each keyword of the call.
        :return: The step with these arguments.
        """
        fields_by_keyword = cls.keyword_fields()
        return cls(
            **{
                fields_by_keyword[keyword].name: cls.coerce_keyword_value(
                    keyword=keyword, value=value
                )
                for keyword, value in keyword_arguments.items()
            }
        )

    def keyword_arguments(self) -> dict[PlanKeyword, str]:
        """
        :return: The non-empty keyword arguments of the call, in call order.
        """
        return {
            self.field_keywords[PlanFieldName(name)]: value
            for name, value in asdict(self).items()
            if value is not None
        }

    def render_call(self) -> str:
        """
        :return: The call as one line of plan text.
        """
        arguments = ", ".join(
            f"{keyword.value}={json.dumps(value, ensure_ascii=False)}"
            for keyword, value in self.keyword_arguments().items()
        )
        return f"{self.action_name.value}({arguments})"

    @classproperty
    def quoted_value_pattern(cls) -> str:
        """
        A regular expression for an argument value as :meth:`render_call` writes it: a
        double-quoted JSON string.
        """
        return r'"(?:[^"\\\x00-\x1f]|\\["\\bfnrt]|\\u[0-9a-fA-F]{4})*"'

    @classproperty
    @memoize
    def argument_pattern(cls) -> re.Pattern[str]:
        """
        One keyword argument of a call.
        """
        return re.compile(
            rf"(?P<{PlanCallPart.KEYWORD}>\w+)="
            rf"(?P<{PlanCallPart.VALUE}>{cls.quoted_value_pattern})"
        )

    @classproperty
    @memoize
    def call_pattern(cls) -> re.Pattern[str]:
        """
        One line of plan text: a call with at least one keyword argument.
        """
        argument = rf"\w+={cls.quoted_value_pattern}"
        return re.compile(
            rf"(?P<{PlanCallPart.ACTION}>\w+)"
            rf"\((?P<{PlanCallPart.ARGUMENTS}>{argument}(?:, {argument})*)\)"
        )

    @classmethod
    def read_call(cls, *, line: str) -> PlanStep | PlanLanguageError:
        """
        :param line: One line of plan text.
        :return: The step it calls, or the error :meth:`parse_call` raises for it.
        """
        call = cls.call_pattern.fullmatch(line)
        if call is None:
            return MalformedPlanStatement(statement_text=line)
        arguments = list(cls.argument_pattern.finditer(call[PlanCallPart.ARGUMENTS]))
        action_name = call[PlanCallPart.ACTION]
        if action_name not in PlanAction:
            return UnknownPlanStep(
                action_name=action_name,
                first_keyword=arguments[0][PlanCallPart.KEYWORD],
            )
        if not all(
            argument[PlanCallPart.KEYWORD] in PlanKeyword for argument in arguments
        ):
            return MalformedPlanStatement(statement_text=line)
        keyword_arguments = {
            PlanKeyword(argument[PlanCallPart.KEYWORD]): json.loads(
                argument[PlanCallPart.VALUE]
            )
            for argument in arguments
        }
        if len(keyword_arguments) != len(arguments):
            return MalformedPlanStatement(statement_text=line)
        key = (PlanAction(action_name), next(iter(keyword_arguments)))
        if key not in PlanStep.parse_table:
            return UnknownPlanStep(action_name=action_name, first_keyword=key[1].value)
        step_class = PlanStep.parse_table[key]
        if not (
            step_class.required_keywords()
            <= set(keyword_arguments)
            <= set(step_class.keyword_fields())
        ):
            return MalformedPlanStatement(statement_text=line)
        if any(
            keyword in cls.closed_keyword_enums
            and value not in cls.closed_keyword_enums[keyword]
            for keyword, value in keyword_arguments.items()
        ):
            return MalformedPlanStatement(statement_text=line)
        return step_class.from_keyword_arguments(keyword_arguments=keyword_arguments)

    @classmethod
    def parse_call(cls, *, line: str) -> PlanStep:
        """
        :param line: One line of plan text.
        :return: The step it calls.
        :raises MalformedPlanStatement: If the line is not a call with double-quoted
            keyword arguments that one step takes.
        :raises UnknownPlanStep: If no step is called this way.
        """
        step = cls.read_call(line=line)
        if isinstance(step, PlanLanguageError):
            raise step
        return step


@dataclass(frozen=True, kw_only=True)
class NavigateToLocationStep(PlanStep):
    """
    Drive to a room or a place.
    """

    location_name: str
    """
    The identifier of the room or place.
    """

    @classproperty
    def action_name(cls) -> PlanAction:
        return PlanAction.NAVIGATE


@dataclass(frozen=True, kw_only=True)
class NavigateToPersonStep(PlanStep):
    """
    Drive to where a person is.
    """

    person_name: str
    """
    The name of the person.
    """

    @classproperty
    def action_name(cls) -> PlanAction:
        return PlanAction.NAVIGATE


@dataclass(frozen=True, kw_only=True)
class OpenStep(PlanStep):
    """
    Open a closed container the robot stands at.
    """

    location_name: str
    """
    The identifier of the openable place.
    """

    @classproperty
    def action_name(cls) -> PlanAction:
        return PlanAction.OPEN


@dataclass(frozen=True, kw_only=True)
class CloseStep(PlanStep):
    """
    Close an open container the robot stands at.
    """

    location_name: str
    """
    The identifier of the openable place.
    """

    @classproperty
    def action_name(cls) -> PlanAction:
        return PlanAction.CLOSE


@dataclass(frozen=True, kw_only=True)
class FindObjectStep(PlanStep):
    """
    Find a matching object at the robot's current location.
    """

    object_name: str
    """
    The object label, identifier, or spoken description to search for.
    """

    superlative: ObjectSuperlative | None = None
    """
    The optional superlative narrowing multiple matching objects.
    """

    @classproperty
    def action_name(cls) -> PlanAction:
        return PlanAction.FIND


@dataclass(frozen=True, kw_only=True)
class FindPersonStep(PlanStep):
    """
    Find a matching person at the robot's current location.
    """

    person_descriptor: str
    """
    The person name or spoken descriptor to search for.
    """

    @classproperty
    def action_name(cls) -> PlanAction:
        return PlanAction.FIND


@dataclass(frozen=True, kw_only=True)
class PickUpStep(PlanStep):
    """
    Take an object from the place the robot stands at.
    """

    object_name: str
    """
    The identifier or discovered phrase of the object.
    """

    @classproperty
    def action_name(cls) -> PlanAction:
        return PlanAction.PICK_UP


@dataclass(frozen=True, kw_only=True)
class PlaceStep(PlanStep):
    """
    Place the held object onto or into the place the robot stands at.
    """

    object_name: str
    """
    The identifier or discovered phrase of the held object.
    """

    location_name: str
    """
    The identifier of the destination place.
    """

    @classproperty
    def action_name(cls) -> PlanAction:
        return PlanAction.PLACE


@dataclass(frozen=True, kw_only=True)
class GiveStep(PlanStep):
    """
    Hand the held object to a person the robot stands next to.
    """

    object_name: str
    """
    The identifier or discovered phrase of the held object.
    """

    person_name: str
    """
    The name or discovered descriptor of the person who receives it.
    """

    @classproperty
    def action_name(cls) -> PlanAction:
        return PlanAction.GIVE


@dataclass(frozen=True, kw_only=True)
class CountObjectsStep(PlanStep):
    """
    Count matching objects at the robot's current location.
    """

    object_name: str
    """
    The object label or category phrase to count.
    """

    @classproperty
    def action_name(cls) -> PlanAction:
        return PlanAction.COUNT


@dataclass(frozen=True, kw_only=True)
class CountPeopleStep(PlanStep):
    """
    Count matching people at the robot's current location.
    """

    person_descriptor: str
    """
    The spoken descriptor of people to count.
    """

    @classproperty
    def action_name(cls) -> PlanAction:
        return PlanAction.COUNT


@dataclass(frozen=True, kw_only=True)
class FindOutStep(PlanStep):
    """
    Inspect or ask a feature of a person at the robot's current location.
    """

    person_name: str
    """
    The name or discovered descriptor of the person.
    """

    feature: PersonFeature
    """
    The feature to inspect or ask for.
    """

    @classproperty
    def action_name(cls) -> PlanAction:
        return PlanAction.FIND_OUT


@dataclass(frozen=True, kw_only=True)
class SayStep(PlanStep):
    """
    Speak a literal utterance or a runtime :class:`SayToken`.
    """

    text: SayToken | str
    """
    The spoken utterance text or token.
    """

    @classproperty
    def action_name(cls) -> PlanAction:
        return PlanAction.SAY


@dataclass(frozen=True, kw_only=True)
class AnswerQuestionStep(PlanStep):
    """
    Listen to a question of a person the robot stands next to and answer it.
    """

    person_name: str
    """
    The name or discovered descriptor of the person who asks.
    """

    @classproperty
    def action_name(cls) -> PlanAction:
        return PlanAction.ANSWER_QUESTION


@dataclass(frozen=True, kw_only=True)
class FollowStep(PlanStep):
    """
    Follow a person from the robot's current location.
    """

    person_name: str
    """
    The name or discovered descriptor of the person to follow.
    """

    destination: str | None = None
    """
    The optional location identifier where following ends.
    """

    @classproperty
    def action_name(cls) -> PlanAction:
        return PlanAction.FOLLOW


@dataclass(frozen=True, kw_only=True)
class GuideStep(PlanStep):
    """
    Guide a person from the robot's current location to a destination.
    """

    person_name: str
    """
    The name or discovered descriptor of the person to guide.
    """

    destination: str
    """
    The identifier of the room or place to escort the person to.
    """

    @classproperty
    def action_name(cls) -> PlanAction:
        return PlanAction.GUIDE


# %% plans
@dataclass(frozen=True, kw_only=True)
class CommandPlan:
    """
    The steps that carry out one command of an instruction.
    """

    steps: tuple[PlanStep, ...]
    """
    The steps in the order the robot carries them out.
    """

    def to_python_text(self) -> str:
        """
        :return: The steps, one call per line.
        """
        return "\n".join(step.render_call() for step in self.steps)

    @classmethod
    def read_python_text(cls, *, text: str) -> CommandPlan | PlanLanguageError:
        """
        :param text: One call per line, the lines separated by a line feed only, so a
            value may hold any other line separator.
        :return: The plan the text writes, or why the text is no command plan.
        """
        lines = text.removesuffix("\n").split("\n")
        if not lines or any(not line.strip() for line in lines):
            return MalformedPlanStatement(statement_text=text)
        steps = [PlanStep.read_call(line=line) for line in lines]
        errors = [step for step in steps if isinstance(step, PlanLanguageError)]
        if errors:
            return errors[0]
        return cls(steps=tuple(step for step in steps if isinstance(step, PlanStep)))


@dataclass(frozen=True, kw_only=True)
class InstructionPlan:
    """
    The plan for a whole spoken instruction, one command plan per command.
    """

    commands: tuple[CommandPlan, ...]
    """
    The plans of the commands in the order they are spoken.
    """

    @property
    def steps(self) -> tuple[PlanStep, ...]:
        """
        Every step of every command, in order.
        """
        return tuple(step for command in self.commands for step in command.steps)

    def to_python_text(self) -> str:
        """
        :return: The command plans, separated by a blank line.
        """
        return "\n\n".join(command.to_python_text() for command in self.commands)

    @classmethod
    def read_python_text(cls, *, text: str) -> InstructionPlan | PlanLanguageError:
        """
        :param text: Command plans separated by a blank line.
        :return: The plan the text writes, or the error :meth:`from_python_text` raises
            for it.
        """
        if not text.strip():
            return MalformedPlanStatement(statement_text=text)
        commands = [
            CommandPlan.read_python_text(text=command_text)
            for command_text in text.split("\n\n")
        ]
        errors = [
            command for command in commands if isinstance(command, PlanLanguageError)
        ]
        if errors:
            return errors[0]
        return cls(
            commands=tuple(
                command for command in commands if isinstance(command, CommandPlan)
            )
        )

    @classmethod
    def from_python_text(cls, *, text: str) -> InstructionPlan:
        """
        :param text: Command plans separated by a blank line.
        :return: The plan the text writes.
        :raises MalformedPlanStatement: If the text, a command block or a line is no
            plan text.
        :raises UnknownPlanStep: If a line calls no step of the plan language.
        """
        plan = cls.read_python_text(text=text)
        if isinstance(plan, PlanLanguageError):
            raise plan
        return plan
