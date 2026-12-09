"""
Errors of reading plans and worlds.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass

from krrood.exceptions import DataclassException


# %% plan language
@dataclass(kw_only=True)
class PlanLanguageError(DataclassException, ABC):
    """
    Raised when text is not in the plan language.
    """


@dataclass(kw_only=True)
class MalformedPlanStatement(PlanLanguageError):
    """
    Raised when a line of plan text is not a call with string keyword arguments.
    """

    statement_text: str
    """
    The line that is not a call of the plan language.
    """

    def error_message(self) -> str:
        return f"The plan line {self.statement_text!r} is not a call with string keyword arguments."

    def suggest_correction(self) -> str:
        return 'Write each line as action(keyword="value").'


@dataclass(kw_only=True)
class UnknownPlanStep(PlanLanguageError):
    """
    Raised when a call names an action and first keyword that no plan step has.
    """

    action_name: str
    """
    The name of the called action.
    """

    first_keyword: str
    """
    The first keyword argument of the call.
    """

    def error_message(self) -> str:
        return (
            f"No plan step is called as {self.action_name}({self.first_keyword}=...)."
        )

    def suggest_correction(self) -> str:
        return "Use one of the actions and keywords of the plan language."


@dataclass(kw_only=True)
class MalformedToolCall(PlanLanguageError):
    """
    Raised when an assistant turn calls the world query tool in a form it does not take.
    """

    tool_call_text: str
    """
    The tool calls of the turn as the model wrote them.
    """

    def error_message(self) -> str:
        return f"The tool calls {self.tool_call_text!r} are no calls of the world query tool."

    def suggest_correction(self) -> str:
        return 'Write each call as <tool_call>, a line {"name": "query_world", "arguments": {...}} with string arguments of WorldQuery, and </tool_call>.'


# %% worlds
@dataclass(kw_only=True)
class UnknownRoomKind(DataclassException):
    """
    Raised when a world has a room that is of no known kind.
    """

    type_name: str
    """
    The type the world gives the room.
    """

    def error_message(self) -> str:
        return f"The room type {self.type_name!r} is of no known room kind."

    def suggest_correction(self) -> str:
        return "Add the kind to RoomKind."


# %% states
@dataclass(kw_only=True)
class SeveralObjectsHeld(DataclassException):
    """
    Raised when a world has the robot hold more than the one object a plan can carry.
    """

    object_identifiers: tuple[str, ...]
    """
    The objects the robot holds.
    """

    def error_message(self) -> str:
        return f"The robot holds {len(self.object_identifiers)} objects: {', '.join(self.object_identifiers)}."

    def suggest_correction(self) -> str:
        return "Put all but one of the held objects down before the episode starts."


# %% goals
@dataclass(kw_only=True)
class GoalSizeOutOfRange(DataclassException):
    """
    Raised when a goal holds no parts or more parts than its kind allows.
    """

    goal_name: str
    """
    The kind of goal that has the wrong number of parts.
    """

    size: int
    """
    The number of parts the goal was given.
    """

    maximum_size: int
    """
    The most parts a goal of this kind holds.
    """

    def error_message(self) -> str:
        return (
            f"A {self.goal_name} holds 1 to {self.maximum_size} parts, not {self.size}."
        )

    def suggest_correction(self) -> str:
        return "Split the goal or drop parts until it fits."


# %% datasets
@dataclass(kw_only=True)
class TooFewWorlds(DataclassException):
    """
    Raised when the worlds of a split run out before it has all its episodes.
    """

    split_name: str
    """
    The split that is short of episodes.
    """

    episode_count: int
    """
    How many episodes the split asks for.
    """

    generated_count: int
    """
    How many episodes its worlds gave.
    """

    def error_message(self) -> str:
        return f"The worlds of the split {self.split_name} gave {self.generated_count} of {self.episode_count} episodes."

    def suggest_correction(self) -> str:
        return "Give the split more worlds or ask for fewer episodes."
