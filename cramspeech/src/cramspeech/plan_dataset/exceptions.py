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
