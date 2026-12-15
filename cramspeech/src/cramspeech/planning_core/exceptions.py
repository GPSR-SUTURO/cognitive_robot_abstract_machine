"""
Errors of reading plans and tool calls.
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
        return (
            'Write each call as <tool_call>, a line {"name": "query_world", '
            '"arguments": {"eql": "..."}} with the one argument eql, a string, '
            "and </tool_call>."
        )
