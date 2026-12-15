"""
The exceptions of reading the world the plan model plans on.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.exceptions import DataclassException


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
