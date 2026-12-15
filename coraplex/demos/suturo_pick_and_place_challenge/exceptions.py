"""
The errors of the pick and place demos.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.exceptions import DataclassException
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable

# %% clearing the dining table


@dataclass
class ObjectToShelveNotSeen(DataclassException):
    """
    Nothing the robot saw on the dining table belongs on a shelf.
    """

    shelved_category: type[IsGraspable]
    """
    The category of the objects that are put on a shelf.
    """

    seen_class_names: list[str]
    """
    The classes of the objects the robot saw on the dining table.
    """

    def error_message(self) -> str:
        return (
            f"None of the objects seen on the dining table, {self.seen_class_names}, "
            f"is a {self.shelved_category.__name__} to put on a shelf."
        )

    def suggest_correction(self) -> str:
        return (
            "Put the object to shelve onto the dining table, within the view of the "
            "robot standing before it."
        )


@dataclass
class ObjectToDiscardNotSeen(DataclassException):
    """
    Everything the robot saw on the dining table belongs on a shelf, so nothing is
    thrown away.
    """

    shelved_category: type[IsGraspable]
    """
    The category of the objects that are put on a shelf.
    """

    seen_class_names: list[str]
    """
    The classes of the objects the robot saw on the dining table.
    """

    def error_message(self) -> str:
        return (
            f"Every object seen on the dining table, {self.seen_class_names}, is a "
            f"{self.shelved_category.__name__}, so none is thrown away."
        )

    def suggest_correction(self) -> str:
        return (
            "Put an object to throw away onto the dining table, within the view of the "
            "robot standing before it."
        )


@dataclass
class DiscardedObjectNotSeen(DataclassException):
    """
    The robot saw nothing on the dining table as the class it throws away.
    """

    discarded_class_name: str
    """
    The class the object to throw away is seen as.
    """

    seen_class_names: list[str]
    """
    The classes of the objects the robot saw on the dining table.
    """

    def error_message(self) -> str:
        return (
            f"None of the objects seen on the dining table, {self.seen_class_names}, "
            f"is a {self.discarded_class_name} to throw away."
        )

    def suggest_correction(self) -> str:
        return (
            f"Put the {self.discarded_class_name} onto the dining table, within the "
            "view of the robot standing before it."
        )
