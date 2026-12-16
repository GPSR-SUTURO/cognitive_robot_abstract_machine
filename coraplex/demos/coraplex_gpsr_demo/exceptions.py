"""
Errors of the GPSR demonstration.
"""

from __future__ import annotations

# %% import
from dataclasses import dataclass

from cramspeech.planning_core.plan_language import PlanStep
from krrood.exceptions import DataclassException
from semantic_digital_twin.semantic_annotations.mixins import (
    HasRootBody,
    HasSupportingSurface,
)


# %% scenes
@dataclass(kw_only=True)
class NoSpaceForObject(DataclassException):
    """
    Raised when an object of a scene does not fit on its piece of furniture.
    """

    placed_object: HasRootBody
    """
    The object that needs space.
    """

    surface: HasSupportingSurface
    """
    The furniture without a free spot.
    """

    def error_message(self) -> str:
        return f"{self.surface.name} has no free spot for {self.placed_object.name}."

    def suggest_correction(self) -> str:
        return "put the object on other furniture or take something off this one."


# %% plan steps
@dataclass(kw_only=True)
class StepNotSupported(DataclassException):
    """
    Raised when the robot is given a step of a plan it has no action for.
    """

    step: PlanStep
    """
    The step.
    """

    def error_message(self) -> str:
        return f"The robot cannot carry out {self.step.render_call()}."

    def suggest_correction(self) -> str:
        return "leave out the whole command, as the demonstration does."
