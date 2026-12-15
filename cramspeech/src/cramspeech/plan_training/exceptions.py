"""
Errors of preparing and starting a training run.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from krrood.exceptions import DataclassException

from cramspeech.planning_core.exceptions import (
    PlanLanguageError,
)


# %% training data
@dataclass(kw_only=True)
class TooFewGeneralChats(DataclassException):
    """
    Raised when a training mix needs more general chats than its file holds.
    """

    needed_count: int
    """
    How many general chats the mix needs.
    """

    available_count: int
    """
    How many general chats there are.
    """

    def error_message(self) -> str:
        return f"The mix needs {self.needed_count} general chats, but only {self.available_count} are given."

    def suggest_correction(self) -> str:
        return "Write more general chats or lower the share of general chats."


@dataclass(kw_only=True)
class TooFewEpisodes(DataclassException):
    """
    Raised when a training run asks for more episodes than its split holds.
    """

    needed_count: int
    """
    How many episodes the run asks for.
    """

    available_count: int
    """
    How many episodes the split holds.
    """

    def error_message(self) -> str:
        return f"The run asks for {self.needed_count} episodes, but the split holds {self.available_count}."

    def suggest_correction(self) -> str:
        return "Ask for fewer episodes or export a larger training split."


# %% graphics card
@dataclass(kw_only=True)
class NoGraphicsCard(DataclassException):
    """
    Raised when a training run finds no graphics card it can use.
    """

    pytorch_version: str
    """
    The installed version of PyTorch, whose suffix names the cards it was built for.
    """

    def error_message(self) -> str:
        return f"PyTorch {self.pytorch_version} reaches no graphics card."

    def suggest_correction(self) -> str:
        return (
            "Check that the driver of the card works (nvidia-smi or rocminfo) and that "
            "PyTorch was built for it: +cu for NVIDIA, +rocm for AMD."
        )


# %% run directory
@dataclass(kw_only=True)
class RunDirectoryExists(DataclassException):
    """
    Raised when a run would write into a directory that already exists, which may hold
    the adapter and the model of an earlier run.
    """

    run_directory: Path
    """
    The directory the run was given.
    """

    def error_message(self) -> str:
        return f"The run directory {self.run_directory} exists already."

    def suggest_correction(self) -> str:
        return "Give the run a directory that does not exist yet."


# %% conversation rollouts
@dataclass(kw_only=True)
class QueryTurnLimitReached(PlanLanguageError):
    """
    Raised when a model asks for the world once more after its last allowed turn of
    queries.
    """

    query_turn_count: int
    """
    How many turns of queries the model may write.
    """

    def error_message(self) -> str:
        return f"The model wrote more than {self.query_turn_count} turns of queries."

    def suggest_correction(self) -> str:
        return "Write the plan once the answers so far are enough."
