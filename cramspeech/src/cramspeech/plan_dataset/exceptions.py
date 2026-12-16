"""
Errors of building worlds, states and goals.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.exceptions import DataclassException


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


# %% reading
@dataclass(kw_only=True)
class TooFewEpisodes(DataclassException):
    """
    Raised when more episodes are asked for than a split holds.
    """

    needed_count: int
    """
    How many episodes the split has to hold.
    """

    available_count: int
    """
    How many episodes the split holds.
    """

    def error_message(self) -> str:
        return f"{self.needed_count} episodes are needed, but the split holds {self.available_count}."

    def suggest_correction(self) -> str:
        return "Ask for fewer episodes or export a larger split."
