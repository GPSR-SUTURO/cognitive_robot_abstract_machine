"""
Stand-ins for a plan model, so the evaluation runs without a language model.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass

from cramspeech.planning_core.conversation import (
    InstructionPlanner,
    PlanningConversation,
    QuestionAnswerer,
)
from cramspeech.planning_core.exceptions import (
    MalformedPlanStatement,
    PlanLanguageError,
)
from cramspeech.planning_core.world import (
    WorldGraph,
)


# %% Planners
@dataclass(kw_only=True)
class PlannerRepeatingConversations(InstructionPlanner):
    """
    Gives the stored conversation of each instruction, whatever the world.
    """

    conversations_by_instruction: dict[str, PlanningConversation]
    """
    The conversation to give, by the instruction it plans.
    """

    def plan_instruction(
        self,
        *,
        instruction: str,
        world_graph: WorldGraph,
        robot_location: str,
        open_containers: frozenset[str] = frozenset(),
    ) -> PlanningConversation | PlanLanguageError:
        return self.conversations_by_instruction[instruction]


@dataclass(kw_only=True)
class PlannerWritingNothing(InstructionPlanner):
    """
    Writes an empty turn for every instruction, which is no tool call and no plan.
    """

    def plan_instruction(
        self,
        *,
        instruction: str,
        world_graph: WorldGraph,
        robot_location: str,
        open_containers: frozenset[str] = frozenset(),
    ) -> PlanningConversation | PlanLanguageError:
        return MalformedPlanStatement(statement_text="")


# %% Question answerers
@dataclass(kw_only=True)
class AnswererRepeatingAnswers(QuestionAnswerer):
    """
    Gives the stored answer of each question.
    """

    answers_by_question: dict[str, str]
    """
    The answer to give, by question.
    """

    def answer_question(self, *, question: str) -> str:
        return self.answers_by_question[question]
