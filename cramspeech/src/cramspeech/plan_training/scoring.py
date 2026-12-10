"""
Judges the conversation of a planner for an episode by running its plan on the truth of
the world.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from cramspeech.plan_dataset.dataset import PlanningConversation, TaskBundle
from cramspeech.plan_dataset.exceptions import PlanLanguageError
from cramspeech.plan_dataset.planning import (
    CompletedPlan,
    PlanRewardScorer,
    PlanVerifier,
    UnreadablePlan,
    VerificationReport,
)


# %% conversation scoring
@dataclass(frozen=True, kw_only=True)
class EpisodeEvaluation:
    """
    How the plan of a planner for one episode turned out.
    """

    report: VerificationReport
    """
    What running the plan on the truth of the world showed.
    """

    reward: float
    """
    The reward of the plan.
    """

    conversation: PlanningConversation | PlanLanguageError
    """
    What the planner wrote, or why a turn was no tool call and no plan.
    """

    query_count: int
    """
    How many queries the planner made, zero if a turn was no tool call and no plan.
    """

    @property
    def is_goal_reached(self) -> bool:
        """
        Whether the plan reaches the goal of every command.
        """
        return isinstance(self.report, CompletedPlan) and self.report.is_goal_reached


@dataclass(kw_only=True)
class ConversationScorer:
    """
    Runs the plan of a conversation on the truth of its world and rewards it.
    """

    reward_scorer: PlanRewardScorer = field(default_factory=PlanRewardScorer)
    """
    Turns the report of a plan into its reward.
    """

    def score_conversation(
        self,
        *,
        episode: TaskBundle,
        conversation: PlanningConversation | PlanLanguageError,
    ) -> EpisodeEvaluation:
        """
        :param episode: The episode the conversation plans.
        :param conversation: What the planner wrote.
        :return: The report and the reward of the plan, which may make as many queries
            as the oracle conversation of the episode without losing reward.
        """
        report = self.verify_conversation(episode=episode, conversation=conversation)
        query_count = (
            0
            if isinstance(conversation, PlanLanguageError)
            else len(conversation.queries)
        )
        return EpisodeEvaluation(
            report=report,
            reward=self.reward_scorer.score_plan(
                report=report,
                optimal_step_count=len(episode.drawn_instruction.plan.steps),
                query_count=query_count,
                query_budget=len(episode.conversation.queries),
            ),
            query_count=query_count,
            conversation=conversation,
        )

    @staticmethod
    def verify_conversation(
        *,
        episode: TaskBundle,
        conversation: PlanningConversation | PlanLanguageError,
    ) -> VerificationReport:
        """
        :param episode: The episode the conversation plans.
        :param conversation: What the planner wrote.
        :return: What running its plan on the truth of the world showed, where a step
            that names a room or place no answer of the conversation showed, and not
            where the robot stands, names something unrevealed.
        """
        if isinstance(conversation, PlanLanguageError):
            return UnreadablePlan(error=conversation)
        drawn_instruction = episode.drawn_instruction
        return PlanVerifier(world_graph=episode.world_graph).verify_plan(
            plan_text=conversation.plan_turn.plan.to_python_text(),
            goal=drawn_instruction.goal,
            state=drawn_instruction.state,
            allowed_identifiers=episode.shown_identifiers(queries=conversation.queries),
        )
