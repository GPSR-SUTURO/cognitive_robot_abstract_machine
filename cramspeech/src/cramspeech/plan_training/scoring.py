"""
Judges the conversation of a planner for an episode by running its plan on the truth of
the world.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from krrood.patterns.classproperty import classproperty

from cramspeech.plan_dataset.dataset import (
    TaskBundle,
)
from cramspeech.plan_dataset.planner import (
    CompletedPlan,
    ContainersLeftOpen,
    FailedStep,
    PlanVerifier,
    UnreadablePlan,
    VerificationReport,
)
from cramspeech.plan_dataset.simulation import (
    FailureKind,
)
from cramspeech.planning_core.conversation import (
    PlanningConversation,
)
from cramspeech.planning_core.exceptions import (
    PlanLanguageError,
)


# %% reward
@dataclass(kw_only=True)
class PlanRewardScorer:
    """
    Turns a verification report into a reward from -1.0 to 1.0.

    The reports fall into intervals that never overlap, so a worse kind of report never
    beats a better one.
    """

    unreadable_reward: float = -1.0
    """
    The reward for text that is no plan.
    """

    unrevealed_reward: float = -0.5
    """
    The reward for a step that names what the instruction never revealed.
    """

    failed_step_reward: float = -0.35
    """
    The reward for any other step that cannot run, which rises towards
    :attr:`containers_left_open_reward` with the share of the commands reached before.
    """

    containers_left_open_reward: float = -0.2
    """
    The reward for a plan that leaves containers open without being asked to.
    """

    incomplete_reward_ceiling: float = 0.4
    """
    The bound a plan that reaches only some command goals stays below, in proportion to
    the commands it reaches.
    """

    highest_success_reward: float = 1.0
    """
    The reward for a plan that reaches every goal with no extra step or query.
    """

    lowest_success_reward: float = 0.65
    """
    The reward below which a plan that reaches every goal never falls.
    """

    extra_step_penalty: float = 0.03
    """
    What each step above the optimum costs a successful plan.
    """

    extra_query_penalty: float = 0.04
    """
    What each query above the budget costs a successful plan.
    """

    @classproperty
    def clairvoyance_failures(cls) -> frozenset[FailureKind]:
        """
        The failures of a step that could only be right by knowing what the robot was
        never shown.
        """
        return frozenset(
            {FailureKind.UNREVEALED_ENTITY, FailureKind.OBJECT_MAPPED_ELSEWHERE}
        )

    def score_plan(
        self,
        *,
        report: VerificationReport,
        optimal_step_count: int,
        query_count: int,
        query_budget: int,
    ) -> float:
        """
        :param report: What running the plan showed.
        :param optimal_step_count: The fewest steps that reach the goal.
        :param query_count: How many queries the model made while planning.
        :param query_budget: How many queries the episode allows.
        :return: The reward of the plan.
        """
        if isinstance(report, UnreadablePlan):
            return self.unreadable_reward
        if isinstance(report, FailedStep):
            if report.failure in self.clairvoyance_failures:
                return self.unrevealed_reward
            return self.failed_step_reward + report.reached_command_share * (
                self.containers_left_open_reward - self.failed_step_reward
            )
        if isinstance(report, ContainersLeftOpen):
            return self.containers_left_open_reward
        if not report.is_goal_reached:
            return (
                self.incomplete_reward_ceiling
                * report.reached_command_count
                / report.command_count
            )
        return max(
            self.lowest_success_reward,
            self.highest_success_reward
            - self.extra_step_penalty * max(0, report.step_count - optimal_step_count)
            - self.extra_query_penalty * max(0, query_count - query_budget),
        )


# %% conversation scoring
class PlanOutcome(StrEnum):
    """
    How a plan turned out, unless one of its steps could not run.
    """

    GOAL_REACHED = "goal_reached"
    """
    The plan reaches the goal of every command.
    """

    GOAL_MISSED = "goal_missed"
    """
    Every step runs, but the goal of some command is not reached.
    """

    CONTAINERS_LEFT_OPEN = "containers_left_open"
    """
    Every step runs, but a container stays open that nobody asked to open.
    """

    UNREADABLE = "unreadable"
    """
    A turn was no tool call and no plan.
    """


@dataclass(frozen=True, kw_only=True)
class EpisodeEvaluation:
    """
    How the plan of a planner for one episode turned out.
    """

    episode: TaskBundle
    """
    The episode the planner was given.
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
        return self.outcome is PlanOutcome.GOAL_REACHED

    @property
    def outcome(self) -> PlanOutcome | FailureKind:
        """
        How the plan turned out, or why its first step that cannot run does not.
        """
        match self.report:
            case FailedStep(failure=failure):
                return failure
            case UnreadablePlan():
                return PlanOutcome.UNREADABLE
            case ContainersLeftOpen():
                return PlanOutcome.CONTAINERS_LEFT_OPEN
            case CompletedPlan(is_goal_reached=True):
                return PlanOutcome.GOAL_REACHED
        return PlanOutcome.GOAL_MISSED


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
            episode=episode,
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
            where the robot stands, or an object by its identifier that no answer
            showed, names something unrevealed. A plan may name any object by its word.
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
