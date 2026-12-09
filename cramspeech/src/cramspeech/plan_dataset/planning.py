"""
What an instruction asks for, whether a plan text gets it done, and the reward the plan
earns.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import cached_property

from krrood.patterns.classproperty import classproperty

from cramspeech.plan_dataset.domain import (
    ActionTransitionEngine,
    FailureKind,
    SymbolicState,
    TruthOracle,
)
from cramspeech.plan_dataset.exceptions import GoalSizeOutOfRange, PlanLanguageError
from cramspeech.plan_dataset.plan_language import InstructionPlan, PlanAction
from cramspeech.plan_dataset.world import WorldGraph


# %% goals
@dataclass(frozen=True, kw_only=True)
class GoalAtom(ABC):
    """
    One fact about a state that an instruction asks for.
    """

    @abstractmethod
    def is_reached(self, *, state: SymbolicState) -> bool:
        """
        :param state: One moment of an episode.
        :return: Whether the fact holds in that moment.
        """

    @staticmethod
    def is_any_object_at(
        *,
        state: SymbolicState,
        object_identifiers: frozenset[str],
        location_identifiers: frozenset[str],
    ) -> bool:
        """
        :param state: One moment of an episode.
        :param object_identifiers: The objects that count.
        :param location_identifiers: The places, or the names of the people who were
            given the object, that count.
        :return: Whether one of the objects really is at one of the locations.
        """
        return any(
            state.object_places[identifier].location_identifier in location_identifiers
            for identifier in object_identifiers
            if identifier in state.object_places
        )


@dataclass(frozen=True, kw_only=True)
class RobotAtGoal(GoalAtom):
    """
    The robot ends at one of the targets or beside one of them.
    """

    target_identifiers: frozenset[str]
    """
    The locations, or the names of the people, that count.
    """

    def is_reached(self, *, state: SymbolicState) -> bool:
        return (
            state.robot_location in self.target_identifiers
            or state.person_beside_robot in self.target_identifiers
        )


@dataclass(frozen=True, kw_only=True)
class EntityFoundGoal(GoalAtom):
    """
    A search of the plan went to one of the entities.
    """

    entity_identifiers: frozenset[str]
    """
    The identifiers of the objects, or the names of the people, that count.
    """

    def is_reached(self, *, state: SymbolicState) -> bool:
        return any(
            discovery.found_identifiers[0] in self.entity_identifiers
            for discovery in state.discovered_objects | state.discovered_people
        )


@dataclass(frozen=True, kw_only=True)
class ObjectPlacedGoal(GoalAtom):
    """
    One of the objects rests on one of the places.
    """

    object_identifiers: frozenset[str]
    """
    The objects that count.
    """

    place_identifiers: frozenset[str]
    """
    The places that count.
    """

    def is_reached(self, *, state: SymbolicState) -> bool:
        return self.is_any_object_at(
            state=state,
            object_identifiers=self.object_identifiers,
            location_identifiers=self.place_identifiers,
        )


@dataclass(frozen=True, kw_only=True)
class ObjectDeliveredGoal(GoalAtom):
    """
    One of the objects was given to one of the people.
    """

    object_identifiers: frozenset[str]
    """
    The objects that count.
    """

    person_names: frozenset[str]
    """
    The people who count.
    """

    def is_reached(self, *, state: SymbolicState) -> bool:
        return self.is_any_object_at(
            state=state,
            object_identifiers=self.object_identifiers,
            location_identifiers=self.person_names,
        )


@dataclass(frozen=True, kw_only=True)
class ObjectCarriedGoal(GoalAtom):
    """
    The robot holds one of the objects at one of the locations.
    """

    object_identifiers: frozenset[str]
    """
    The objects that count.
    """

    location_identifiers: frozenset[str]
    """
    The rooms and places where the robot may stand.
    """

    def is_reached(self, *, state: SymbolicState) -> bool:
        return (
            state.held_object_identifier in self.object_identifiers
            and state.robot_location in self.location_identifiers
        )


@dataclass(frozen=True, kw_only=True)
class ContainerStateGoal(GoalAtom):
    """
    A container stands open or closed.
    """

    container_identifier: str
    """
    The place that opens.
    """

    is_open: bool
    """
    Whether the container has to stand open.
    """

    def is_reached(self, *, state: SymbolicState) -> bool:
        return (self.container_identifier in state.open_containers) == self.is_open


@dataclass(frozen=True, kw_only=True)
class SpeechDeliveredGoal(GoalAtom):
    """
    The robot said one of the texts to one of the listeners.
    """

    texts: frozenset[str]
    """
    The words or tokens that count, with the result in place of :attr:`SayToken.RESULT`.
    """

    listener_names: frozenset[str]
    """
    The people who count.
    """

    def is_reached(self, *, state: SymbolicState) -> bool:
        return any(
            record.listener_name in self.listener_names and record.text in self.texts
            for record in state.speech_log
        )


@dataclass(frozen=True, kw_only=True)
class QuestionAnsweredGoal(GoalAtom):
    """
    The robot answered the question of one of the people.
    """

    person_names: frozenset[str]
    """
    The people who count.
    """

    def is_reached(self, *, state: SymbolicState) -> bool:
        return not self.person_names.isdisjoint(state.answered_people)


@dataclass(frozen=True, kw_only=True)
class PersonEscortedGoal(GoalAtom):
    """
    The robot followed or guided one of the people.
    """

    person_names: frozenset[str]
    """
    The people who count.
    """

    action: PlanAction
    """
    Whether the robot follows or guides.
    """

    destination_identifiers: frozenset[str] | None = None
    """
    Where the escort has to end, or none if any destination counts.
    """

    def is_reached(self, *, state: SymbolicState) -> bool:
        return any(
            record.person_name in self.person_names
            and record.action is self.action
            and (
                self.destination_identifiers is None
                or record.destination in self.destination_identifiers
            )
            for record in state.escort_log
        )


@dataclass(frozen=True, kw_only=True)
class CommandGoal:
    """
    What one command asks for, in one or two stages that have to be reached in order.
    """

    stages: tuple[tuple[GoalAtom, ...], ...]
    """
    The facts of each stage, which hold together in one moment.
    """

    @classproperty
    def maximum_stage_count(cls) -> int:
        """
        The most stages one command has.
        """
        return 2

    def __post_init__(self) -> None:
        """
        :raises GoalSizeOutOfRange: If the command has no stage or too many.
        """
        if not 1 <= len(self.stages) <= self.maximum_stage_count:
            raise GoalSizeOutOfRange(
                goal_name=type(self).__name__,
                size=len(self.stages),
                maximum_size=self.maximum_stage_count,
            )

    @staticmethod
    def is_stage_reached(*, stage: tuple[GoalAtom, ...], state: SymbolicState) -> bool:
        """
        :param stage: The facts of one stage.
        :param state: One moment of an episode.
        :return: Whether every fact holds in that moment.
        """
        return all(atom.is_reached(state=state) for atom in stage)

    def is_reached_by(self, *, states: tuple[SymbolicState, ...]) -> bool:
        """
        :param states: The moment before the first step of the command, then the moment
            after each step.
        :return: Whether the first stage of two held at some moment and the last stage
            holds in the final moment, which comes after every other.
        """
        *earlier_stages, last_stage = self.stages
        return all(
            any(self.is_stage_reached(stage=stage, state=state) for state in states)
            for stage in earlier_stages
        ) and self.is_stage_reached(stage=last_stage, state=states[-1])


@dataclass(frozen=True, kw_only=True)
class InstructionGoal:
    """
    What a whole spoken instruction asks for, one goal per command.
    """

    commands: tuple[CommandGoal, ...]
    """
    The goals of the commands in the order they are spoken.
    """

    @classproperty
    def maximum_command_count(cls) -> int:
        """
        The most commands one instruction has.
        """
        return 3

    def __post_init__(self) -> None:
        """
        :raises GoalSizeOutOfRange: If the instruction has no command or too many.
        """
        if not 1 <= len(self.commands) <= self.maximum_command_count:
            raise GoalSizeOutOfRange(
                goal_name=type(self).__name__,
                size=len(self.commands),
                maximum_size=self.maximum_command_count,
            )

    @property
    def kept_open_container_identifiers(self) -> frozenset[str]:
        """
        The containers some goal asks to stand open.
        """
        return frozenset(
            atom.container_identifier
            for command in self.commands
            for stage in command.stages
            for atom in stage
            if isinstance(atom, ContainerStateGoal) and atom.is_open
        )


# %% verification
@dataclass(frozen=True, kw_only=True)
class VerificationReport(ABC):
    """
    What running a plan text against an instruction goal showed.
    """


@dataclass(frozen=True, kw_only=True)
class UnreadablePlan(VerificationReport):
    """
    The text is no plan of the plan language.
    """

    error: PlanLanguageError
    """
    Why the text cannot be read.
    """


@dataclass(frozen=True, kw_only=True)
class FailedStep(VerificationReport):
    """
    A step cannot run.
    """

    step_index: int
    """
    The position of the step among all steps of the plan, from zero.
    """

    failure: FailureKind
    """
    Why the step cannot run.
    """


@dataclass(frozen=True, kw_only=True)
class ContainersLeftOpen(VerificationReport):
    """
    Every step runs, but the plan opened containers and left them open without being
    asked to.
    """

    container_identifiers: frozenset[str]
    """
    The containers that stand open at the end.
    """


@dataclass(frozen=True, kw_only=True)
class CompletedPlan(VerificationReport):
    """
    Every step runs and the plan leaves no container open.
    """

    step_count: int
    """
    The number of steps of the plan.
    """

    reached_command_count: int
    """
    The number of commands whose goal the plan reaches.
    """

    command_count: int
    """
    The number of commands the instruction has.
    """

    @property
    def is_goal_reached(self) -> bool:
        """
        Whether the plan reaches the goal of every command.
        """
        return self.reached_command_count == self.command_count


@dataclass(kw_only=True)
class PlanVerifier:
    """
    Runs plan texts on the truth of a world and checks them against goals.
    """

    world_graph: WorldGraph
    """
    The world the plans run in.
    """

    @cached_property
    def engine(self) -> ActionTransitionEngine:
        """
        Runs the steps of a plan on what is really there.
        """
        return ActionTransitionEngine(
            world_graph=self.world_graph, oracle=TruthOracle()
        )

    def replay_commands(
        self,
        *,
        plan: InstructionPlan,
        state: SymbolicState,
        allowed_identifiers: frozenset[str],
    ) -> tuple[tuple[SymbolicState, ...], ...] | FailedStep:
        """
        :param plan: The plan to run.
        :param state: The moment before the first step.
        :param allowed_identifiers: The identifiers the plan may name, the operator
            included.
        :return: For each command the moment before its first step and the moment after
            each step, or the first step that cannot run.
        """
        command_states = []
        step_index = 0
        for command in plan.commands:
            states = [command_states[-1][-1] if command_states else state]
            for step in command.steps:
                outcome = self.engine.apply_step(
                    state=states[-1],
                    step=step,
                    allowed_identifiers=allowed_identifiers,
                )
                if isinstance(outcome, FailureKind):
                    return FailedStep(step_index=step_index, failure=outcome)
                states.append(outcome)
                step_index += 1
            command_states.append(tuple(states))
        return tuple(command_states)

    def verify_plan(
        self,
        *,
        plan_text: str,
        goal: InstructionGoal,
        state: SymbolicState,
        allowed_identifiers: frozenset[str],
    ) -> VerificationReport:
        """
        :param plan_text: Command plans separated by a blank line.
        :param goal: What the instruction asks for.
        :param state: The moment before the first step.
        :param allowed_identifiers: The identifiers the plan may name, the operator
            included.
        :return: The first thing that goes wrong, or how many command goals the plan
            reaches.
        """
        plan = InstructionPlan.read_python_text(text=plan_text)
        if isinstance(plan, PlanLanguageError):
            return UnreadablePlan(error=plan)
        command_states = self.replay_commands(
            plan=plan, state=state, allowed_identifiers=allowed_identifiers
        )
        if isinstance(command_states, FailedStep):
            return command_states
        left_open = (
            command_states[-1][-1].open_containers
            - state.open_containers
            - goal.kept_open_container_identifiers
        )
        if left_open:
            return ContainersLeftOpen(container_identifiers=left_open)
        return CompletedPlan(
            step_count=len(plan.steps),
            reached_command_count=sum(
                command_goal.is_reached_by(states=states)
                for command_goal, states in zip(goal.commands, command_states)
            ),
            command_count=len(goal.commands),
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
    The reward for any other step that cannot run.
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
            return (
                self.unrevealed_reward
                if report.failure in self.clairvoyance_failures
                else self.failed_step_reward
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
