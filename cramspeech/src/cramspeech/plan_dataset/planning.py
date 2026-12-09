"""
What an instruction asks for, whether a plan text gets it done, and the reward the plan
earns.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, fields, replace
from functools import cached_property
from heapq import heappop, heappush

from krrood.adapters.json_serializer import (
    DataclassJSONSerializer,
    SubclassJSONSerializer,
)
from krrood.patterns.classproperty import classproperty
from typing_extensions import Any, Self

from cramspeech.plan_dataset.domain import (
    ActionTransitionEngine,
    BeliefOracle,
    FailureKind,
    ObjectLocation,
    PersonState,
    SymbolicState,
    TruthOracle,
)
from cramspeech.plan_dataset.exceptions import GoalSizeOutOfRange, PlanLanguageError
from cramspeech.plan_dataset.plan_language import (
    AnswerQuestionStep,
    CloseStep,
    CommandPlan,
    CountObjectsStep,
    CountPeopleStep,
    FindObjectStep,
    FindOutStep,
    FindPersonStep,
    FollowStep,
    GiveStep,
    GuideStep,
    InstructionPlan,
    NavigateToLocationStep,
    NavigateToPersonStep,
    ObjectSuperlative,
    OpenStep,
    PersonFeature,
    PersonName,
    PickUpStep,
    PlaceStep,
    PlanAction,
    PlanStep,
    SayStep,
    SayToken,
)
from cramspeech.plan_dataset.world import ObjectNode, WorldGraph


# %% serialization
class NestedTupleJSONSerializer(SubclassJSONSerializer):
    """
    Writes every field of a frozen dataclass to JSON and reads back the tuples inside
    its tuple fields, which JSON keeps as lists.
    """

    def to_json(self, **kwargs: Any) -> dict[str, Any]:
        """
        Differs from :meth:`SubclassJSONSerializer.to_json` in writing every field.
        """
        return DataclassJSONSerializer.to_json(instance=self, **kwargs)

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs: Any) -> Self:
        """
        :param data: The fields as :meth:`to_json` writes them.
        :return: The instance, with tuples inside its tuple fields.
        """
        instance = DataclassJSONSerializer.from_json(data=data, clazz=cls, **kwargs)
        field_names = {dataclass_field.name for dataclass_field in fields(instance)}
        return replace(
            instance,
            **{
                name: tuple(
                    tuple(item) if isinstance(item, list) else item for item in value
                )
                for name, value in vars(instance).items()
                if name in field_names and isinstance(value, tuple)
            },
        )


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

    def minimum_remaining_steps(self, *, state: SymbolicState) -> int:
        """
        :param state: One moment of an episode.
        :return: The fewest steps after which the fact can hold, which never exceeds
            the steps that really are needed.
        """
        return 0 if self.is_reached(state=state) else 1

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
class ObjectMovedGoal(GoalAtom, ABC):
    """
    One of the objects ends up somewhere other than where the robot found it, which
    takes the robot at least a pick up and a release.
    """

    object_identifiers: frozenset[str]
    """
    The objects that count.
    """

    def minimum_remaining_steps(self, *, state: SymbolicState) -> int:
        """
        Differs from :meth:`GoalAtom.minimum_remaining_steps` in counting the pick up
        unless the robot holds one of the objects.
        """
        if self.is_reached(state=state):
            return 0
        return 1 if state.held_object_identifier in self.object_identifiers else 2


@dataclass(frozen=True, kw_only=True)
class ObjectPlacedGoal(ObjectMovedGoal):
    """
    One of the objects rests on one of the places.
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
class ObjectDeliveredGoal(ObjectMovedGoal):
    """
    One of the objects was given to one of the people.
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
class FeatureFoundOutGoal(GoalAtom):
    """
    The robot found out a feature of one of the people.
    """

    person_names: frozenset[str]
    """
    The people who count.
    """

    feature: PersonFeature
    """
    The feature.
    """

    def is_reached(self, *, state: SymbolicState) -> bool:
        return any(
            record.person_name in self.person_names and record.feature is self.feature
            for record in state.found_out_log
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


@dataclass(frozen=True, kw_only=True, order=True)
class CountRequest:
    """
    What a command asks the robot to count, and where. The planner counts nowhere else,
    since the map cannot tell it what a count will be.
    """

    location_identifier: str
    """
    The room or place where the robot counts.
    """

    words: str
    """
    The words for the objects or the description of the people to count.
    """


@dataclass(frozen=True, kw_only=True, order=True)
class ComparisonRequest:
    """
    What a command asks the robot to compare, and where. The planner compares nowhere
    else, since the map cannot tell it which object will win.
    """

    location_identifier: str
    """
    The room or place where the robot compares.
    """

    words: str
    """
    The words for the objects to compare.
    """

    superlative: ObjectSuperlative
    """
    The property the winning object has the most or the least of.
    """


@dataclass(frozen=True, kw_only=True)
class CommandVocabulary:
    """
    The words and places the instruction gives for one command, which are all a planner
    may name besides the operator and :attr:`SayToken.RESULT`.
    """

    location_identifiers: frozenset[str] = frozenset()
    """
    The rooms and places the command mentions.
    """

    object_names: frozenset[str] = frozenset()
    """
    The identifiers the map shows, or the words, for the objects the command mentions.
    """

    person_names: frozenset[str] = frozenset()
    """
    The names or descriptions of the people the command mentions.
    """

    features: frozenset[PersonFeature] = frozenset()
    """
    The features of people the command asks for.
    """

    object_counts: frozenset[CountRequest] = frozenset()
    """
    The objects the command asks to count.
    """

    people_counts: frozenset[CountRequest] = frozenset()
    """
    The people the command asks to count.
    """

    object_comparisons: frozenset[ComparisonRequest] = frozenset()
    """
    The objects the command asks to compare.
    """

    texts: frozenset[str] = frozenset()
    """
    The literal texts the command asks the robot to say.
    """

    def union(self, *, other: CommandVocabulary) -> CommandVocabulary:
        """
        :param other: More words and places of the same command.
        :return: Everything either vocabulary allows.
        """
        return CommandVocabulary(
            location_identifiers=self.location_identifiers | other.location_identifiers,
            object_names=self.object_names | other.object_names,
            person_names=self.person_names | other.person_names,
            features=self.features | other.features,
            object_counts=self.object_counts | other.object_counts,
            people_counts=self.people_counts | other.people_counts,
            object_comparisons=self.object_comparisons | other.object_comparisons,
            texts=self.texts | other.texts,
        )


@dataclass(frozen=True, kw_only=True)
class CommandGoal(NestedTupleJSONSerializer):
    """
    What one command asks for, in one or two stages that have to be reached in order.

    A planner learns the world only from the map and from the entities this goal
    assumes. Its atoms list the real identifiers and the assumed ones, and a speech atom
    lists :attr:`SayToken.RESULT` for a result, so no truth ever holds an assumption.
    """

    stages: tuple[tuple[GoalAtom, ...], ...]
    """
    The facts of each stage, which hold together in one moment.
    """

    assumed_objects: tuple[ObjectNode, ...] = ()
    """
    The objects the instruction describes that the map does not show, with placeholder
    identifiers, the place they are at and whether a container hides them.
    """

    assumed_people: tuple[PersonState, ...] = ()
    """
    The people the instruction describes, with a placeholder name unless it names them
    and only the described attributes set.
    """

    vocabulary: CommandVocabulary = field(default_factory=CommandVocabulary)
    """
    What a planner may name in the steps of this command.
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

    def add_assumptions(self, *, state: SymbolicState) -> SymbolicState:
        """
        :param state: One moment of a planner.
        :return: The moment with the assumed objects and people in the belief, which is
            all a planner reads.
        """
        locations = frozenset(
            ObjectLocation(
                object_identifier=item.identifier,
                location_identifier=item.place_identifier,
                is_enclosed=item.is_enclosed,
            )
            for item in self.assumed_objects
        )
        return replace(
            state,
            believed_object_locations=state.believed_object_locations | locations,
            believed_people=(*state.believed_people, *self.assumed_people),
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


# %% search
@dataclass(frozen=True, kw_only=True)
class SearchNode:
    """
    One place of the search: a moment and whether the earlier stage of the command was
    reached on the way to it.
    """

    state: SymbolicState
    """
    The moment.
    """

    is_earlier_stage_reached: bool
    """
    Whether the moment or one before it on the path reached the earlier stage, which is
    true from the start if the command has none.
    """


@dataclass(frozen=True, kw_only=True, order=True)
class SearchEntry:
    """
    A node waiting to be expanded, which sorts by the estimate of the cost of the whole
    plan through it, then by the cost so far, then by when it was queued.
    """

    estimated_total_cost: int
    """
    The cost so far plus the fewest steps that remain at least.
    """

    cost_so_far: int
    """
    The number of steps from the start to the node.
    """

    insertion_index: int
    """
    How many entries were queued before this one.
    """

    node: SearchNode = field(compare=False)
    """
    The node to expand.
    """

    steps: tuple[PlanStep, ...] = field(compare=False)
    """
    The steps from the start to the node.
    """


@dataclass(frozen=True, kw_only=True)
class CommandSearchResult:
    """
    The shortest plan for one command.
    """

    plan: CommandPlan
    """
    The steps of the command.
    """

    final_state: SymbolicState
    """
    The moment after the last step.
    """


@dataclass(kw_only=True)
class CommandSearch:
    """
    Searches for the shortest plan of one command from a moment, one step costing one.
    """

    goal: CommandGoal
    """
    What the command asks for.
    """

    engine: ActionTransitionEngine
    """
    Runs the steps on what the planner believes.
    """

    start_state: SymbolicState
    """
    The moment before the first step.
    """

    allowed_identifiers: frozenset[str]
    """
    The identifiers the plan may name, the operator included.
    """

    kept_open_identifiers: frozenset[str]
    """
    The containers the instruction asks to stand open at the end.
    """

    maximum_expanded_states: int
    """
    How many nodes the search expands before it gives up.
    """

    @cached_property
    def location_identifiers(self) -> tuple[str, ...]:
        """
        The locations the command mentions, in a fixed order.
        """
        return tuple(sorted(self.goal.vocabulary.location_identifiers))

    @cached_property
    def object_names(self) -> tuple[str, ...]:
        """
        The objects the command mentions, in a fixed order.
        """
        return tuple(sorted(self.goal.vocabulary.object_names))

    @cached_property
    def object_counts(self) -> tuple[CountRequest, ...]:
        """
        The objects the command asks to count, in a fixed order.
        """
        return tuple(sorted(self.goal.vocabulary.object_counts))

    @cached_property
    def people_counts(self) -> tuple[CountRequest, ...]:
        """
        The people the command asks to count, in a fixed order.
        """
        return tuple(sorted(self.goal.vocabulary.people_counts))

    @cached_property
    def object_comparisons(self) -> tuple[ComparisonRequest, ...]:
        """
        The objects the command asks to compare, in a fixed order.
        """
        return tuple(sorted(self.goal.vocabulary.object_comparisons))

    @cached_property
    def described_person_names(self) -> tuple[str, ...]:
        """
        The people the command mentions, in a fixed order. Only they are looked for and
        asked, since the belief answers a question about anyone with a result.
        """
        return tuple(sorted(self.goal.vocabulary.person_names))

    @cached_property
    def person_names(self) -> tuple[str, ...]:
        """
        The people the command mentions and the operator, in a fixed order.
        """
        return tuple(sorted(self.goal.vocabulary.person_names | {PersonName.OPERATOR}))

    @cached_property
    def features(self) -> tuple[PersonFeature, ...]:
        """
        The features the command asks for, in a fixed order.
        """
        return tuple(sorted(self.goal.vocabulary.features))

    @cached_property
    def texts(self) -> tuple[str, ...]:
        """
        The texts the command mentions and the result, in a fixed order.
        """
        return tuple(sorted(self.goal.vocabulary.texts | {SayToken.RESULT}))

    @cached_property
    def goal_atoms(self) -> tuple[GoalAtom, ...]:
        """
        The facts of every stage of the command. Steps that act on people, such as
        following or answering, are tried only if one of them asks for it, so that a
        plan never moves or addresses a person for a shortcut.
        """
        return tuple(atom for stage in self.goal.stages for atom in stage)

    @cached_property
    def escort_actions(self) -> frozenset[PlanAction]:
        """
        Whether the command asks to follow, to guide, or both.
        """
        return frozenset(
            atom.action
            for atom in self.goal_atoms
            if isinstance(atom, PersonEscortedGoal)
        )

    @cached_property
    def answers_questions(self) -> bool:
        """
        Whether the command asks to answer a question.
        """
        return any(isinstance(atom, QuestionAnsweredGoal) for atom in self.goal_atoms)

    def candidate_steps(self, *, state: SymbolicState) -> tuple[PlanStep, ...]:
        """
        :param state: The moment before the step.
        :return: Every step the vocabulary of the command allows, whether or not it can
            run, in a fixed order.
        """
        here = state.robot_location
        return (
            *(
                NavigateToLocationStep(location_name=location)
                for location in self.location_identifiers
                if location != here
            ),
            *(NavigateToPersonStep(person_name=person) for person in self.person_names),
            OpenStep(location_name=here),
            CloseStep(location_name=here),
            *(FindObjectStep(object_name=name) for name in self.object_names),
            *(
                FindObjectStep(
                    object_name=request.words, superlative=request.superlative
                )
                for request in self.object_comparisons
                if request.location_identifier == here
            ),
            *(
                CountObjectsStep(object_name=request.words)
                for request in self.object_counts
                if request.location_identifier == here
            ),
            *(
                FindPersonStep(person_descriptor=name)
                for name in self.described_person_names
            ),
            *(
                CountPeopleStep(person_descriptor=request.words)
                for request in self.people_counts
                if request.location_identifier == here
            ),
            *(PickUpStep(object_name=name) for name in self.object_names),
            *(
                PlaceStep(object_name=name, location_name=here)
                for name in self.object_names
            ),
            *(
                GiveStep(object_name=name, person_name=person)
                for name in self.object_names
                for person in self.person_names
            ),
            *(
                FindOutStep(person_name=person, feature=feature)
                for person in self.described_person_names
                for feature in self.features
            ),
            *(SayStep(text=text) for text in self.texts),
            *(
                AnswerQuestionStep(person_name=person)
                for person in self.person_names
                if self.answers_questions
            ),
            *(
                FollowStep(person_name=person, destination=location)
                for person in self.person_names
                for location in (None, *self.location_identifiers)
                if PlanAction.FOLLOW in self.escort_actions
            ),
            *(
                GuideStep(person_name=person, destination=location)
                for person in self.person_names
                for location in self.location_identifiers
                if PlanAction.GUIDE in self.escort_actions
            ),
        )

    def containers_to_close(self, *, state: SymbolicState) -> frozenset[str]:
        """
        :param state: One moment of the search.
        :return: The containers the command opened that the instruction does not keep
            open.
        """
        return (
            state.open_containers
            - self.start_state.open_containers
            - self.kept_open_identifiers
        )

    def is_earlier_stage_reached(self, *, state: SymbolicState) -> bool:
        """
        :param state: One moment of the search.
        :return: Whether every stage before the last holds in it.
        """
        return all(
            self.goal.is_stage_reached(stage=stage, state=state)
            for stage in self.goal.stages[:-1]
        )

    def is_goal(self, *, node: SearchNode) -> bool:
        """
        :param node: A node of the search.
        :return: Whether the command is done at the node, with every container it
            opened closed again unless the instruction keeps it open.
        """
        return (
            node.is_earlier_stage_reached
            and self.goal.is_stage_reached(stage=self.goal.stages[-1], state=node.state)
            and not self.containers_to_close(state=node.state)
        )

    def estimate_remaining_steps(self, *, node: SearchNode) -> int:
        """
        :param node: A node of the search.
        :return: The fewest steps that remain at least, which never exceeds the steps
            that really are needed.
        """
        pending_stages = (
            self.goal.stages[-1:] if node.is_earlier_stage_reached else self.goal.stages
        )
        return max(
            [
                len(self.containers_to_close(state=node.state)),
                *(
                    atom.minimum_remaining_steps(state=node.state)
                    for stage in pending_stages
                    for atom in stage
                ),
            ]
        )

    def find_plan(self) -> CommandSearchResult | None:
        """
        :return: The shortest plan, or none if the queue runs empty or the search
            expands more nodes than it may.
        """
        start = SearchNode(
            state=self.start_state,
            is_earlier_stage_reached=self.is_earlier_stage_reached(
                state=self.start_state
            ),
        )
        queue = [
            SearchEntry(
                estimated_total_cost=self.estimate_remaining_steps(node=start),
                cost_so_far=0,
                insertion_index=0,
                node=start,
                steps=(),
            )
        ]
        cheapest_cost = {start: 0}
        queued_count = 1
        expanded_count = 0
        while queue and expanded_count < self.maximum_expanded_states:
            entry = heappop(queue)
            if entry.cost_so_far > cheapest_cost[entry.node]:
                continue
            if self.is_goal(node=entry.node):
                return CommandSearchResult(
                    plan=CommandPlan(steps=entry.steps),
                    final_state=entry.node.state,
                )
            expanded_count += 1
            for step in self.candidate_steps(state=entry.node.state):
                outcome = self.engine.apply_step(
                    state=entry.node.state,
                    step=step,
                    allowed_identifiers=self.allowed_identifiers,
                )
                if isinstance(outcome, FailureKind):
                    continue
                successor = SearchNode(
                    state=outcome,
                    is_earlier_stage_reached=entry.node.is_earlier_stage_reached
                    or self.is_earlier_stage_reached(state=outcome),
                )
                cost = entry.cost_so_far + 1
                if cheapest_cost.get(successor, cost + 1) <= cost:
                    continue
                cheapest_cost[successor] = cost
                heappush(
                    queue,
                    SearchEntry(
                        estimated_total_cost=cost
                        + self.estimate_remaining_steps(node=successor),
                        cost_so_far=cost,
                        insertion_index=queued_count,
                        node=successor,
                        steps=(*entry.steps, step),
                    ),
                )
                queued_count += 1
        return None


@dataclass(kw_only=True)
class AStarPlanner:
    """
    Finds the shortest plan for each command of an instruction while knowing only the
    map and what the instruction describes.
    """

    world_graph: WorldGraph
    """
    The world of the episode, of which the planner uses the map.
    """

    maximum_expanded_states: int = 20000
    """
    How many nodes the search of one command expands before it gives up.
    """

    def plan_instruction(
        self,
        *,
        goal: InstructionGoal,
        state: SymbolicState,
        allowed_identifiers: frozenset[str],
    ) -> InstructionPlan | None:
        """
        :param goal: What the instruction asks for.
        :param state: The moment before the first step, of which only the belief is
            used.
        :param allowed_identifiers: The identifiers the plan may name, the operator
            included.
        :return: The shortest plan of each command, each starting where the one before
            ended, or none if some command has no plan within the limit.
        """
        current = state
        assumed_objects: tuple[ObjectNode, ...] = ()
        command_plans = []
        for command in goal.commands:
            assumed_objects = (*assumed_objects, *command.assumed_objects)
            result = CommandSearch(
                goal=command,
                engine=ActionTransitionEngine(
                    world_graph=replace(
                        self.world_graph,
                        objects=(*self.world_graph.objects, *assumed_objects),
                    ),
                    oracle=BeliefOracle(),
                ),
                start_state=command.add_assumptions(state=current),
                allowed_identifiers=allowed_identifiers,
                kept_open_identifiers=goal.kept_open_container_identifiers,
                maximum_expanded_states=self.maximum_expanded_states,
            ).find_plan()
            if result is None:
                return None
            command_plans.append(result.plan)
            current = result.final_state
        return InstructionPlan(commands=tuple(command_plans))
