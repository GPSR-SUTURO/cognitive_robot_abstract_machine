"""
Goals of instructions, the verdict on a plan text against them, and the reward of the
verdict.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from cramspeech.plan_dataset.domain import (
    ActionTransitionEngine,
    BeliefOracle,
    FailureKind,
    GuestName,
    PersonGesture,
    PersonState,
    SymbolicState,
)
from cramspeech.plan_dataset.exceptions import (
    GoalSizeOutOfRange,
    MalformedPlanStatement,
)
from cramspeech.plan_dataset.plan_language import (
    ObjectSuperlative,
    PersonFeature,
    PersonName,
    PlanAction,
    SayToken,
)
from cramspeech.plan_dataset.planning import (
    AStarPlanner,
    CommandGoal,
    CommandSearch,
    CommandVocabulary,
    ComparisonRequest,
    CompletedPlan,
    CountRequest,
    ContainersLeftOpen,
    ContainerStateGoal,
    EntityFoundGoal,
    FailedStep,
    FeatureFoundOutGoal,
    GoalAtom,
    InstructionGoal,
    ObjectCarriedGoal,
    ObjectDeliveredGoal,
    ObjectPlacedGoal,
    PersonEscortedGoal,
    PlanRewardScorer,
    PlanVerifier,
    QuestionAnsweredGoal,
    RobotAtGoal,
    SearchNode,
    SpeechDeliveredGoal,
    UnreadablePlan,
    VerificationReport,
)
from cramspeech.plan_dataset.world import ObjectNode, WorldGraph

from .conftest import reveal_everything


# %% helpers
@pytest.fixture
def plan_verifier(world_graph: WorldGraph) -> PlanVerifier:
    """
    :return: Runs plan texts in the shared world.
    """
    return PlanVerifier(world_graph=world_graph)


@pytest.fixture
def allowed_identifiers(world_graph: WorldGraph) -> frozenset[str]:
    """
    :return: Every identifier of the shared world and the operator.
    """
    return reveal_everything(world_graph=world_graph)


def write_plan(*lines: str) -> str:
    """
    :param lines: The calls of a plan, one for each line.
    :return: The plan text, with a blank line between command blocks given as empty
        lines.
    """
    return "\n".join(lines)


def goal_of(*atoms: GoalAtom) -> InstructionGoal:
    """
    :param atoms: Facts that have to hold together at the end of the only command.
    :return: The goal of an instruction with one command and one stage.
    """
    return InstructionGoal(commands=(CommandGoal(stages=(atoms,)),))


def names(*identifiers: str) -> frozenset[str]:
    """
    :param identifiers: Identifiers or names.
    :return: The set that holds them.
    """
    return frozenset(identifiers)


def verify_single_command(
    *,
    plan_verifier: PlanVerifier,
    allowed_identifiers: frozenset[str],
    state: SymbolicState,
    atom: GoalAtom,
    plan_text: str,
) -> VerificationReport:
    """
    :return: The verdict on the plan text against a goal of the one atom.
    """
    return plan_verifier.verify_plan(
        plan_text=plan_text,
        goal=goal_of(atom),
        state=state,
        allowed_identifiers=allowed_identifiers,
    )


def completed_single_command(*, plan_text: str, is_reached: bool) -> CompletedPlan:
    """
    :return: The verdict on a plan with one step for each line of the text, against a
        goal of one command.
    """
    return CompletedPlan(
        step_count=len(plan_text.splitlines()),
        reached_command_count=int(is_reached),
        command_count=1,
    )


# %% atoms
@pytest.mark.parametrize(
    ("atom", "plan_text", "is_reached"),
    [
        pytest.param(
            RobotAtGoal(target_identifiers=names("desk_1", "bedroom_1")),
            write_plan('navigate(location="bedroom_1")'),
            True,
            id="robot at a target location",
        ),
        pytest.param(
            RobotAtGoal(target_identifiers=names("desk_1", "bedroom_1")),
            write_plan('navigate(location="kitchen_1")'),
            False,
            id="robot at another location",
        ),
        pytest.param(
            RobotAtGoal(target_identifiers=names(PersonName.OPERATOR)),
            write_plan('navigate(person="operator")'),
            True,
            id="robot beside a target person",
        ),
        pytest.param(
            RobotAtGoal(target_identifiers=names(PersonName.OPERATOR)),
            write_plan('navigate(location="bedroom_1")'),
            False,
            id="robot in the room of the person but beside nobody",
        ),
        pytest.param(
            EntityFoundGoal(entity_identifiers=names("apple_1")),
            write_plan('navigate(location="side_table_1")', 'find(object="apple")'),
            True,
            id="search found a target object",
        ),
        pytest.param(
            EntityFoundGoal(entity_identifiers=names("apple_1")),
            write_plan('navigate(location="side_table_1")', 'find(object="knife")'),
            False,
            id="search found another object",
        ),
        pytest.param(
            ObjectPlacedGoal(
                object_identifiers=names("apple_1"), place_identifiers=names("desk_1")
            ),
            write_plan(
                'navigate(location="side_table_1")',
                'pick_up(object="apple_1")',
                'navigate(location="desk_1")',
                'place(object="apple_1", location="desk_1")',
            ),
            True,
            id="object placed on a target place",
        ),
        pytest.param(
            ObjectPlacedGoal(
                object_identifiers=names("apple_1"), place_identifiers=names("desk_1")
            ),
            write_plan(
                'navigate(location="side_table_1")',
                'pick_up(object="apple_1")',
                'place(object="apple_1", location="side_table_1")',
            ),
            False,
            id="object put back where it was",
        ),
        pytest.param(
            ObjectDeliveredGoal(
                object_identifiers=names("apple_1"),
                person_names=names(PersonName.OPERATOR),
            ),
            write_plan(
                'navigate(location="side_table_1")',
                'pick_up(object="apple_1")',
                'navigate(person="operator")',
                'give(object="apple_1", person="operator")',
            ),
            True,
            id="object given to a target person",
        ),
        pytest.param(
            ObjectDeliveredGoal(
                object_identifiers=names("apple_1"),
                person_names=names(PersonName.OPERATOR),
            ),
            write_plan(
                'navigate(location="side_table_1")',
                'pick_up(object="apple_1")',
                'navigate(location="desk_1")',
                'place(object="apple_1", location="desk_1")',
            ),
            False,
            id="object put down instead of given",
        ),
        pytest.param(
            ObjectCarriedGoal(
                object_identifiers=names("apple_1"),
                location_identifiers=names("bedroom_1"),
            ),
            write_plan(
                'navigate(location="side_table_1")',
                'pick_up(object="apple_1")',
                'navigate(location="bedroom_1")',
            ),
            True,
            id="target object held at a target location",
        ),
        pytest.param(
            ObjectCarriedGoal(
                object_identifiers=names("apple_1"),
                location_identifiers=names("bedroom_1"),
            ),
            write_plan(
                'navigate(location="side_table_1")', 'pick_up(object="apple_1")'
            ),
            False,
            id="target object held at another location",
        ),
        pytest.param(
            ContainerStateGoal(container_identifier="fridge_1", is_open=True),
            write_plan('navigate(location="fridge_1")', 'open(location="fridge_1")'),
            True,
            id="container opened",
        ),
        pytest.param(
            ContainerStateGoal(container_identifier="fridge_1", is_open=True),
            write_plan('navigate(location="fridge_1")'),
            False,
            id="container left closed",
        ),
        pytest.param(
            SpeechDeliveredGoal(
                texts=names("hello"), listener_names=names(PersonName.OPERATOR)
            ),
            write_plan('navigate(person="operator")', 'say(text="hello")'),
            True,
            id="target text said to a target listener",
        ),
        pytest.param(
            SpeechDeliveredGoal(
                texts=names("hello"), listener_names=names(PersonName.OPERATOR)
            ),
            write_plan('navigate(person="operator")', 'say(text="goodbye")'),
            False,
            id="another text said",
        ),
        pytest.param(
            SpeechDeliveredGoal(
                texts=names("1"), listener_names=names(PersonName.OPERATOR)
            ),
            write_plan(
                'navigate(person="operator")',
                'count(object="fruit")',
                'say(text="<result>")',
            ),
            True,
            id="result said in place of the token",
        ),
        pytest.param(
            QuestionAnsweredGoal(person_names=names(PersonName.OPERATOR)),
            write_plan(
                'navigate(person="operator")', 'answer_question(person="operator")'
            ),
            True,
            id="question answered",
        ),
        pytest.param(
            QuestionAnsweredGoal(person_names=names(PersonName.OPERATOR)),
            write_plan('navigate(person="operator")'),
            False,
            id="question not answered",
        ),
        pytest.param(
            QuestionAnsweredGoal(person_names=names(GuestName.ANGEL)),
            write_plan(
                'navigate(person="operator")', 'answer_question(person="operator")'
            ),
            False,
            id="question of another person answered",
        ),
        pytest.param(
            SpeechDeliveredGoal(
                texts=names("hello"), listener_names=names(GuestName.ANGEL)
            ),
            write_plan('navigate(person="operator")', 'say(text="hello")'),
            False,
            id="target text said to another listener",
        ),
        pytest.param(
            ObjectCarriedGoal(
                object_identifiers=names("apple_1"),
                location_identifiers=names("side_table_1"),
            ),
            write_plan(
                'navigate(location="side_table_1")', 'pick_up(object="knife_1")'
            ),
            False,
            id="another object held at a target location",
        ),
        pytest.param(
            EntityFoundGoal(entity_identifiers=names("tomato_1")),
            write_plan(
                'navigate(location="fridge_1")',
                'open(location="fridge_1")',
                'navigate(location="kitchen_1")',
                'find(object="food")',
                'navigate(location="fridge_1")',
                'close(location="fridge_1")',
            ),
            False,
            id="search went to another object before the target",
        ),
    ],
)
def test_atom_is_reached_exactly_when_its_fact_holds(
    plan_verifier: PlanVerifier,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
    atom: GoalAtom,
    plan_text: str,
    is_reached: bool,
) -> None:
    """
    The robot starts in the kitchen with an empty hand, and the verdict counts one
    reached command if the fact holds at the end of the plan.
    """
    report = verify_single_command(
        plan_verifier=plan_verifier,
        allowed_identifiers=allowed_identifiers,
        state=start_state,
        atom=atom,
        plan_text=plan_text,
    )

    assert report == completed_single_command(
        plan_text=plan_text, is_reached=is_reached
    )


def test_closed_container_goal_is_missed_while_the_container_stays_open(
    plan_verifier: PlanVerifier,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
) -> None:
    """
    A fridge that was open at the start and is not closed is no plan failure, and the
    goal of a closed fridge is reached once the plan closes it.
    """
    open_fridge = replace(start_state, open_containers=names("fridge_1"))
    atom = ContainerStateGoal(container_identifier="fridge_1", is_open=False)
    not_closing = write_plan('navigate(location="fridge_1")')
    closing = write_plan('navigate(location="fridge_1")', 'close(location="fridge_1")')

    missed = verify_single_command(
        plan_verifier=plan_verifier,
        allowed_identifiers=allowed_identifiers,
        state=open_fridge,
        atom=atom,
        plan_text=not_closing,
    )
    reached = verify_single_command(
        plan_verifier=plan_verifier,
        allowed_identifiers=allowed_identifiers,
        state=open_fridge,
        atom=atom,
        plan_text=closing,
    )

    assert missed == completed_single_command(plan_text=not_closing, is_reached=False)
    assert reached == completed_single_command(plan_text=closing, is_reached=True)


@pytest.mark.parametrize(
    ("atom", "is_reached"),
    [
        pytest.param(
            PersonEscortedGoal(
                person_names=names(GuestName.JANE),
                action=PlanAction.GUIDE,
                destination_identifiers=names("bedroom_1"),
            ),
            True,
            id="guided to a target destination",
        ),
        pytest.param(
            PersonEscortedGoal(
                person_names=names(GuestName.JANE), action=PlanAction.GUIDE
            ),
            True,
            id="guided anywhere",
        ),
        pytest.param(
            PersonEscortedGoal(
                person_names=names(GuestName.JANE),
                action=PlanAction.GUIDE,
                destination_identifiers=names("kitchen_1"),
            ),
            False,
            id="guided to another destination",
        ),
        pytest.param(
            PersonEscortedGoal(
                person_names=names(GuestName.JANE), action=PlanAction.FOLLOW
            ),
            False,
            id="guided instead of followed",
        ),
        pytest.param(
            PersonEscortedGoal(
                person_names=names(GuestName.AXEL), action=PlanAction.GUIDE
            ),
            False,
            id="another person guided",
        ),
    ],
)
def test_escort_atom_is_reached_exactly_when_its_fact_holds(
    plan_verifier: PlanVerifier,
    allowed_identifiers: frozenset[str],
    guest_state: SymbolicState,
    atom: GoalAtom,
    is_reached: bool,
) -> None:
    """
    The robot finds Jane in the kitchen and guides her to the bedroom.
    """
    plan_text = write_plan(
        'find(person="person wearing an orange coat")',
        'guide(person="person wearing an orange coat", destination="bedroom_1")',
    )

    report = verify_single_command(
        plan_verifier=plan_verifier,
        allowed_identifiers=allowed_identifiers,
        state=guest_state,
        atom=atom,
        plan_text=plan_text,
    )

    assert report == completed_single_command(
        plan_text=plan_text, is_reached=is_reached
    )


@pytest.mark.parametrize(
    ("atom", "is_reached"),
    [
        pytest.param(
            FeatureFoundOutGoal(
                person_names=names(GuestName.JANE), feature=PersonFeature.POSE
            ),
            True,
            id="pose of the person",
        ),
        pytest.param(
            FeatureFoundOutGoal(
                person_names=names(GuestName.JANE), feature=PersonFeature.NAME
            ),
            False,
            id="another feature",
        ),
        pytest.param(
            FeatureFoundOutGoal(
                person_names=names(GuestName.ANGEL), feature=PersonFeature.POSE
            ),
            False,
            id="pose of another person",
        ),
    ],
)
def test_feature_atom_is_reached_exactly_when_its_fact_holds(
    plan_verifier: PlanVerifier,
    allowed_identifiers: frozenset[str],
    guest_state: SymbolicState,
    atom: GoalAtom,
    is_reached: bool,
) -> None:
    """
    The robot finds Jane in the kitchen and finds out her pose.
    """
    plan_text = write_plan(
        'find(person="person wearing an orange coat")',
        'find_out(person="person wearing an orange coat", feature="pose")',
    )

    report = verify_single_command(
        plan_verifier=plan_verifier,
        allowed_identifiers=allowed_identifiers,
        state=guest_state,
        atom=atom,
        plan_text=plan_text,
    )

    assert report == completed_single_command(
        plan_text=plan_text, is_reached=is_reached
    )


def test_search_that_found_a_target_person_reaches_the_goal(
    plan_verifier: PlanVerifier,
    allowed_identifiers: frozenset[str],
    guest_state: SymbolicState,
) -> None:
    """
    Jane, found by her clothing in the kitchen, is the person the instruction asked for.
    """
    plan_text = write_plan('find(person="person wearing an orange coat")')

    report = verify_single_command(
        plan_verifier=plan_verifier,
        allowed_identifiers=allowed_identifiers,
        state=guest_state,
        atom=EntityFoundGoal(entity_identifiers=names(GuestName.JANE)),
        plan_text=plan_text,
    )

    assert report == completed_single_command(plan_text=plan_text, is_reached=True)


# %% stages
@pytest.mark.parametrize(
    ("plan_text", "is_reached"),
    [
        pytest.param(
            write_plan(
                'navigate(location="side_table_1")', 'navigate(location="desk_1")'
            ),
            True,
            id="stages in order",
        ),
        pytest.param(
            write_plan(
                'navigate(location="desk_1")', 'navigate(location="side_table_1")'
            ),
            False,
            id="second stage first",
        ),
        pytest.param(
            write_plan(
                'navigate(location="side_table_1")',
                'navigate(location="desk_1")',
                'navigate(location="kitchen_1")',
            ),
            False,
            id="last stage lost again",
        ),
        pytest.param(
            write_plan('navigate(location="desk_1")'), False, id="first stage skipped"
        ),
    ],
)
def test_stages_are_reached_in_order(
    plan_verifier: PlanVerifier,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
    plan_text: str,
    is_reached: bool,
) -> None:
    """
    The first stage has to hold at some moment, and the last stage in the final moment.
    """
    goal = InstructionGoal(
        commands=(
            CommandGoal(
                stages=(
                    (RobotAtGoal(target_identifiers=names("side_table_1")),),
                    (RobotAtGoal(target_identifiers=names("desk_1")),),
                )
            ),
        )
    )

    report = plan_verifier.verify_plan(
        plan_text=plan_text,
        goal=goal,
        state=start_state,
        allowed_identifiers=allowed_identifiers,
    )

    assert report == completed_single_command(
        plan_text=plan_text, is_reached=is_reached
    )


@pytest.mark.parametrize("stages", [(), ((),) * 3], ids=["no stage", "three stages"])
def test_command_goal_with_too_few_or_too_many_stages_raises(
    stages: tuple[tuple[GoalAtom, ...], ...],
) -> None:
    """
    A command has one or two stages.
    """
    with pytest.raises(GoalSizeOutOfRange):
        CommandGoal(stages=stages)


@pytest.mark.parametrize("command_count", [0, 4])
def test_instruction_goal_with_too_few_or_too_many_commands_raises(
    command_count: int,
) -> None:
    """
    An instruction has one to three commands.
    """
    command = CommandGoal(stages=((),))

    with pytest.raises(GoalSizeOutOfRange):
        InstructionGoal(commands=(command,) * command_count)


# %% reports
@pytest.fixture
def pickup_from_fridge_steps() -> list[str]:
    """
    :return: Calls that open the fridge and take the tomato out of it.
    """
    return [
        'navigate(location="fridge_1")',
        'open(location="fridge_1")',
        'find(object="tomato")',
        'pick_up(object="tomato")',
    ]


@pytest.fixture
def handover_steps() -> list[str]:
    """
    :return: Calls that give the held tomato to the operator.
    """
    return [
        'navigate(person="operator")',
        'give(object="tomato", person="operator")',
    ]


@pytest.fixture
def tomato_delivered() -> GoalAtom:
    """
    :return: The tomato is with the operator.
    """
    return ObjectDeliveredGoal(
        object_identifiers=names("tomato_1"), person_names=names(PersonName.OPERATOR)
    )


@pytest.mark.parametrize(
    "plan_text", ["not a plan", ""], ids=["no calls", "empty text"]
)
def test_text_that_is_no_plan_is_unreadable(
    plan_verifier: PlanVerifier,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
    plan_text: str,
) -> None:
    """
    The report holds the error of reading the text.
    """
    report = verify_single_command(
        plan_verifier=plan_verifier,
        allowed_identifiers=allowed_identifiers,
        state=start_state,
        atom=RobotAtGoal(target_identifiers=names("kitchen_1")),
        plan_text=plan_text,
    )

    assert report == UnreadablePlan(
        error=MalformedPlanStatement(statement_text=plan_text)
    )


def test_failing_step_is_named_by_its_position_in_the_whole_plan(
    plan_verifier: PlanVerifier,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
) -> None:
    """
    The robot cannot open the fridge from the table, in the first step of the second
    command.
    """
    plan_text = write_plan(
        'navigate(location="side_table_1")',
        'pick_up(object="apple_1")',
        "",
        'open(location="fridge_1")',
    )

    report = verify_single_command(
        plan_verifier=plan_verifier,
        allowed_identifiers=allowed_identifiers,
        state=start_state,
        atom=RobotAtGoal(target_identifiers=names("kitchen_1")),
        plan_text=plan_text,
    )

    assert report == FailedStep(step_index=2, failure=FailureKind.WRONG_LOCATION)


def test_container_the_plan_opens_and_leaves_open_is_reported(
    plan_verifier: PlanVerifier,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
    pickup_from_fridge_steps: list[str],
    handover_steps: list[str],
    tomato_delivered: GoalAtom,
) -> None:
    """
    The goal is reached, but the fridge stays open.
    """
    report = verify_single_command(
        plan_verifier=plan_verifier,
        allowed_identifiers=allowed_identifiers,
        state=start_state,
        atom=tomato_delivered,
        plan_text=write_plan(*pickup_from_fridge_steps, *handover_steps),
    )

    assert report == ContainersLeftOpen(container_identifiers=names("fridge_1"))


def test_container_a_goal_keeps_open_is_not_reported(
    plan_verifier: PlanVerifier,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
    pickup_from_fridge_steps: list[str],
    handover_steps: list[str],
    tomato_delivered: GoalAtom,
) -> None:
    """
    The instruction asks to leave the fridge open.
    """
    plan_text = write_plan(*pickup_from_fridge_steps, *handover_steps)

    report = verify_single_command(
        plan_verifier=plan_verifier,
        allowed_identifiers=allowed_identifiers,
        state=start_state,
        atom=ContainerStateGoal(container_identifier="fridge_1", is_open=True),
        plan_text=plan_text,
    )

    assert report == completed_single_command(plan_text=plan_text, is_reached=True)


def test_container_a_goal_keeps_closed_is_reported_when_left_open(
    plan_verifier: PlanVerifier,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
    pickup_from_fridge_steps: list[str],
    handover_steps: list[str],
    tomato_delivered: GoalAtom,
) -> None:
    """
    Only a goal that asks for the fridge to stand open keeps it from being reported.
    """
    report = plan_verifier.verify_plan(
        plan_text=write_plan(*pickup_from_fridge_steps, *handover_steps),
        goal=goal_of(
            tomato_delivered,
            ContainerStateGoal(container_identifier="fridge_1", is_open=False),
        ),
        state=start_state,
        allowed_identifiers=allowed_identifiers,
    )

    assert report == ContainersLeftOpen(container_identifiers=names("fridge_1"))


def test_container_that_was_open_at_the_start_is_not_reported(
    plan_verifier: PlanVerifier,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
    tomato_delivered: GoalAtom,
) -> None:
    """
    The plan did not open the fridge, so it need not close it.
    """
    plan_text = write_plan(
        'navigate(location="fridge_1")',
        'find(object="tomato")',
        'pick_up(object="tomato")',
        'navigate(person="operator")',
        'give(object="tomato", person="operator")',
    )

    report = verify_single_command(
        plan_verifier=plan_verifier,
        allowed_identifiers=allowed_identifiers,
        state=replace(start_state, open_containers=names("fridge_1")),
        atom=tomato_delivered,
        plan_text=plan_text,
    )

    assert report == completed_single_command(plan_text=plan_text, is_reached=True)


@pytest.mark.parametrize(
    ("goal_object", "is_reached"),
    [
        pytest.param("tomato_1", True, id="goal reached"),
        pytest.param("apple_1", False, id="command missed"),
    ],
)
def test_plan_that_runs_and_closes_everything_is_completed(
    plan_verifier: PlanVerifier,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
    pickup_from_fridge_steps: list[str],
    handover_steps: list[str],
    goal_object: str,
    is_reached: bool,
) -> None:
    """
    The robot closes the fridge before it hands the tomato over.
    """
    plan_text = write_plan(
        *pickup_from_fridge_steps, 'close(location="fridge_1")', *handover_steps
    )

    report = verify_single_command(
        plan_verifier=plan_verifier,
        allowed_identifiers=allowed_identifiers,
        state=start_state,
        atom=ObjectDeliveredGoal(
            object_identifiers=names(goal_object),
            person_names=names(PersonName.OPERATOR),
        ),
        plan_text=plan_text,
    )

    assert report == completed_single_command(
        plan_text=plan_text, is_reached=is_reached
    )


def test_command_goal_without_a_command_block_is_not_reached(
    plan_verifier: PlanVerifier,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
) -> None:
    """
    The plan has one block and reaches the first of two command goals.
    """
    plan_text = write_plan('navigate(location="desk_1")')
    goal = InstructionGoal(
        commands=(
            CommandGoal(stages=((RobotAtGoal(target_identifiers=names("desk_1")),),)),
            CommandGoal(stages=((RobotAtGoal(target_identifiers=names("desk_1")),),)),
        )
    )

    report = plan_verifier.verify_plan(
        plan_text=plan_text,
        goal=goal,
        state=start_state,
        allowed_identifiers=allowed_identifiers,
    )

    assert report == CompletedPlan(
        step_count=1, reached_command_count=1, command_count=2
    )


def test_second_command_starts_where_the_first_ended(
    plan_verifier: PlanVerifier,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
) -> None:
    """
    The first block takes the apple, and the second block places it, so each command
    goal reads the moments of its own block.
    """
    plan_text = write_plan(
        'navigate(location="side_table_1")',
        'pick_up(object="apple_1")',
        "",
        'navigate(location="desk_1")',
        'place(object="apple_1", location="desk_1")',
    )
    goal = InstructionGoal(
        commands=(
            CommandGoal(
                stages=(
                    (
                        ObjectCarriedGoal(
                            object_identifiers=names("apple_1"),
                            location_identifiers=names("side_table_1"),
                        ),
                    ),
                )
            ),
            CommandGoal(
                stages=(
                    (
                        ObjectPlacedGoal(
                            object_identifiers=names("apple_1"),
                            place_identifiers=names("desk_1"),
                        ),
                    ),
                )
            ),
        )
    )

    report = plan_verifier.verify_plan(
        plan_text=plan_text,
        goal=goal,
        state=start_state,
        allowed_identifiers=allowed_identifiers,
    )

    assert report == CompletedPlan(
        step_count=4, reached_command_count=2, command_count=2
    )


# %% reward
@pytest.fixture
def scorer() -> PlanRewardScorer:
    """
    :return: The scorer with its default rewards.
    """
    return PlanRewardScorer()


def score_with_optimum(
    *,
    scorer: PlanRewardScorer,
    report: VerificationReport,
    optimal_step_count: int = 4,
    query_count: int = 0,
    query_budget: int = 0,
) -> float:
    """
    :return: The reward of the report, for a plan whose optimum is four steps and that
        queried nothing within a budget of none.
    """
    return scorer.score_plan(
        report=report,
        optimal_step_count=optimal_step_count,
        query_count=query_count,
        query_budget=query_budget,
    )


def test_unreadable_plan_earns_the_lowest_reward(scorer: PlanRewardScorer) -> None:
    """
    No other report earns as little.
    """
    report = UnreadablePlan(error=MalformedPlanStatement(statement_text=""))

    assert score_with_optimum(scorer=scorer, report=report) == scorer.unreadable_reward


@pytest.mark.parametrize("failure", list(FailureKind))
def test_failed_step_earns_less_if_it_needed_clairvoyance(
    scorer: PlanRewardScorer, failure: FailureKind
) -> None:
    """
    Naming what the robot was never shown, or taking an object from where only chance
    puts it, is worse than any other failure.
    """
    report = FailedStep(step_index=0, failure=failure)

    expected = (
        scorer.unrevealed_reward
        if failure
        in (FailureKind.UNREVEALED_ENTITY, FailureKind.OBJECT_MAPPED_ELSEWHERE)
        else scorer.failed_step_reward
    )
    assert score_with_optimum(scorer=scorer, report=report) == expected


def test_left_open_container_earns_the_highest_failure_reward(
    scorer: PlanRewardScorer,
) -> None:
    """
    The plan ran, so this is the mildest failure.
    """
    report = ContainersLeftOpen(container_identifiers=names("fridge_1"))

    assert (
        score_with_optimum(scorer=scorer, report=report)
        == scorer.containers_left_open_reward
    )


@pytest.mark.parametrize(
    ("reached_command_count", "command_count"), [(0, 3), (1, 2), (2, 3)]
)
def test_incomplete_plan_earns_its_share_of_the_ceiling(
    scorer: PlanRewardScorer, reached_command_count: int, command_count: int
) -> None:
    """
    The share is the fraction of the commands the plan reaches.
    """
    report = CompletedPlan(
        step_count=4,
        reached_command_count=reached_command_count,
        command_count=command_count,
    )

    reward = score_with_optimum(scorer=scorer, report=report)

    assert reward == pytest.approx(
        scorer.incomplete_reward_ceiling * reached_command_count / command_count
    )
    assert reward < scorer.incomplete_reward_ceiling


@pytest.mark.parametrize(
    ("extra_step_count", "extra_query_count"),
    [(0, 0), (2, 0), (0, 3), (2, 3)],
)
def test_successful_plan_loses_a_penalty_for_each_extra_step_and_query(
    scorer: PlanRewardScorer, extra_step_count: int, extra_query_count: int
) -> None:
    """
    The plan takes more steps than the optimum and makes more queries than the budget.
    """
    report = CompletedPlan(
        step_count=4 + extra_step_count, reached_command_count=1, command_count=1
    )

    reward = score_with_optimum(
        scorer=scorer, report=report, query_count=5 + extra_query_count, query_budget=5
    )

    assert reward == pytest.approx(
        scorer.highest_success_reward
        - extra_step_count * scorer.extra_step_penalty
        - extra_query_count * scorer.extra_query_penalty
    )


def test_steps_and_queries_below_the_optimum_earn_no_bonus(
    scorer: PlanRewardScorer,
) -> None:
    """
    A plan that needs fewer steps than the optimum, or fewer queries than the budget,
    earns the highest reward and no more.
    """
    report = CompletedPlan(step_count=2, reached_command_count=1, command_count=1)

    reward = score_with_optimum(
        scorer=scorer,
        report=report,
        optimal_step_count=4,
        query_count=0,
        query_budget=5,
    )

    assert reward == scorer.highest_success_reward


def test_successful_plan_never_earns_less_than_the_lowest_success_reward(
    scorer: PlanRewardScorer,
) -> None:
    """
    Many extra steps and queries stop at the floor.
    """
    report = CompletedPlan(step_count=100, reached_command_count=1, command_count=1)

    reward = score_with_optimum(
        scorer=scorer, report=report, query_count=100, query_budget=0
    )

    assert reward == scorer.lowest_success_reward


def test_the_intervals_of_the_reports_never_overlap(scorer: PlanRewardScorer) -> None:
    """
    Each kind of report scores above every kind that is worse, whatever the plan.
    """
    unreadable = scorer.unreadable_reward
    failures = [
        scorer.unrevealed_reward,
        scorer.failed_step_reward,
        scorer.containers_left_open_reward,
    ]
    incomplete = [0.0, scorer.incomplete_reward_ceiling]
    success = [scorer.lowest_success_reward, scorer.highest_success_reward]

    assert -1.0 <= unreadable < min(failures)
    assert max(failures) < incomplete[0]
    assert incomplete[1] < success[0]
    assert success[1] <= 1.0
    assert scorer.unrevealed_reward <= scorer.failed_step_reward
    assert scorer.failed_step_reward <= scorer.containers_left_open_reward


# %% remaining steps
@pytest.mark.parametrize(
    ("atom", "held_object_identifier", "expected_steps"),
    [
        pytest.param(
            RobotAtGoal(target_identifiers=names("kitchen_1")),
            None,
            0,
            id="fact that holds",
        ),
        pytest.param(
            RobotAtGoal(target_identifiers=names("desk_1")),
            None,
            1,
            id="fact that does not hold",
        ),
        pytest.param(
            ObjectPlacedGoal(
                object_identifiers=names("orange_1"), place_identifiers=names("desk_1")
            ),
            None,
            0,
            id="object already placed",
        ),
        pytest.param(
            ObjectPlacedGoal(
                object_identifiers=names("apple_1"), place_identifiers=names("desk_1")
            ),
            None,
            2,
            id="object to pick up and place",
        ),
        pytest.param(
            ObjectPlacedGoal(
                object_identifiers=names("apple_1"), place_identifiers=names("desk_1")
            ),
            "apple_1",
            1,
            id="object held and to place",
        ),
        pytest.param(
            ObjectDeliveredGoal(
                object_identifiers=names("apple_1"),
                person_names=names(PersonName.OPERATOR),
            ),
            None,
            2,
            id="object to pick up and give",
        ),
        pytest.param(
            ObjectDeliveredGoal(
                object_identifiers=names("apple_1"),
                person_names=names(PersonName.OPERATOR),
            ),
            "apple_1",
            1,
            id="object held and to give",
        ),
    ],
)
def test_atom_bounds_the_steps_that_remain(
    start_state: SymbolicState,
    atom: GoalAtom,
    held_object_identifier: str | None,
    expected_steps: int,
) -> None:
    """
    An object to move takes a pick up and a release unless the robot holds it, and any
    other fact takes one step.
    """
    state = replace(start_state, held_object_identifier=held_object_identifier)

    assert atom.minimum_remaining_steps(state=state) == expected_steps


# %% planner
@pytest.fixture
def planner(world_graph: WorldGraph) -> AStarPlanner:
    """
    :return: Plans in the shared world.
    """
    return AStarPlanner(world_graph=world_graph)


@pytest.fixture
def tomato_goal() -> InstructionGoal:
    """
    :return: The goal to bring a tomato to the operator, of which the map shows nothing
        and the instruction assumes one in the fridge.
    """
    return InstructionGoal(
        commands=(
            CommandGoal(
                stages=(
                    (
                        ObjectDeliveredGoal(
                            object_identifiers=names("tomato_1", "assumed_tomato_1"),
                            person_names=names(PersonName.OPERATOR),
                        ),
                    ),
                ),
                assumed_objects=(
                    ObjectNode(
                        identifier="assumed_tomato_1",
                        label="tomato",
                        place_identifier="fridge_1",
                        is_enclosed=True,
                    ),
                ),
                vocabulary=CommandVocabulary(
                    location_identifiers=names("fridge_1"), object_names=names("tomato")
                ),
            ),
        )
    )


@pytest.fixture
def waving_person_goal() -> InstructionGoal:
    """
    :return: The goal to tell the operator the name of the waving person in the
        bedroom, of whom the instruction assumes one and the map shows nobody.
    """
    return InstructionGoal(
        commands=(
            CommandGoal(
                stages=(
                    (
                        SpeechDeliveredGoal(
                            texts=names("Angel", SayToken.RESULT),
                            listener_names=names(PersonName.OPERATOR),
                        ),
                    ),
                ),
                assumed_people=(
                    PersonState(
                        name="assumed_person_1",
                        location_identifier="bedroom_1",
                        gesture=PersonGesture.WAVING,
                    ),
                ),
                vocabulary=CommandVocabulary(
                    location_identifiers=names("bedroom_1"),
                    person_names=names("waving person"),
                    features=frozenset({PersonFeature.NAME}),
                ),
            ),
        )
    )


def test_planner_finds_the_shortest_plan_for_a_visible_object(
    planner: AStarPlanner,
    plan_verifier: PlanVerifier,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
) -> None:
    """
    The map shows the apple on the side table, so the plan names it by identifier.
    """
    goal = InstructionGoal(
        commands=(
            CommandGoal(
                stages=(
                    (
                        ObjectPlacedGoal(
                            object_identifiers=names("apple_1"),
                            place_identifiers=names("desk_1"),
                        ),
                    ),
                ),
                vocabulary=CommandVocabulary(
                    location_identifiers=names("side_table_1", "desk_1"),
                    object_names=names("apple_1"),
                ),
            ),
        )
    )

    plan = planner.plan_instruction(
        goal=goal, state=start_state, allowed_identifiers=allowed_identifiers
    )

    assert plan.to_python_text() == write_plan(
        'navigate(location="side_table_1")',
        'pick_up(object="apple_1")',
        'navigate(location="desk_1")',
        'place(object="apple_1", location="desk_1")',
    )
    assert plan_verifier.verify_plan(
        plan_text=plan.to_python_text(),
        goal=goal,
        state=start_state,
        allowed_identifiers=allowed_identifiers,
    ) == CompletedPlan(step_count=4, reached_command_count=1, command_count=1)


def test_planner_never_moves_a_person_the_command_does_not_ask_to_escort(
    planner: AStarPlanner, allowed_identifiers: frozenset[str]
) -> None:
    """
    The operator waits in the kitchen with the robot.

    Making the operator follow the robot to the table would save a step, but the command
    only asks for the apple.
    """
    goal = InstructionGoal(
        commands=(
            CommandGoal(
                stages=(
                    (
                        ObjectDeliveredGoal(
                            object_identifiers=names("apple_1"),
                            person_names=names(PersonName.OPERATOR),
                        ),
                    ),
                ),
                vocabulary=CommandVocabulary(
                    location_identifiers=names("side_table_1"),
                    object_names=names("apple_1"),
                ),
            ),
        )
    )

    plan = planner.plan_instruction(
        goal=goal,
        state=SymbolicState.from_world_graph(
            world_graph=planner.world_graph,
            robot_location="kitchen_1",
            operator_location="kitchen_1",
        ),
        allowed_identifiers=allowed_identifiers,
    )

    assert plan.to_python_text() == write_plan(
        'navigate(location="side_table_1")',
        'pick_up(object="apple_1")',
        'navigate(person="operator")',
        'give(object="apple_1", person="operator")',
    )


def test_planner_fetches_a_hidden_object_by_words_and_closes_the_container(
    planner: AStarPlanner,
    plan_verifier: PlanVerifier,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
    tomato_goal: InstructionGoal,
) -> None:
    """
    The map hides the tomato in the closed fridge, so the plan opens the fridge, finds
    the tomato by its words and closes the fridge again before it leaves.
    """
    revealed = allowed_identifiers - {"tomato_1"}

    plan = planner.plan_instruction(
        goal=tomato_goal, state=start_state, allowed_identifiers=revealed
    )

    assert plan.to_python_text() == write_plan(
        'navigate(location="fridge_1")',
        'open(location="fridge_1")',
        'find(object="tomato")',
        'pick_up(object="tomato")',
        'close(location="fridge_1")',
        'navigate(person="operator")',
        'give(object="tomato", person="operator")',
    )
    assert plan_verifier.verify_plan(
        plan_text=plan.to_python_text(),
        goal=tomato_goal,
        state=start_state,
        allowed_identifiers=revealed,
    ) == CompletedPlan(step_count=7, reached_command_count=1, command_count=1)


def test_planner_reads_a_result_about_a_person_it_never_saw(
    planner: AStarPlanner,
    plan_verifier: PlanVerifier,
    allowed_identifiers: frozenset[str],
    guest_state: SymbolicState,
    waving_person_goal: InstructionGoal,
) -> None:
    """
    The planner only believes in a waving person in the bedroom, and the plan says the
    result to the operator, which Angel turns into a name when it runs.
    """
    plan = planner.plan_instruction(
        goal=waving_person_goal,
        state=guest_state,
        allowed_identifiers=allowed_identifiers,
    )

    assert plan.to_python_text() == write_plan(
        'navigate(location="bedroom_1")',
        'find(person="waving person")',
        'find_out(person="waving person", feature="name")',
        'navigate(person="operator")',
        'say(text="<result>")',
    )
    assert plan_verifier.verify_plan(
        plan_text=plan.to_python_text(),
        goal=waving_person_goal,
        state=guest_state,
        allowed_identifiers=allowed_identifiers,
    ) == CompletedPlan(step_count=5, reached_command_count=1, command_count=1)


def test_planner_counts_with_a_result_the_truth_fills_in(
    planner: AStarPlanner,
    plan_verifier: PlanVerifier,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
) -> None:
    """
    The plan counts the fruit of the bedroom where the operator waits and says the
    result, which the orange on the desk turns into one.
    """
    goal = InstructionGoal(
        commands=(
            CommandGoal(
                stages=(
                    (
                        SpeechDeliveredGoal(
                            texts=names("1", SayToken.RESULT),
                            listener_names=names(PersonName.OPERATOR),
                        ),
                    ),
                ),
                vocabulary=CommandVocabulary(
                    object_counts=frozenset(
                        {CountRequest(words="fruit", location_identifier="bedroom_1")}
                    )
                ),
            ),
        )
    )

    plan = planner.plan_instruction(
        goal=goal, state=start_state, allowed_identifiers=allowed_identifiers
    )

    assert plan.to_python_text() == write_plan(
        'navigate(person="operator")', 'count(object="fruit")', 'say(text="<result>")'
    )
    assert plan_verifier.verify_plan(
        plan_text=plan.to_python_text(),
        goal=goal,
        state=start_state,
        allowed_identifiers=allowed_identifiers,
    ) == CompletedPlan(step_count=3, reached_command_count=1, command_count=1)


def test_planner_counts_where_the_command_asks(
    planner: AStarPlanner,
    plan_verifier: PlanVerifier,
    allowed_identifiers: frozenset[str],
) -> None:
    """
    The robot and the operator are in the bedroom, and the command asks for the knives
    of the kitchen.

    Counting in the bedroom would be shorter and say zero.
    """
    state = SymbolicState.from_world_graph(
        world_graph=planner.world_graph,
        robot_location="bedroom_1",
        operator_location="bedroom_1",
    )
    goal = InstructionGoal(
        commands=(
            CommandGoal(
                stages=(
                    (
                        SpeechDeliveredGoal(
                            texts=names("1", SayToken.RESULT),
                            listener_names=names(PersonName.OPERATOR),
                        ),
                    ),
                ),
                vocabulary=CommandVocabulary(
                    location_identifiers=names("kitchen_1"),
                    object_counts=frozenset(
                        {CountRequest(words="knife", location_identifier="kitchen_1")}
                    ),
                ),
            ),
        )
    )

    plan = planner.plan_instruction(
        goal=goal, state=state, allowed_identifiers=allowed_identifiers
    )

    assert plan.to_python_text() == write_plan(
        'navigate(location="kitchen_1")',
        'count(object="knife")',
        'navigate(person="operator")',
        'say(text="<result>")',
    )
    assert plan_verifier.verify_plan(
        plan_text=plan.to_python_text(),
        goal=goal,
        state=state,
        allowed_identifiers=allowed_identifiers,
    ) == CompletedPlan(step_count=4, reached_command_count=1, command_count=1)


def test_planner_compares_where_the_command_asks(
    planner: AStarPlanner,
    plan_verifier: PlanVerifier,
    allowed_identifiers: frozenset[str],
) -> None:
    """
    The robot and the operator are in the bedroom, and the command asks for the biggest
    fruit on the side table.

    Comparing the orange on the desk would be shorter and name another type.
    """
    state = SymbolicState.from_world_graph(
        world_graph=planner.world_graph,
        robot_location="bedroom_1",
        operator_location="bedroom_1",
    )
    goal = InstructionGoal(
        commands=(
            CommandGoal(
                stages=(
                    (
                        SpeechDeliveredGoal(
                            texts=names("apple", SayToken.RESULT),
                            listener_names=names(PersonName.OPERATOR),
                        ),
                    ),
                ),
                vocabulary=CommandVocabulary(
                    location_identifiers=names("side_table_1"),
                    object_comparisons=frozenset(
                        {
                            ComparisonRequest(
                                words="fruit",
                                location_identifier="side_table_1",
                                superlative=ObjectSuperlative.BIGGEST,
                            )
                        }
                    ),
                ),
            ),
        )
    )

    plan = planner.plan_instruction(
        goal=goal, state=state, allowed_identifiers=allowed_identifiers
    )

    assert plan.to_python_text() == write_plan(
        'navigate(location="side_table_1")',
        'find(object="fruit", superlative="biggest")',
        'navigate(person="operator")',
        'say(text="<result>")',
    )
    assert plan_verifier.verify_plan(
        plan_text=plan.to_python_text(),
        goal=goal,
        state=state,
        allowed_identifiers=allowed_identifiers,
    ) == CompletedPlan(step_count=4, reached_command_count=1, command_count=1)


def test_plan_does_not_depend_on_where_the_hidden_tomato_really_is(
    planner: AStarPlanner,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
    tomato_goal: InstructionGoal,
) -> None:
    """
    Moving the tomato in the truth to the desk leaves the plan as it was.
    """
    moved = replace(
        start_state,
        object_locations=frozenset(
            replace(location, location_identifier="desk_1", is_enclosed=False)
            if location.object_identifier == "tomato_1"
            else location
            for location in start_state.object_locations
        ),
    )

    plan = planner.plan_instruction(
        goal=tomato_goal, state=start_state, allowed_identifiers=allowed_identifiers
    )
    plan_with_moved_tomato = planner.plan_instruction(
        goal=tomato_goal, state=moved, allowed_identifiers=allowed_identifiers
    )

    assert plan_with_moved_tomato == plan


def test_plan_does_not_depend_on_where_the_guests_really_are(
    planner: AStarPlanner,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
    guest_state: SymbolicState,
    waving_person_goal: InstructionGoal,
) -> None:
    """
    A world with three guests and a world with none give the same plan.
    """
    plan = planner.plan_instruction(
        goal=waving_person_goal,
        state=start_state,
        allowed_identifiers=allowed_identifiers,
    )
    plan_with_guests = planner.plan_instruction(
        goal=waving_person_goal,
        state=guest_state,
        allowed_identifiers=allowed_identifiers,
    )

    assert plan_with_guests == plan


@pytest.mark.parametrize(
    ("first_target", "expected_lines"),
    [
        pytest.param(
            "side_table_1",
            ['navigate(location="side_table_1")', 'navigate(location="desk_1")'],
            id="first stage on the way",
        ),
        pytest.param(
            "kitchen_1",
            ['navigate(location="desk_1")'],
            id="first stage reached by the start",
        ),
    ],
)
def test_planner_reaches_the_stages_of_a_command_in_order(
    planner: AStarPlanner,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
    first_target: str,
    expected_lines: list[str],
) -> None:
    """
    The plan visits the first target unless the robot already stands there at the start.
    """
    goal = InstructionGoal(
        commands=(
            CommandGoal(
                stages=(
                    (RobotAtGoal(target_identifiers=names(first_target)),),
                    (RobotAtGoal(target_identifiers=names("desk_1")),),
                ),
                vocabulary=CommandVocabulary(
                    location_identifiers=names("side_table_1", "desk_1")
                ),
            ),
        )
    )

    plan = planner.plan_instruction(
        goal=goal, state=start_state, allowed_identifiers=allowed_identifiers
    )

    assert plan.to_python_text() == write_plan(*expected_lines)


def test_second_command_is_planned_from_where_the_first_ended(
    planner: AStarPlanner,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
) -> None:
    """
    The first command takes the apple and the second places it, so the second plan
    starts with the apple in the hand.
    """
    vocabulary = CommandVocabulary(
        location_identifiers=names("side_table_1", "desk_1"),
        object_names=names("apple_1"),
    )
    goal = InstructionGoal(
        commands=(
            CommandGoal(
                stages=(
                    (
                        ObjectCarriedGoal(
                            object_identifiers=names("apple_1"),
                            location_identifiers=names("side_table_1"),
                        ),
                    ),
                ),
                vocabulary=vocabulary,
            ),
            CommandGoal(
                stages=(
                    (
                        ObjectPlacedGoal(
                            object_identifiers=names("apple_1"),
                            place_identifiers=names("desk_1"),
                        ),
                    ),
                ),
                vocabulary=vocabulary,
            ),
        )
    )

    plan = planner.plan_instruction(
        goal=goal, state=start_state, allowed_identifiers=allowed_identifiers
    )

    assert plan.to_python_text() == write_plan(
        'navigate(location="side_table_1")',
        'pick_up(object="apple_1")',
        "",
        'navigate(location="desk_1")',
        'place(object="apple_1", location="desk_1")',
    )


def test_planner_leaves_a_container_open_that_the_goal_keeps_open(
    planner: AStarPlanner,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
) -> None:
    """
    No closing step follows the opening of a container that has to stand open.
    """
    goal = InstructionGoal(
        commands=(
            CommandGoal(
                stages=(
                    (
                        ContainerStateGoal(
                            container_identifier="fridge_1", is_open=True
                        ),
                    ),
                ),
                vocabulary=CommandVocabulary(location_identifiers=names("fridge_1")),
            ),
        )
    )

    plan = planner.plan_instruction(
        goal=goal, state=start_state, allowed_identifiers=allowed_identifiers
    )

    assert plan.to_python_text() == write_plan(
        'navigate(location="fridge_1")', 'open(location="fridge_1")'
    )


def test_planner_answers_a_question_only_where_the_person_waits(
    planner: AStarPlanner,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
) -> None:
    """
    The operator waits in the bedroom, so the robot goes there first.
    """
    goal = InstructionGoal(
        commands=(
            CommandGoal(
                stages=(
                    (QuestionAnsweredGoal(person_names=names(PersonName.OPERATOR)),),
                )
            ),
        )
    )

    plan = planner.plan_instruction(
        goal=goal, state=start_state, allowed_identifiers=allowed_identifiers
    )

    assert plan.to_python_text() == write_plan(
        'navigate(person="operator")', 'answer_question(person="operator")'
    )


def test_planner_guides_a_person_it_first_has_to_find(
    planner: AStarPlanner,
    plan_verifier: PlanVerifier,
    allowed_identifiers: frozenset[str],
    guest_state: SymbolicState,
) -> None:
    """
    The instruction assumes a waving person in the bedroom, whom the robot finds and
    guides to the kitchen.

    In the truth that person is Angel at the desk.
    """
    goal = InstructionGoal(
        commands=(
            CommandGoal(
                stages=(
                    (
                        PersonEscortedGoal(
                            person_names=names(GuestName.ANGEL, "assumed_person_1"),
                            action=PlanAction.GUIDE,
                            destination_identifiers=names("kitchen_1"),
                        ),
                    ),
                ),
                assumed_people=(
                    PersonState(
                        name="assumed_person_1",
                        location_identifier="bedroom_1",
                        gesture=PersonGesture.WAVING,
                    ),
                ),
                vocabulary=CommandVocabulary(
                    location_identifiers=names("bedroom_1", "kitchen_1"),
                    person_names=names("waving person"),
                ),
            ),
        )
    )

    plan = planner.plan_instruction(
        goal=goal, state=guest_state, allowed_identifiers=allowed_identifiers
    )

    assert plan.to_python_text() == write_plan(
        'navigate(location="bedroom_1")',
        'find(person="waving person")',
        'guide(person="waving person", destination="kitchen_1")',
    )
    assert plan_verifier.verify_plan(
        plan_text=plan.to_python_text(),
        goal=goal,
        state=guest_state,
        allowed_identifiers=allowed_identifiers,
    ) == CompletedPlan(step_count=3, reached_command_count=1, command_count=1)


def test_planner_leaves_a_container_open_that_was_open_at_the_start(
    planner: AStarPlanner,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
) -> None:
    """
    The fridge stood open before the instruction, so going to the desk is all it takes.
    """
    goal = InstructionGoal(
        commands=(
            CommandGoal(
                stages=((RobotAtGoal(target_identifiers=names("desk_1")),),),
                vocabulary=CommandVocabulary(location_identifiers=names("desk_1")),
            ),
        )
    )

    plan = planner.plan_instruction(
        goal=goal,
        state=replace(start_state, open_containers=frozenset({"fridge_1"})),
        allowed_identifiers=allowed_identifiers,
    )

    assert plan.to_python_text() == write_plan('navigate(location="desk_1")')


def test_later_command_finds_what_an_earlier_command_assumed(
    planner: AStarPlanner,
    plan_verifier: PlanVerifier,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
    tomato_goal: InstructionGoal,
) -> None:
    """
    The first command opens the fridge, in which the instruction assumes a tomato, and
    the second brings that tomato to the operator.
    """
    tomato = tomato_goal.commands[0]
    goal = InstructionGoal(
        commands=(
            CommandGoal(
                stages=(
                    (
                        ContainerStateGoal(
                            container_identifier="fridge_1", is_open=True
                        ),
                    ),
                ),
                assumed_objects=tomato.assumed_objects,
                vocabulary=CommandVocabulary(location_identifiers=names("fridge_1")),
            ),
            replace(tomato, assumed_objects=()),
        )
    )
    revealed = allowed_identifiers - {"tomato_1"}

    plan = planner.plan_instruction(
        goal=goal, state=start_state, allowed_identifiers=revealed
    )

    assert plan.to_python_text() == write_plan(
        'navigate(location="fridge_1")',
        'open(location="fridge_1")',
        "",
        'find(object="tomato")',
        'pick_up(object="tomato")',
        'navigate(person="operator")',
        'give(object="tomato", person="operator")',
    )
    assert plan_verifier.verify_plan(
        plan_text=plan.to_python_text(),
        goal=goal,
        state=start_state,
        allowed_identifiers=revealed,
    ) == CompletedPlan(step_count=6, reached_command_count=2, command_count=2)


def test_no_step_is_estimated_to_remain_once_both_stages_were_reached(
    world_graph: WorldGraph,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
) -> None:
    """
    The robot was in the kitchen and now stands at the desk, so the command is done
    although the earlier stage no longer holds.
    """
    search = CommandSearch(
        goal=CommandGoal(
            stages=(
                (RobotAtGoal(target_identifiers=names("kitchen_1")),),
                (RobotAtGoal(target_identifiers=names("desk_1")),),
            ),
            vocabulary=CommandVocabulary(
                location_identifiers=names("kitchen_1", "desk_1")
            ),
        ),
        engine=ActionTransitionEngine(world_graph=world_graph, oracle=BeliefOracle()),
        start_state=start_state,
        allowed_identifiers=allowed_identifiers,
        kept_open_identifiers=frozenset(),
        maximum_expanded_states=1,
    )

    estimate = search.estimate_remaining_steps(
        node=SearchNode(
            state=replace(start_state, robot_location="desk_1"),
            is_earlier_stage_reached=True,
        )
    )

    assert estimate == 0


def test_planner_gives_up_on_a_goal_it_cannot_reach(
    allowed_identifiers: frozenset[str],
    world_graph: WorldGraph,
    start_state: SymbolicState,
) -> None:
    """
    No step brings the robot to a place the world lacks, so the search stops at its
    limit.
    """
    goal = InstructionGoal(
        commands=(
            CommandGoal(
                stages=((RobotAtGoal(target_identifiers=names("garage_1")),),),
                vocabulary=CommandVocabulary(
                    location_identifiers=names("desk_1", "side_table_1")
                ),
            ),
        )
    )
    planner = AStarPlanner(world_graph=world_graph, maximum_expanded_states=50)

    plan = planner.plan_instruction(
        goal=goal, state=start_state, allowed_identifiers=allowed_identifiers
    )

    assert plan is None
