"""
Goals of instructions, the verdict on a plan text against them, and the plans the
search finds.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum, auto

import pytest
from _pytest.mark.structures import ParameterSet
from cramspeech.plan_dataset.actions import ActionTransitionEngine
from cramspeech.plan_dataset.exceptions import GoalSizeOutOfRange
from cramspeech.plan_dataset.planner import (
    AStarPlanner,
    CommandGoal,
    CommandSearch,
    CommandVocabulary,
    ComparisonRequest,
    CompletedPlan,
    ContainersLeftOpen,
    ContainerStateGoal,
    CountRequest,
    EntityFoundGoal,
    FailedStep,
    FeatureFoundOutGoal,
    GoalAtom,
    InstructionGoal,
    ObjectDeliveredGoal,
    ObjectPlacedGoal,
    PersonEscortedGoal,
    PlanVerifier,
    QuestionAnsweredGoal,
    RobotAtGoal,
    SearchNode,
    SpeechDeliveredGoal,
    UnreadablePlan,
)
from cramspeech.plan_dataset.simulation import (
    BeliefOracle,
    FailureKind,
    GuestName,
    PersonGesture,
    PersonState,
    SymbolicState,
)
from cramspeech.planning_core.exceptions import MalformedPlanStatement
from cramspeech.planning_core.plan_language import (
    ObjectSuperlative,
    PersonFeature,
    PersonName,
    PlanAction,
    SayToken,
)
from cramspeech.planning_core.world import ObjectNode, WorldGraph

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


@pytest.fixture
def planner(world_graph: WorldGraph) -> AStarPlanner:
    """
    :return: Plans in the shared world.
    """
    return AStarPlanner(world_graph=world_graph)


def write_plan(*lines: str) -> str:
    """
    :param lines: The calls of a plan, one for each line, and an empty line between
        command blocks.
    :return: The plan text.
    """
    return "\n".join(lines)


def names(*identifiers: str) -> frozenset[str]:
    """
    :param identifiers: Identifiers or names.
    :return: The set that holds them.
    """
    return frozenset(identifiers)


def command_goal(*stages: tuple[GoalAtom, ...], **fields: object) -> CommandGoal:
    """
    :param stages: The facts of each stage, which have to hold together.
    :param fields: Further fields of the command goal.
    :return: The goal of one command.
    """
    return CommandGoal(stages=stages, **fields)


def instruction_goal(*commands: CommandGoal) -> InstructionGoal:
    """
    :return: The goal of an instruction with the commands.
    """
    return InstructionGoal(commands=commands)


def single_atom_goal(atom: GoalAtom) -> InstructionGoal:
    """
    :return: The goal of an instruction with one command, one stage and the atom.
    """
    return instruction_goal(command_goal((atom,)))


def reached_commands(
    *, plan_text: str, reached: int, commands: int = 1
) -> CompletedPlan:
    """
    :return: The verdict on a plan with one step for each line that is no blank line.
    """
    return CompletedPlan(
        step_count=len([line for line in plan_text.splitlines() if line]),
        reached_command_count=reached,
        command_count=commands,
    )


def assumed_tomato() -> ObjectNode:
    """
    :return: The tomato the instruction assumes in the fridge and the map does not show.
    """
    return ObjectNode(
        identifier="assumed_tomato_1",
        label="tomato",
        place_identifier="fridge_1",
        is_enclosed=True,
    )


def assumed_waving_person() -> PersonState:
    """
    :return: The waving person the instruction assumes in the bedroom and the map does
        not show.
    """
    return PersonState(
        name="assumed_person_1",
        location_identifier="bedroom_1",
        gesture=PersonGesture.WAVING,
    )


@pytest.fixture
def tomato_delivered() -> GoalAtom:
    """
    :return: The tomato is with the operator.
    """
    return ObjectDeliveredGoal(
        object_identifiers=names("tomato_1"), person_names=names(PersonName.OPERATOR)
    )


def tomato_command() -> CommandGoal:
    """
    :return: The command to bring the assumed tomato of the fridge to the operator.
    """
    return command_goal(
        (
            ObjectDeliveredGoal(
                object_identifiers=names("tomato_1", "assumed_tomato_1"),
                person_names=names(PersonName.OPERATOR),
            ),
        ),
        assumed_objects=(assumed_tomato(),),
        vocabulary=CommandVocabulary(
            location_identifiers=names("fridge_1"), object_names=names("tomato")
        ),
    )


def waving_person_goal() -> InstructionGoal:
    """
    :return: The goal to tell the operator the name of the assumed waving person.
    """
    return tell_result(
        text="Angel",
        vocabulary=CommandVocabulary(
            location_identifiers=names("bedroom_1"),
            person_names=names("waving person"),
            features=frozenset({PersonFeature.NAME}),
        ),
        assumed_people=(assumed_waving_person(),),
    )


# %% atoms
def robot_at(*identifiers: str) -> GoalAtom:
    """
    :return: The robot is at one of the identifiers.
    """
    return RobotAtGoal(target_identifiers=names(*identifiers))


def found(*identifiers: str) -> GoalAtom:
    """
    :return: The search found one of the identifiers.
    """
    return EntityFoundGoal(entity_identifiers=names(*identifiers))


def fridge(*, is_open: bool) -> GoalAtom:
    """
    :return: The fridge is open or closed.
    """
    return ContainerStateGoal(container_identifier="fridge_1", is_open=is_open)


def question_answered(person: str) -> GoalAtom:
    """
    :return: The question of the person was answered.
    """
    return QuestionAnsweredGoal(person_names=names(person))


def feature_found(person: str, feature: PersonFeature) -> GoalAtom:
    """
    :return: The feature of the person was found out.
    """
    return FeatureFoundOutGoal(person_names=names(person), feature=feature)


def placed(*, place: str) -> GoalAtom:
    """
    :return: The apple is on the place.
    """
    return ObjectPlacedGoal(
        object_identifiers=names("apple_1"), place_identifiers=names(place)
    )


def delivered(*, person: str = PersonName.OPERATOR) -> GoalAtom:
    """
    :return: The apple is with the person.
    """
    return ObjectDeliveredGoal(
        object_identifiers=names("apple_1"), person_names=names(person)
    )


def said(*, text: str, listener: str = PersonName.OPERATOR) -> GoalAtom:
    """
    :return: The listener was told the text.
    """
    return SpeechDeliveredGoal(texts=names(text), listener_names=names(listener))


def fetch_apple() -> list[str]:
    """
    :return: Calls that take the apple from the side table.
    """
    return ['navigate(location="side_table_1")', 'pick_up(object="apple_1")']


def fetch_tomato() -> list[str]:
    """
    :return: Calls that open the fridge and take the tomato out of it.
    """
    return [
        'navigate(location="fridge_1")',
        'open(location="fridge_1")',
        'find(object="tomato")',
        'pick_up(object="tomato")',
    ]


def hand_over_tomato() -> list[str]:
    """
    :return: Calls that give the held tomato to the operator.
    """
    return ['navigate(person="operator")', 'give(object="tomato", person="operator")']


def row(
    case_id: str,
    atom: GoalAtom,
    lines: list[str],
    *,
    is_reached: bool,
    open_at_start: frozenset[str] = frozenset(),
) -> ParameterSet:
    """
    :return: The case that the plan reaches the atom, or misses it.
    """
    return pytest.param(atom, lines, open_at_start, is_reached, id=case_id)


at_fridge = ['navigate(location="fridge_1")']
to_operator = ['navigate(person="operator")']
put_on_desk = [
    'navigate(location="desk_1")',
    'place(object="apple_1", location="desk_1")',
]


@pytest.mark.parametrize(
    ("atom", "lines", "open_at_start", "is_reached"),
    [
        row(
            "robot at a target location",
            robot_at("desk_1", "bedroom_1"),
            ['navigate(location="bedroom_1")'],
            is_reached=True,
        ),
        row(
            "robot at another location",
            robot_at("desk_1", "bedroom_1"),
            ['navigate(location="kitchen_1")'],
            is_reached=False,
        ),
        row(
            "robot beside a target person",
            robot_at(PersonName.OPERATOR),
            to_operator,
            is_reached=True,
        ),
        row(
            "robot in the room of the person but beside nobody",
            robot_at(PersonName.OPERATOR),
            ['navigate(location="bedroom_1")'],
            is_reached=False,
        ),
        row(
            "search found a target object",
            found("apple_1"),
            ['navigate(location="side_table_1")', 'find(object="apple")'],
            is_reached=True,
        ),
        row(
            "search found another object",
            found("apple_1"),
            ['navigate(location="side_table_1")', 'find(object="knife")'],
            is_reached=False,
        ),
        row(
            "search went to another object before the target",
            found("tomato_1"),
            [
                *at_fridge,
                'open(location="fridge_1")',
                'navigate(location="kitchen_1")',
                'find(object="food")',
                *at_fridge,
                'close(location="fridge_1")',
            ],
            is_reached=False,
        ),
        row(
            "object placed on a target place",
            placed(place="desk_1"),
            [*fetch_apple(), *put_on_desk],
            is_reached=True,
        ),
        row(
            "object put back where it was",
            placed(place="desk_1"),
            [*fetch_apple(), 'place(object="apple_1", location="side_table_1")'],
            is_reached=False,
        ),
        row(
            "object given to a target person",
            delivered(),
            [*fetch_apple(), *to_operator, 'give(object="apple_1", person="operator")'],
            is_reached=True,
        ),
        row(
            "object put down instead of given",
            delivered(),
            [*fetch_apple(), *put_on_desk],
            is_reached=False,
        ),
        row(
            "container opened",
            fridge(is_open=True),
            [*at_fridge, 'open(location="fridge_1")'],
            is_reached=True,
        ),
        row("container left closed", fridge(is_open=True), at_fridge, is_reached=False),
        row(
            "open container not closed",
            fridge(is_open=False),
            at_fridge,
            is_reached=False,
            open_at_start=names("fridge_1"),
        ),
        row(
            "open container closed",
            fridge(is_open=False),
            [*at_fridge, 'close(location="fridge_1")'],
            is_reached=True,
            open_at_start=names("fridge_1"),
        ),
        row(
            "target text said to a target listener",
            said(text="hello"),
            [*to_operator, 'say(text="hello")'],
            is_reached=True,
        ),
        row(
            "another text said",
            said(text="hello"),
            [*to_operator, 'say(text="goodbye")'],
            is_reached=False,
        ),
        row(
            "target text said to another listener",
            said(text="hello", listener=GuestName.ANGEL),
            [*to_operator, 'say(text="hello")'],
            is_reached=False,
        ),
        row(
            "result said in place of the token",
            said(text="1"),
            [*to_operator, 'count(object="fruit")', 'say(text="<result>")'],
            is_reached=True,
        ),
        row(
            "question answered",
            question_answered(PersonName.OPERATOR),
            [*to_operator, 'answer_question(person="operator")'],
            is_reached=True,
        ),
        row(
            "question not answered",
            question_answered(PersonName.OPERATOR),
            to_operator,
            is_reached=False,
        ),
        row(
            "question of another person answered",
            question_answered(GuestName.ANGEL),
            [*to_operator, 'answer_question(person="operator")'],
            is_reached=False,
        ),
    ],
)
def test_atom_is_reached_exactly_when_its_fact_holds(
    plan_verifier: PlanVerifier,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
    atom: GoalAtom,
    lines: list[str],
    open_at_start: frozenset[str],
    is_reached: bool,
) -> None:
    """
    The robot starts in the kitchen with an empty hand, and the verdict counts one
    reached command if the fact holds at the end of the plan.
    """
    plan_text = write_plan(*lines)

    report = plan_verifier.verify_plan(
        plan_text=plan_text,
        goal=single_atom_goal(atom),
        state=replace(start_state, open_containers=open_at_start),
        allowed_identifiers=allowed_identifiers,
    )

    assert report == reached_commands(plan_text=plan_text, reached=is_reached)


def find_jane() -> str:
    """
    :return: The call that finds Jane in the kitchen by her clothing.
    """
    return 'find(person="person wearing an orange coat")'


def guide_jane() -> str:
    """
    :return: The call that guides the found Jane to the bedroom.
    """
    return 'guide(person="person wearing an orange coat", destination="bedroom_1")'


def find_out_jane_pose() -> str:
    """
    :return: The call that finds out the pose of the found Jane.
    """
    return 'find_out(person="person wearing an orange coat", feature="pose")'


def escorted(*, person: str, action: PlanAction, to: str | None) -> GoalAtom:
    """
    :return: The person is escorted, to the destination if there is one.
    """
    return PersonEscortedGoal(
        person_names=names(person),
        action=action,
        destination_identifiers=names(to) if to else None,
    )


@pytest.mark.parametrize(
    ("atom", "lines", "is_reached"),
    [
        pytest.param(
            found(GuestName.JANE),
            [find_jane()],
            True,
            id="search found a target person",
        ),
        pytest.param(
            escorted(person=GuestName.JANE, action=PlanAction.GUIDE, to="bedroom_1"),
            [find_jane(), guide_jane()],
            True,
            id="guided to a target destination",
        ),
        pytest.param(
            escorted(person=GuestName.JANE, action=PlanAction.GUIDE, to=None),
            [find_jane(), guide_jane()],
            True,
            id="guided anywhere",
        ),
        pytest.param(
            escorted(person=GuestName.JANE, action=PlanAction.GUIDE, to="kitchen_1"),
            [find_jane(), guide_jane()],
            False,
            id="guided to another destination",
        ),
        pytest.param(
            escorted(person=GuestName.JANE, action=PlanAction.FOLLOW, to=None),
            [find_jane(), guide_jane()],
            False,
            id="guided instead of followed",
        ),
        pytest.param(
            escorted(person=GuestName.AXEL, action=PlanAction.GUIDE, to=None),
            [find_jane(), guide_jane()],
            False,
            id="another person guided",
        ),
        pytest.param(
            feature_found(GuestName.JANE, PersonFeature.POSE),
            [find_jane(), find_out_jane_pose()],
            True,
            id="pose of the person",
        ),
        pytest.param(
            feature_found(GuestName.JANE, PersonFeature.NAME),
            [find_jane(), find_out_jane_pose()],
            False,
            id="another feature",
        ),
        pytest.param(
            feature_found(GuestName.ANGEL, PersonFeature.POSE),
            [find_jane(), find_out_jane_pose()],
            False,
            id="pose of another person",
        ),
    ],
)
def test_person_atom_is_reached_exactly_when_its_fact_holds(
    plan_verifier: PlanVerifier,
    allowed_identifiers: frozenset[str],
    guest_state: SymbolicState,
    atom: GoalAtom,
    lines: list[str],
    is_reached: bool,
) -> None:
    """
    The robot finds Jane in the kitchen by her clothing, and then guides her to the
    bedroom or finds out her pose.
    """
    plan_text = write_plan(*lines)

    report = plan_verifier.verify_plan(
        plan_text=plan_text,
        goal=single_atom_goal(atom),
        state=guest_state,
        allowed_identifiers=allowed_identifiers,
    )

    assert report == reached_commands(plan_text=plan_text, reached=is_reached)


# %% sizes and stages
@pytest.mark.parametrize(
    ("lines", "is_reached"),
    [
        pytest.param(
            ['navigate(location="side_table_1")', 'navigate(location="desk_1")'],
            True,
            id="stages in order",
        ),
        pytest.param(
            ['navigate(location="desk_1")', 'navigate(location="side_table_1")'],
            False,
            id="second stage first",
        ),
        pytest.param(
            [
                'navigate(location="side_table_1")',
                'navigate(location="desk_1")',
                'navigate(location="kitchen_1")',
            ],
            False,
            id="last stage lost again",
        ),
        pytest.param(['navigate(location="desk_1")'], False, id="first stage skipped"),
    ],
)
def test_stages_are_reached_in_order(
    plan_verifier: PlanVerifier,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
    lines: list[str],
    is_reached: bool,
) -> None:
    """
    The first stage has to hold at some moment, and the last stage in the final moment.
    """
    plan_text = write_plan(*lines)
    goal = instruction_goal(
        command_goal(
            (robot_at("side_table_1"),),
            (robot_at("desk_1"),),
        )
    )

    report = plan_verifier.verify_plan(
        plan_text=plan_text,
        goal=goal,
        state=start_state,
        allowed_identifiers=allowed_identifiers,
    )

    assert report == reached_commands(plan_text=plan_text, reached=is_reached)


@pytest.mark.parametrize("stage_count", [0, 3])
def test_command_goal_with_too_few_or_too_many_stages_raises(
    stage_count: int,
) -> None:
    """
    A command has one or two stages.
    """
    with pytest.raises(GoalSizeOutOfRange):
        command_goal(*((),) * stage_count)


@pytest.mark.parametrize("command_count", [0, 4])
def test_instruction_goal_with_too_few_or_too_many_commands_raises(
    command_count: int,
) -> None:
    """
    An instruction has one to three commands.
    """
    with pytest.raises(GoalSizeOutOfRange):
        instruction_goal(*(command_goal(()),) * command_count)


# %% reports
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
    report = plan_verifier.verify_plan(
        plan_text=plan_text,
        goal=single_atom_goal(robot_at("kitchen_1")),
        state=start_state,
        allowed_identifiers=allowed_identifiers,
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
    plan_text = write_plan(*fetch_apple(), "", 'open(location="fridge_1")')

    report = plan_verifier.verify_plan(
        plan_text=plan_text,
        goal=single_atom_goal(robot_at("kitchen_1")),
        state=start_state,
        allowed_identifiers=allowed_identifiers,
    )

    assert report == FailedStep(step_index=2, failure=FailureKind.WRONG_LOCATION)


def test_failing_step_counts_the_commands_the_plan_finished_before_it(
    plan_verifier: PlanVerifier,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
) -> None:
    """
    The plan reaches the goal of its first command and fails in the second of two.

    The goal of a command that the plan did not finish does not count, even if it holds.
    """
    at_table, at_desk = (
        command_goal((robot_at(place),)) for place in ("side_table_1", "desk_1")
    )
    failing_step = 'open(location="fridge_1")'

    finished, unfinished = (
        plan_verifier.verify_plan(
            plan_text=write_plan(*lines),
            goal=instruction_goal(at_table, at_desk),
            state=start_state,
            allowed_identifiers=allowed_identifiers,
        )
        for lines in (
            (*fetch_apple(), "", failing_step),
            (*fetch_apple(), failing_step),
        )
    )

    assert finished == FailedStep(
        step_index=2, failure=FailureKind.WRONG_LOCATION, reached_command_share=0.5
    )
    assert unfinished == FailedStep(
        step_index=2, failure=FailureKind.WRONG_LOCATION, reached_command_share=0.0
    )


@pytest.mark.parametrize(
    ("goal_atoms", "lines", "open_at_start", "left_open", "is_reached"),
    [
        pytest.param(
            [
                ObjectDeliveredGoal(
                    object_identifiers=names("tomato_1"),
                    person_names=names(PersonName.OPERATOR),
                )
            ],
            [*fetch_tomato(), *hand_over_tomato()],
            names(),
            names("fridge_1"),
            True,
            id="container the plan opens and leaves open",
        ),
        pytest.param(
            [fridge(is_open=True)],
            [*fetch_tomato(), *hand_over_tomato()],
            names(),
            names(),
            True,
            id="container a goal keeps open",
        ),
        pytest.param(
            [
                ObjectDeliveredGoal(
                    object_identifiers=names("tomato_1"),
                    person_names=names(PersonName.OPERATOR),
                ),
                fridge(is_open=False),
            ],
            [*fetch_tomato(), *hand_over_tomato()],
            names(),
            names("fridge_1"),
            True,
            id="container a goal keeps closed",
        ),
        pytest.param(
            [
                ObjectDeliveredGoal(
                    object_identifiers=names("tomato_1"),
                    person_names=names(PersonName.OPERATOR),
                )
            ],
            [
                'navigate(location="fridge_1")',
                'find(object="tomato")',
                'pick_up(object="tomato")',
                *hand_over_tomato(),
            ],
            names("fridge_1"),
            names(),
            True,
            id="container that was open at the start",
        ),
        pytest.param(
            [
                ObjectDeliveredGoal(
                    object_identifiers=names("tomato_1"),
                    person_names=names(PersonName.OPERATOR),
                )
            ],
            [*fetch_tomato(), 'close(location="fridge_1")', *hand_over_tomato()],
            names(),
            names(),
            True,
            id="container closed before the handover",
        ),
        pytest.param(
            [
                ObjectDeliveredGoal(
                    object_identifiers=names("apple_1"),
                    person_names=names(PersonName.OPERATOR),
                )
            ],
            [*fetch_tomato(), 'close(location="fridge_1")', *hand_over_tomato()],
            names(),
            names(),
            False,
            id="command missed with everything closed",
        ),
    ],
)
def test_containers_the_plan_opens_and_leaves_open_are_reported(
    plan_verifier: PlanVerifier,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
    goal_atoms: list[GoalAtom],
    lines: list[str],
    open_at_start: frozenset[str],
    left_open: frozenset[str],
    is_reached: bool,
) -> None:
    """
    A fridge the plan opens has to be closed unless the goal asks for it to stand open,
    and a fridge that stood open at the start need not be closed.
    """
    plan_text = write_plan(*lines)

    report = plan_verifier.verify_plan(
        plan_text=plan_text,
        goal=instruction_goal(command_goal(tuple(goal_atoms))),
        state=replace(start_state, open_containers=open_at_start),
        allowed_identifiers=allowed_identifiers,
    )

    assert report == (
        ContainersLeftOpen(container_identifiers=left_open)
        if left_open
        else reached_commands(plan_text=plan_text, reached=is_reached)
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
    at_desk = command_goal((robot_at("desk_1"),))

    report = plan_verifier.verify_plan(
        plan_text=plan_text,
        goal=instruction_goal(at_desk, at_desk),
        state=start_state,
        allowed_identifiers=allowed_identifiers,
    )

    assert report == reached_commands(plan_text=plan_text, reached=1, commands=2)


# %% remaining steps
@pytest.mark.parametrize(
    ("atom", "held_object_identifier", "expected_steps"),
    [
        pytest.param(robot_at("kitchen_1"), None, 0, id="holds"),
        pytest.param(robot_at("desk_1"), None, 1, id="does not hold"),
        pytest.param(
            ObjectPlacedGoal(
                object_identifiers=names("orange_1"), place_identifiers=names("desk_1")
            ),
            None,
            0,
            id="object already placed",
        ),
        pytest.param(placed(place="desk_1"), None, 2, id="object to pick up and place"),
        pytest.param(
            placed(place="desk_1"), "apple_1", 1, id="object held and to place"
        ),
        pytest.param(delivered(), None, 2, id="object to pick up and give"),
        pytest.param(delivered(), "apple_1", 1, id="object held and to give"),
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
        goal=command_goal(
            (robot_at("kitchen_1"),),
            (robot_at("desk_1"),),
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


# %% planner
class StartingSituation(Enum):
    """
    Where the robot and the people start, and which containers stand open.
    """

    DEFAULT = auto()
    """The shared start state, the robot in the kitchen and the operator in the bedroom."""
    GUESTS = auto()
    """The shared state with three guests."""
    KITCHEN_TOGETHER = auto()
    """The robot and the operator in the kitchen."""
    BEDROOM_TOGETHER = auto()
    """The robot and the operator in the bedroom."""
    FRIDGE_OPEN = auto()
    """The shared start state with the fridge open."""


@dataclass(kw_only=True)
class PlanCase:
    """
    A goal, the situation it is planned in, and the plan the search has to find.
    """

    goal: InstructionGoal
    """What the instruction asks for."""
    expected_lines: list[str]
    """The calls of the plan, with an empty line between command blocks."""
    situation: StartingSituation = StartingSituation.DEFAULT
    """Where the planning starts."""
    hidden_identifiers: frozenset[str] = field(default_factory=frozenset)
    """Identifiers the map does not show to the robot."""

    def state(
        self,
        *,
        world_graph: WorldGraph,
        start_state: SymbolicState,
        guest_state: SymbolicState,
    ) -> SymbolicState:
        """
        :return: The state the search starts from.
        """
        together = {
            StartingSituation.KITCHEN_TOGETHER: "kitchen_1",
            StartingSituation.BEDROOM_TOGETHER: "bedroom_1",
        }
        if self.situation in together:
            return SymbolicState.from_world_graph(
                world_graph=world_graph,
                robot_location=together[self.situation],
                operator_location=together[self.situation],
            )
        if self.situation is StartingSituation.GUESTS:
            return guest_state
        if self.situation is StartingSituation.FRIDGE_OPEN:
            return replace(start_state, open_containers=names("fridge_1"))
        return start_state


def tell_result(
    *,
    text: str,
    vocabulary: CommandVocabulary,
    assumed_people: tuple[PersonState, ...] = (),
) -> InstructionGoal:
    """
    :return: The goal to tell the operator the text or the result of the command.
    """
    return instruction_goal(
        command_goal(
            (
                SpeechDeliveredGoal(
                    texts=names(text, SayToken.RESULT),
                    listener_names=names(PersonName.OPERATOR),
                ),
            ),
            assumed_people=assumed_people,
            vocabulary=vocabulary,
        )
    )


def desk_stages(first: str) -> InstructionGoal:
    """
    :return: The goal to be at the first target and then at the desk.
    """
    return instruction_goal(
        command_goal(
            (robot_at(first),),
            (robot_at("desk_1"),),
            vocabulary=CommandVocabulary(
                location_identifiers=names("side_table_1", "desk_1")
            ),
        )
    )


def case(case_id: str, **fields: object) -> ParameterSet:
    """
    :return: The plan case with the fields, named by the id.
    """
    return pytest.param(PlanCase(**fields), id=case_id)


def plan_cases() -> list[ParameterSet]:
    """
    :return: The plans that cover each kind of goal.
    """
    apple_vocabulary = CommandVocabulary(
        location_identifiers=names("side_table_1", "desk_1"),
        object_names=names("apple_1"),
    )
    fridge_open = command_goal(
        (fridge(is_open=True),),
        vocabulary=CommandVocabulary(location_identifiers=names("fridge_1")),
    )
    return [
        case(
            "visible object placed",
            goal=instruction_goal(
                command_goal((placed(place="desk_1"),), vocabulary=apple_vocabulary)
            ),
            expected_lines=[
                *fetch_apple(),
                'navigate(location="desk_1")',
                'place(object="apple_1", location="desk_1")',
            ],
        ),
        case(
            "operator not moved",
            goal=instruction_goal(
                command_goal(
                    (delivered(),),
                    vocabulary=CommandVocabulary(
                        location_identifiers=names("side_table_1"),
                        object_names=names("apple_1"),
                    ),
                )
            ),
            situation=StartingSituation.KITCHEN_TOGETHER,
            expected_lines=[
                *fetch_apple(),
                'navigate(person="operator")',
                'give(object="apple_1", person="operator")',
            ],
        ),
        case(
            "hidden object fetched and container closed",
            goal=instruction_goal(tomato_command()),
            hidden_identifiers=names("tomato_1"),
            expected_lines=[
                *fetch_tomato(),
                'close(location="fridge_1")',
                *hand_over_tomato(),
            ],
        ),
        case(
            "later command finds what an earlier command assumed",
            goal=instruction_goal(
                replace(fridge_open, assumed_objects=(assumed_tomato(),)),
                replace(tomato_command(), assumed_objects=()),
            ),
            hidden_identifiers=names("tomato_1"),
            expected_lines=[
                'navigate(location="fridge_1")',
                'open(location="fridge_1")',
                "",
                'find(object="tomato")',
                'pick_up(object="tomato")',
                *hand_over_tomato(),
            ],
        ),
        case(
            "container the goal keeps open",
            goal=instruction_goal(
                command_goal(
                    (fridge(is_open=True),),
                    vocabulary=CommandVocabulary(
                        location_identifiers=names("fridge_1")
                    ),
                )
            ),
            expected_lines=[
                'navigate(location="fridge_1")',
                'open(location="fridge_1")',
            ],
        ),
        case(
            "container open at the start",
            goal=instruction_goal(
                command_goal(
                    (robot_at("desk_1"),),
                    vocabulary=CommandVocabulary(location_identifiers=names("desk_1")),
                )
            ),
            situation=StartingSituation.FRIDGE_OPEN,
            expected_lines=['navigate(location="desk_1")'],
        ),
        case(
            "stage on the way",
            goal=desk_stages("side_table_1"),
            expected_lines=[
                'navigate(location="side_table_1")',
                'navigate(location="desk_1")',
            ],
        ),
        case(
            "stage reached by the start",
            goal=desk_stages("kitchen_1"),
            expected_lines=['navigate(location="desk_1")'],
        ),
        case(
            "second command planned from where the first ended",
            goal=instruction_goal(
                command_goal(
                    (found("apple_1"),),
                    vocabulary=apple_vocabulary,
                ),
                command_goal((placed(place="desk_1"),), vocabulary=apple_vocabulary),
            ),
            expected_lines=[
                'find(object="apple_1")',
                "",
                'pick_up(object="apple_1")',
                'navigate(location="desk_1")',
                'place(object="apple_1", location="desk_1")',
            ],
        ),
        case(
            "question answered where the person waits",
            goal=instruction_goal(
                command_goal((question_answered(PersonName.OPERATOR),))
            ),
            expected_lines=[
                'navigate(person="operator")',
                'answer_question(person="operator")',
            ],
        ),
        case(
            "count where the person waits",
            goal=tell_result(
                text="1",
                vocabulary=CommandVocabulary(
                    object_counts=frozenset(
                        {CountRequest(words="fruit", location_identifier="bedroom_1")}
                    )
                ),
            ),
            expected_lines=[
                'navigate(person="operator")',
                'count(object="fruit")',
                'say(text="<result>")',
            ],
        ),
        case(
            "count where the command asks",
            goal=tell_result(
                text="1",
                vocabulary=CommandVocabulary(
                    location_identifiers=names("kitchen_1"),
                    object_counts=frozenset(
                        {CountRequest(words="knife", location_identifier="kitchen_1")}
                    ),
                ),
            ),
            situation=StartingSituation.BEDROOM_TOGETHER,
            expected_lines=[
                'navigate(location="kitchen_1")',
                'count(object="knife")',
                'navigate(person="operator")',
                'say(text="<result>")',
            ],
        ),
        case(
            "compare where the command asks",
            goal=tell_result(
                text="apple",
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
            situation=StartingSituation.BEDROOM_TOGETHER,
            expected_lines=[
                'navigate(location="side_table_1")',
                'find(object="fruit", superlative="biggest")',
                'navigate(person="operator")',
                'say(text="<result>")',
            ],
        ),
        case(
            "person found first and guided",
            goal=instruction_goal(
                command_goal(
                    (
                        PersonEscortedGoal(
                            person_names=names(GuestName.ANGEL, "assumed_person_1"),
                            action=PlanAction.GUIDE,
                            destination_identifiers=names("kitchen_1"),
                        ),
                    ),
                    assumed_people=(assumed_waving_person(),),
                    vocabulary=CommandVocabulary(
                        location_identifiers=names("bedroom_1", "kitchen_1"),
                        person_names=names("waving person"),
                    ),
                )
            ),
            situation=StartingSituation.GUESTS,
            expected_lines=[
                'navigate(location="bedroom_1")',
                'find(person="waving person")',
                'guide(person="waving person", destination="kitchen_1")',
            ],
        ),
        case(
            "result about a person never seen",
            goal=waving_person_goal(),
            situation=StartingSituation.GUESTS,
            expected_lines=[
                'navigate(location="bedroom_1")',
                'find(person="waving person")',
                'find_out(person="waving person", feature="name")',
                'navigate(person="operator")',
                'say(text="<result>")',
            ],
        ),
    ]


@pytest.mark.parametrize("plan_case", plan_cases())
def test_planner_finds_the_plan_that_reaches_the_goal(
    planner: AStarPlanner,
    plan_verifier: PlanVerifier,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
    guest_state: SymbolicState,
    plan_case: PlanCase,
) -> None:
    """
    The plan is the shortest that reaches the goal with what the map shows, and the
    verdict on it counts every command as reached.
    """
    state = plan_case.state(
        world_graph=planner.world_graph,
        start_state=start_state,
        guest_state=guest_state,
    )
    revealed = allowed_identifiers - plan_case.hidden_identifiers

    plan = planner.plan_instruction(
        goal=plan_case.goal, state=state, allowed_identifiers=revealed
    )

    assert plan.to_python_text() == write_plan(*plan_case.expected_lines)
    assert plan_verifier.verify_plan(
        plan_text=plan.to_python_text(),
        goal=plan_case.goal,
        state=state,
        allowed_identifiers=revealed,
    ) == reached_commands(
        plan_text=plan.to_python_text(),
        reached=len(plan_case.goal.commands),
        commands=len(plan_case.goal.commands),
    )


def test_plan_does_not_depend_on_where_hidden_things_really_are(
    planner: AStarPlanner,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
    guest_state: SymbolicState,
) -> None:
    """
    Moving the hidden tomato in the truth to the desk, or adding three guests, leaves
    the plan as it was.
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

    def plan_in(*, goal: InstructionGoal, state: SymbolicState) -> object:
        """
        :return: The plan for the goal from the state.
        """
        return planner.plan_instruction(
            goal=goal, state=state, allowed_identifiers=allowed_identifiers
        )

    tomato = instruction_goal(tomato_command())
    waving = waving_person_goal()
    assert plan_in(goal=tomato, state=moved) == plan_in(goal=tomato, state=start_state)
    assert plan_in(goal=waving, state=guest_state) == plan_in(
        goal=waving, state=start_state
    )


def test_planner_gives_up_on_a_goal_it_cannot_reach(
    world_graph: WorldGraph,
    allowed_identifiers: frozenset[str],
    start_state: SymbolicState,
) -> None:
    """
    No step brings the robot to a place the world lacks, so the search stops at its
    limit.
    """
    goal = instruction_goal(
        command_goal(
            (robot_at("garage_1"),),
            vocabulary=CommandVocabulary(
                location_identifiers=names("desk_1", "side_table_1")
            ),
        )
    )
    planner = AStarPlanner(world_graph=world_graph, maximum_expanded_states=50)

    plan = planner.plan_instruction(
        goal=goal, state=start_state, allowed_identifiers=allowed_identifiers
    )

    assert plan is None
