"""
Writing plans as text and reading them back.
"""

from __future__ import annotations

import sys

import pytest
from cramspeech.plan_dataset.exceptions import (
    MalformedPlanStatement,
    PlanLanguageError,
    UnknownPlanStep,
)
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
from krrood.utils import recursive_subclasses


# %% steps
def steps_by_line() -> dict[str, PlanStep]:
    """
    :return: Lines of plan text with the step each one calls, at least one per step
        class.
    """
    return {
        'navigate(location="fridge_1")': NavigateToLocationStep(
            location_name="fridge_1"
        ),
        'navigate(person="operator")': NavigateToPersonStep(
            person_name=PersonName.OPERATOR
        ),
        'open(location="fridge_1")': OpenStep(location_name="fridge_1"),
        'close(location="fridge_1")': CloseStep(location_name="fridge_1"),
        'find(object="apple")': FindObjectStep(object_name="apple"),
        'find(object="apple", superlative="biggest")': FindObjectStep(
            object_name="apple", superlative=ObjectSuperlative.BIGGEST
        ),
        'find(person="waving person")': FindPersonStep(
            person_descriptor="waving person"
        ),
        'pick_up(object="apple_1")': PickUpStep(object_name="apple_1"),
        'place(object="apple_1", location="table_1")': PlaceStep(
            object_name="apple_1", location_name="table_1"
        ),
        'give(object="apple_1", person="operator")': GiveStep(
            object_name="apple_1", person_name=PersonName.OPERATOR
        ),
        'count(object="mug")': CountObjectsStep(object_name="mug"),
        'count(person="sitting persons")': CountPeopleStep(
            person_descriptor="sitting persons"
        ),
        'find_out(person="alice", feature="pose")': FindOutStep(
            person_name="alice", feature=PersonFeature.POSE
        ),
        'say(text="Do you like tea?")': SayStep(text="Do you like tea?"),
        'say(text="<not_found>")': SayStep(text=SayToken.NOT_FOUND),
        'say(text="<cannot_do>")': SayStep(text=SayToken.CANNOT_DO),
        'answer_question(person="alice")': AnswerQuestionStep(person_name="alice"),
        'follow(person="alice")': FollowStep(person_name="alice"),
        'follow(person="alice", destination="kitchen_1")': FollowStep(
            person_name="alice", destination="kitchen_1"
        ),
        'guide(person="alice", destination="bedroom_1")': GuideStep(
            person_name="alice", destination="bedroom_1"
        ),
    }


@pytest.mark.parametrize(("line", "step"), steps_by_line().items())
def test_a_step_is_written_as_its_line_and_read_back_from_it(
    line: str, step: PlanStep
) -> None:
    """
    A step and its line of plan text stand for each other, although two steps may share
    an action name.
    """
    assert step.render_call() == line
    assert PlanStep.parse_call(line=line) == step


def test_every_action_and_every_step_class_has_a_line() -> None:
    """
    No action is without a step that calls it, and no step class is missing from
    :func:`steps_by_line`.
    """
    steps = steps_by_line().values()

    assert {step.action_name for step in steps} == set(PlanAction)
    assert {type(step) for step in steps} == set(recursive_subclasses(PlanStep))


@pytest.mark.parametrize("token", SayToken)
def test_a_speech_token_is_read_as_its_member(token: SayToken) -> None:
    """
    The runtime tells a token from literal words by its type, which equality to the same
    text does not show.
    """
    step = PlanStep.parse_call(line=SayStep(text=token).render_call())

    assert isinstance(step, SayStep)
    assert step.text is token


def test_a_value_of_a_closed_vocabulary_is_read_as_its_member() -> None:
    """
    Superlatives and person features are read as enum members instead of text.
    """
    find_step = PlanStep.parse_call(line='find(object="apple", superlative="thinnest")')
    find_out_step = PlanStep.parse_call(
        line='find_out(person="alice", feature="clothing")'
    )

    assert isinstance(find_step, FindObjectStep)
    assert find_step.superlative is ObjectSuperlative.THINNEST
    assert isinstance(find_out_step, FindOutStep)
    assert find_out_step.feature is PersonFeature.CLOTHING


# %% lines that call no step
@pytest.mark.parametrize(
    ("line", "expected_error"),
    [
        pytest.param('dance(location="kitchen_1")', UnknownPlanStep, id="no action"),
        pytest.param('pick_up(person="operator")', UnknownPlanStep, id="no such call"),
        pytest.param(
            'place(location="table_1", object="apple_1")',
            UnknownPlanStep,
            id="required keywords swapped",
        ),
        pytest.param(
            'find(superlative="biggest", object="apple")',
            UnknownPlanStep,
            id="optional keyword first",
        ),
        pytest.param(
            'navigate(foo="kitchen_1")', MalformedPlanStatement, id="no keyword"
        ),
        pytest.param("answer_question()", MalformedPlanStatement, id="no argument"),
        pytest.param(
            'give(object="apple_1")', MalformedPlanStatement, id="argument missing"
        ),
        pytest.param(
            'navigate(location="kitchen_1", object="apple_1")',
            MalformedPlanStatement,
            id="argument too many",
        ),
        pytest.param(
            'navigate(location="kitchen_1", location="bedroom_1")',
            MalformedPlanStatement,
            id="keyword repeated",
        ),
        pytest.param(
            'find(object="apple", superlative="fastest")',
            MalformedPlanStatement,
            id="value outside its vocabulary",
        ),
        pytest.param(
            "navigate(location=kitchen_1)", MalformedPlanStatement, id="no quotes"
        ),
        pytest.param(
            "navigate(location='kitchen_1')", MalformedPlanStatement, id="single quotes"
        ),
        pytest.param(
            'navigate(location="kitchen_1"',
            MalformedPlanStatement,
            id="parenthesis not closed",
        ),
        pytest.param(
            'navigate(location="kitchen_1") trailing',
            MalformedPlanStatement,
            id="text after the call",
        ),
    ],
)
def test_a_line_that_calls_no_step_is_rejected(
    line: str, expected_error: type[PlanLanguageError]
) -> None:
    """
    A line outside the plan language raises an error of the plan language, never a raw
    parsing error.
    """
    with pytest.raises(expected_error):
        PlanStep.parse_call(line=line)


# %% plans
def test_commands_are_separated_by_a_blank_line() -> None:
    """
    The steps of a command stand on lines of their own, and a blank line starts the next
    command.
    """
    fetch = CommandPlan(
        steps=(
            NavigateToLocationStep(location_name="table_1"),
            PickUpStep(object_name="apple_1"),
        )
    )
    answer = CommandPlan(steps=(AnswerQuestionStep(person_name="alice"),))
    plan = InstructionPlan(commands=(fetch, answer))

    assert plan.to_python_text() == (
        'navigate(location="table_1")\n'
        'pick_up(object="apple_1")\n'
        "\n"
        'answer_question(person="alice")'
    )
    assert InstructionPlan.from_python_text(text=plan.to_python_text()) == plan


@pytest.mark.parametrize("first_code_point", range(0, sys.maxunicode + 1, 0x10000))
def test_every_character_in_a_value_is_read_back(first_code_point: int) -> None:
    """
    A value may hold any Unicode character, quotes and line separators included, without
    ending its line or its command.
    """
    characters = "".join(map(chr, range(first_code_point, first_code_point + 0x10000)))
    command = CommandPlan(steps=(SayStep(text=characters), SayStep(text=characters)))
    plan = InstructionPlan(commands=(command, command))

    assert InstructionPlan.from_python_text(text=plan.to_python_text()) == plan


@pytest.mark.parametrize(
    ("text", "expected_error"),
    [
        pytest.param("", MalformedPlanStatement, id="no text"),
        pytest.param(
            'navigate(location="kitchen_1")\n\n',
            MalformedPlanStatement,
            id="command without steps",
        ),
        pytest.param(
            'navigate(location="kitchen_1")\ndance(location="kitchen_1")',
            UnknownPlanStep,
            id="line that calls no step",
        ),
    ],
)
def test_text_that_is_no_plan_is_returned_or_raised_as_its_error(
    text: str, expected_error: type[PlanLanguageError]
) -> None:
    """
    Reading hands back the error that parsing raises, so a caller can count unreadable
    text without catching.
    """
    assert type(InstructionPlan.read_python_text(text=text)) is expected_error
    with pytest.raises(expected_error):
        InstructionPlan.from_python_text(text=text)
