"""
Planning conversations: assistant turns written as text and read back, whole
conversations in the chat format of Qwen, and the conversations of an oracle.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from cramspeech.plan_dataset.commands import DrawnInstruction, UtteranceStyle
from cramspeech.plan_dataset.dataset import (
    AssistantTurn,
    MultiTurnChatFormatter,
    OracleTrajectoryBuilder,
    PlanningConversation,
    PlanTurn,
    QueryExchange,
    QueryTurn,
    ReasoningFormat,
)
from cramspeech.plan_dataset.domain import SituationKind, SymbolicState
from cramspeech.plan_dataset.exceptions import (
    MalformedPlanStatement,
    MalformedToolCall,
)
from cramspeech.plan_dataset.plan_language import InstructionPlan
from cramspeech.plan_dataset.planning import CommandGoal, InstructionGoal, RobotAtGoal
from cramspeech.plan_dataset.world import (
    PlaceCapability,
    WorldGraph,
    WorldQuery,
    WorldQueryEngine,
)

from .conftest import reveal_everything


# %% turns
@pytest.fixture
def query_turn() -> QueryTurn:
    """
    :return: A turn that asks for the open containers of the kitchen and for a crème
        brûlée anywhere.
    """
    return QueryTurn(
        queries=(
            WorldQuery(room="kitchen", capability=PlaceCapability.OPENABLE),
            WorldQuery(object_name="crème brûlée"),
        )
    )


@pytest.fixture
def plan_turn() -> PlanTurn:
    """
    :return: A turn with a plan of two commands.
    """
    return PlanTurn(
        plan=InstructionPlan.from_python_text(
            text='navigate(location="fridge_1")\nopen(location="fridge_1")\n\n'
            'navigate(location="kitchen_1")'
        )
    )


# %% writing
def test_tool_calls_are_written_as_the_chat_template_of_qwen_writes_them(
    query_turn: QueryTurn,
) -> None:
    """
    Each query is one call of the world query tool with only the filters it sets.
    """
    assert query_turn.render_text() == (
        "<tool_call>\n"
        '{"name": "query_world", "arguments": {"room": "kitchen", "capability": "openable"}}\n'
        "</tool_call>\n"
        "<tool_call>\n"
        '{"name": "query_world", "arguments": {"object_name": "crème brûlée"}}\n'
        "</tool_call>"
    )


def test_reasoning_is_left_out_without_think_tags(plan_turn: PlanTurn) -> None:
    """
    A turn without think tags holds only its plan, even if the model reasoned.
    """
    thought = PlanTurn(reasoning="The fridge is closed.", plan=plan_turn.plan)

    assert thought.render_text() == plan_turn.plan.to_python_text()


# %% reading back
@pytest.mark.parametrize("turn_name", ["query_turn", "plan_turn"])
def test_turn_without_reasoning_reads_back_to_itself(
    turn_name: str, request: pytest.FixtureRequest
) -> None:
    """
    A turn written without think tags reads back to the same turn, in either format.
    """
    turn = request.getfixturevalue(turn_name)

    for reasoning_format in ReasoningFormat:
        assert (
            AssistantTurn.read_text(
                text=turn.render_text(reasoning_format=reasoning_format),
                reasoning_format=reasoning_format,
            )
            == turn
        )


@pytest.mark.parametrize("turn_name", ["query_turn", "plan_turn"])
def test_turn_with_reasoning_reads_back_to_itself(
    turn_name: str, request: pytest.FixtureRequest
) -> None:
    """
    A turn written with its reasoning in think tags reads back to the same turn.
    """
    turn = request.getfixturevalue(turn_name)
    thought = replace(turn, reasoning="First the kitchen.\nThen the fridge.")
    text = thought.render_text(reasoning_format=ReasoningFormat.THINK_TAGS)

    assert (
        AssistantTurn.read_text(text=text, reasoning_format=ReasoningFormat.THINK_TAGS)
        == thought
    )


# %% broken text
@pytest.mark.parametrize(
    "text",
    [
        '<tool_call>\n{"name": "query_world", "arguments": {"room": "kitchen"}}',
        '<tool_call>\n{"name": "query_world", "arguments": {"room": "kitchen"}}\n</tool>',
        '<tool_call>\n{"name": "ask_world", "arguments": {"room": "kitchen"}}\n</tool_call>',
        '<tool_call>\n{"name": "query_world", "arguments": {"color": "red"}}\n</tool_call>',
        '<tool_call>\n{"name": "query_world", "arguments": {"room": "a", "room": "b"}}\n</tool_call>',
        '<tool_call>\n{"name": "query_world", "arguments": {"capability": "edible"}}\n</tool_call>',
        '<tool_call>\n{"name": "query_world", "arguments": {"room": 3}}\n</tool_call>',
        '<tool_call>\n{"name": "query_world", "arguments": {"room": "kitchen}}\n</tool_call>',
    ],
)
def test_broken_tool_call_is_returned_as_an_error(text: str) -> None:
    """
    A tool call that the world query tool does not take is returned, not raised.
    """
    assert isinstance(AssistantTurn.read_text(text=text), MalformedToolCall)


@pytest.mark.parametrize(
    "text, reasoning_format",
    [
        ("", ReasoningFormat.NONE),
        ('navigate(location="fridge_1"', ReasoningFormat.NONE),
        (
            '<think>\nThe fridge.\n</think>\nnavigate(location="fridge_1")',
            ReasoningFormat.NONE,
        ),
        (
            '<think>\nThe fridge.\nnavigate(location="fridge_1")',
            ReasoningFormat.THINK_TAGS,
        ),
    ],
)
def test_broken_plan_is_returned_as_an_error(
    text: str, reasoning_format: ReasoningFormat
) -> None:
    """
    Text that is neither tool calls nor a plan after the allowed reasoning is returned,
    not raised.
    """
    result = AssistantTurn.read_text(text=text, reasoning_format=reasoning_format)

    assert isinstance(result, MalformedPlanStatement)


# %% chat format
def test_conversation_is_written_as_the_chat_template_of_qwen_writes_it(
    query_turn: QueryTurn, plan_turn: PlanTurn
) -> None:
    """
    The answers to the calls of one turn share one user message, and the reasoning
    stands in front of the calls and the plan.
    """
    conversation = PlanningConversation(
        instruction="Open the fridge.",
        exchanges=(
            QueryExchange(
                turn=replace(query_turn, reasoning="Where is it?"),
                responses=("kitchen_1: fridge_1 [closed]", "No place matches."),
            ),
        ),
        plan_turn=plan_turn,
    )
    formatter = MultiTurnChatFormatter(
        system_prompt="Plan.", reasoning_format=ReasoningFormat.THINK_TAGS
    )

    assert formatter.render_conversation(conversation=conversation) == (
        "<|im_start|>system\nPlan.<|im_end|>\n"
        "<|im_start|>user\nOpen the fridge.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\nWhere is it?\n</think>\n"
        f"{query_turn.render_text()}<|im_end|>\n"
        "<|im_start|>user\n"
        "<tool_response>\nkitchen_1: fridge_1 [closed]\n</tool_response>\n"
        "<tool_response>\nNo place matches.\n</tool_response><|im_end|>\n"
        f"<|im_start|>assistant\n{plan_turn.render_text()}<|im_end|>\n"
    )


# %% oracle
def test_oracle_asks_for_each_location_before_the_plan_names_it(
    world_graph: WorldGraph, start_state: SymbolicState
) -> None:
    """
    The oracle asks for the object the plan looks for where it does, for furniture by
    its type, and not again for a room an answer already named.
    """
    plan = InstructionPlan.from_python_text(
        text='navigate(location="side_table_1")\nfind(object="apple")\n'
        'navigate(location="desk_1")\nnavigate(location="kitchen_1")'
    )
    drawn_instruction = DrawnInstruction(
        sentence="Find an apple, go to the desk and come back to the kitchen.",
        goal=InstructionGoal(
            commands=(
                CommandGoal(
                    stages=(
                        (RobotAtGoal(target_identifiers=frozenset({"kitchen_1"})),),
                    )
                ),
            )
        ),
        state=start_state,
        allowed_identifiers=reveal_everything(world_graph=world_graph),
        plan=plan,
        situation_kind=SituationKind.CLEAN_MAP,
        style=UtteranceStyle.OFFICIAL,
        command_paths=(),
        composed_command_count=0,
        needs_world_query=True,
    )
    queries = (WorldQuery(object_name="apple"), WorldQuery(place="desk"))
    engine = WorldQueryEngine(world_graph=world_graph)

    assert OracleTrajectoryBuilder(world_graph=world_graph).build_conversation(
        drawn_instruction=drawn_instruction
    ) == PlanningConversation(
        instruction=drawn_instruction.sentence,
        exchanges=tuple(
            QueryExchange(
                turn=QueryTurn(queries=(query,)),
                responses=(engine.execute_query(query=query).text,),
            )
            for query in queries
        ),
        plan_turn=PlanTurn(plan=plan),
    )
