"""
What the plan model makes of the turns its language model writes for an instruction.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from cramspeech.inference.plan_model import PlanModel
from cramspeech.planning_core.conversation import (
    ChatMessage,
    ChatRole,
    MultiTurnChatFormatter,
    PlanningConversation,
    PlanTurn,
    QueryExchange,
    QueryTurn,
)
from cramspeech.planning_core.exceptions import (
    MalformedPlanStatement,
)
from cramspeech.planning_core.plan_language import (
    InstructionPlan,
)
from cramspeech.planning_core.world import (
    LocatedSearch,
    ObjectNode,
    PlaceCapability,
    PlaceNode,
    QuerySignature,
    RoomKind,
    RoomNode,
    WorldGraph,
    WorldQuery,
    WorldQueryEngine,
    WorldResponseFormat,
)

from ..dataset.language_model_stand_ins import LanguageModelWritingTurns


# %% World
@pytest.fixture
def kitchen() -> WorldGraph:
    """
    :return: A kitchen with a table that holds an apple.
    """
    return WorldGraph(
        world_identifier="kitchen",
        source_digest="",
        rooms=(RoomNode(identifier="kitchen_1", kind=RoomKind.KITCHEN),),
        places=(
            PlaceNode(
                identifier="table_1",
                label="table",
                room_identifier="kitchen_1",
                capabilities=frozenset({PlaceCapability.SUPPORTING_SURFACE}),
            ),
        ),
        objects=(
            ObjectNode(identifier="apple_1", label="apple", place_identifier="table_1"),
        ),
    )


# %% Plans
def test_model_queries_the_world_and_then_plans(kitchen: WorldGraph) -> None:
    """
    The answer to a query goes back to the model in the next prompt, and the turn with
    the plan ends the conversation.
    """
    query_turn = QueryTurn(queries=(WorldQuery(object_name="apple"),))
    plan_turn = PlanTurn(
        plan=InstructionPlan.from_python_text(
            text='navigate(location="table_1")\npick_up(object="apple_1")'
        )
    )
    language_model = LanguageModelWritingTurns(
        turns=[query_turn.render_text(), plan_turn.render_text()]
    )
    plan_model = PlanModel(model_path=Path("plan_model.gguf"))
    plan_model.language_model = language_model

    conversation = plan_model.plan_instruction(
        instruction="Take the apple.", world_graph=kitchen, robot_location="kitchen_1"
    )

    exchange = QueryExchange(
        turn=query_turn,
        responses=(
            WorldQueryEngine(world_graph=kitchen)
            .execute_query(query=WorldQuery(object_name="apple"))
            .text,
        ),
    )
    assert conversation == PlanningConversation(
        instruction="Take the apple.",
        robot_location="kitchen_1",
        exchanges=(exchange,),
        plan_turn=plan_turn,
    )
    assert language_model.prompts[1] == MultiTurnChatFormatter().render_prompt(
        instruction="Take the apple.", robot_location="kitchen_1", exchanges=(exchange,)
    )


def test_model_searches_in_the_variant_it_was_trained_on(kitchen: WorldGraph) -> None:
    """
    The model reads a call with a word and gets the answer in its answer format.
    """
    query = LocatedSearch(query="apple", location="kitchen")
    query_turn = QueryTurn(queries=(query,))
    plan_turn = PlanTurn(
        plan=InstructionPlan.from_python_text(text='navigate(location="table_1")')
    )
    plan_model = PlanModel(
        model_path=Path("plan_model.gguf"),
        query_signature=QuerySignature.QUERY_AND_LOCATION,
        response_format=WorldResponseFormat.JSON,
    )
    plan_model.language_model = LanguageModelWritingTurns(
        turns=[query_turn.render_text(), plan_turn.render_text()]
    )

    conversation = plan_model.plan_instruction(
        instruction="Go to the apple.", world_graph=kitchen, robot_location="kitchen_1"
    )

    assert conversation.exchanges == (
        QueryExchange(
            turn=query_turn,
            responses=(
                WorldQueryEngine(
                    world_graph=kitchen,
                    response_formatter=WorldResponseFormat.JSON.formatter,
                )
                .execute_query(query=query)
                .text,
            ),
        ),
    )


def test_turns_are_sampled_at_the_planning_temperature(kitchen: WorldGraph) -> None:
    """
    Every turn of a plan is sampled at the planning temperature, while a question is
    still answered greedily.
    """
    plan_model = PlanModel(model_path=Path("plan_model.gguf"), planning_temperature=0.7)
    query_turn = QueryTurn(queries=(WorldQuery(object_name="apple"),))
    plan_turn = PlanTurn(
        plan=InstructionPlan.from_python_text(text='navigate(location="table_1")')
    )
    language_model = LanguageModelWritingTurns(
        turns=[query_turn.render_text(), plan_turn.render_text(), "Paris."]
    )
    plan_model.language_model = language_model

    plan_model.plan_instruction(
        instruction="Go to the apple.", world_graph=kitchen, robot_location="kitchen_1"
    )
    plan_model.answer_question(question="What is the capital of France?")

    assert language_model.temperatures == [0.7, 0.7, PlanModel.greedy_temperature]


def test_cut_off_turn_is_returned_as_an_error(kitchen: WorldGraph) -> None:
    """
    A turn that stops in the middle of a call is no plan, and planning stops.
    """
    plan_model = PlanModel(model_path=Path("plan_model.gguf"))
    plan_model.language_model = LanguageModelWritingTurns(
        turns=['navigate(location="table_1"']
    )

    conversation = plan_model.plan_instruction(
        instruction="Go to the table.",
        world_graph=kitchen,
        robot_location="kitchen_1",
    )

    assert isinstance(conversation, MalformedPlanStatement)


# %% Questions
def test_question_is_asked_without_the_planning_header() -> None:
    """
    A question is the only user message, and the answer is what the model writes.
    """
    plan_model = PlanModel(model_path=Path("plan_model.gguf"))
    language_model = LanguageModelWritingTurns(turns=["Paris."])
    plan_model.language_model = language_model

    answer = plan_model.answer_question(question="What is the capital of France?")

    assert answer == "Paris."
    assert language_model.prompts == [
        MultiTurnChatFormatter().render_chat_prompt(
            messages=[
                ChatMessage(role=ChatRole.USER, text="What is the capital of France?")
            ]
        )
    ]
