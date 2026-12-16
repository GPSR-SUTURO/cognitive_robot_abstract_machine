"""
What the plan model makes of the turns its language model writes for an instruction.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from cramspeech.inference import language_model
from cramspeech.inference.language_model import ComputeDevice
from cramspeech.inference.plan_model import AgentTurnGrammar, PlanModel
from llama_cpp import LlamaGrammar
from cramspeech.planning_core.conversation import (
    ChatMessage,
    ChatRole,
    MultiTurnChatFormatter,
    PlanningConversation,
    PlanTurn,
    QueryExchange,
    QueryTurn,
)
from cramspeech.planning_core.eql import EqlQuery, WorldQueryEngine
from cramspeech.planning_core.exceptions import (
    MalformedPlanStatement,
)
from cramspeech.planning_core.plan_language import (
    InstructionPlan,
)
from cramspeech.planning_core.world import (
    ObjectNode,
    PlaceCapability,
    PlaceNode,
    RoomKind,
    RoomNode,
    WorldGraph,
    WorldSnapshot,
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
    query_turn = QueryTurn(queries=(EqlQuery.from_object_word(word="apple"),))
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
        instruction="Take the apple.",
        snapshot=WorldSnapshot(world_graph=kitchen, robot_location="kitchen_1"),
    )

    exchange = QueryExchange(
        turn=query_turn,
        responses=(
            WorldQueryEngine(world_graph=kitchen)
            .execute_query(query=EqlQuery.from_object_word(word="apple"))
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


def test_bad_query_gets_the_error_answer_and_the_model_plans_on(
    kitchen: WorldGraph,
) -> None:
    """
    A query that is no EQL query of the tool is answered with the error text, which
    reveals nothing, and the model can still plan afterwards.
    """
    bad_turn = QueryTurn(queries=(EqlQuery(eql="__import__('os')"),))
    plan_turn = PlanTurn(
        plan=InstructionPlan.from_python_text(text='navigate(location="kitchen_1")')
    )
    plan_model = PlanModel(model_path=Path("plan_model.gguf"))
    plan_model.language_model = LanguageModelWritingTurns(
        turns=[bad_turn.render_text(), plan_turn.render_text()]
    )

    conversation = plan_model.plan_instruction(
        instruction="Go to the kitchen.",
        snapshot=WorldSnapshot(world_graph=kitchen, robot_location="kitchen_1"),
    )

    assert conversation.exchanges == (
        QueryExchange(turn=bad_turn, responses=(WorldQueryEngine.error_text,)),
    )
    assert conversation.plan_turn == plan_turn


def test_grammar_compiles_and_the_planning_prompt_matches_the_tool() -> None:
    """
    The grammar loads in llama.cpp, every example query of the planning prompt is well
    formed, and the prompt names every capability of a place.
    """
    prompt = MultiTurnChatFormatter.planning_prompt
    examples = [
        line.split(": ", 1)[1] for line in prompt.splitlines() if line.startswith("- ")
    ]

    LlamaGrammar.from_string(
        AgentTurnGrammar(
            revealed_location_identifiers=frozenset({"kitchen_1"})
        ).to_gbnf_text(),
        verbose=False,
    )

    assert len(examples) == 4
    assert all(EqlQuery(eql=example).is_well_formed for example in examples)
    assert all(capability in prompt for capability in PlaceCapability)


def test_turns_are_sampled_at_the_planning_temperature(kitchen: WorldGraph) -> None:
    """
    Every turn of a plan is sampled at the planning temperature, while a question is
    still answered greedily.
    """
    plan_model = PlanModel(model_path=Path("plan_model.gguf"), planning_temperature=0.7)
    query_turn = QueryTurn(queries=(EqlQuery.from_object_word(word="apple"),))
    plan_turn = PlanTurn(
        plan=InstructionPlan.from_python_text(text='navigate(location="table_1")')
    )
    language_model = LanguageModelWritingTurns(
        turns=[query_turn.render_text(), plan_turn.render_text(), "Paris."]
    )
    plan_model.language_model = language_model

    plan_model.plan_instruction(
        instruction="Go to the apple.",
        snapshot=WorldSnapshot(world_graph=kitchen, robot_location="kitchen_1"),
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
        snapshot=WorldSnapshot(world_graph=kitchen, robot_location="kitchen_1"),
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


# %% graphics card
@pytest.mark.parametrize(
    ("device", "supports_graphics_card", "warning_count"),
    [
        pytest.param(ComputeDevice.GPU, False, 1, id="wanted and missing"),
        pytest.param(ComputeDevice.GPU, True, 0, id="wanted and there"),
        pytest.param(ComputeDevice.CPU, False, 0, id="not wanted"),
    ],
)
def test_model_warns_when_it_cannot_use_the_graphics_card(
    device: ComputeDevice,
    supports_graphics_card: bool,
    warning_count: int,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    A llama.cpp built for the CPU runs a model slowly without saying so, so loading the
    model warns if the graphics card was wanted.
    """
    monkeypatch.setattr(language_model, "Llama", lambda **settings: None)
    monkeypatch.setattr(
        language_model, "llama_supports_gpu_offload", lambda: supports_graphics_card
    )

    PlanModel(model_path=Path("plan.gguf"), device=device).language_model

    assert (
        len([record for record in caplog.records if record.levelno == logging.WARNING])
        == warning_count
    )
