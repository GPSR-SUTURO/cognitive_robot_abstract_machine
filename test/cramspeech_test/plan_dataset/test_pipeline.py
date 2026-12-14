"""
Planning conversations: assistant turns written as text and read back, whole
conversations in the chat format of Qwen, the conversations of an oracle, and the export
of episodes into splits.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from cramspeech.plan_dataset.command_binder import (
    DrawnInstruction,
    UtteranceStyle,
)
from cramspeech.plan_dataset.commands import (
    CommandCatalog,
)
from cramspeech.plan_dataset.dataset import (
    DatasetExporter,
    DatasetFileName,
    DatasetManifest,
    DatasetSplit,
    EpisodeGenerator,
    OracleTrajectoryBuilder,
    SplitSource,
    TaskBundle,
)
from cramspeech.plan_dataset.exceptions import (
    TooFewWorlds,
)
from cramspeech.plan_dataset.planner import (
    CommandGoal,
    InstructionGoal,
    RobotAtGoal,
)
from cramspeech.plan_dataset.simulation import (
    SituationKind,
    SymbolicState,
)
from cramspeech.planning_core.conversation import (
    AssistantTurn,
    ChatMarkup,
    MultiTurnChatFormatter,
    PlanningConversation,
    PlanTurn,
    QueryExchange,
    QueryTurn,
    ReasoningFormat,
)
from cramspeech.planning_core.exceptions import (
    MalformedPlanStatement,
    MalformedToolCall,
)
from cramspeech.planning_core.plan_language import (
    InstructionPlan,
)
from cramspeech.planning_core.world import (
    LocatedSearch,
    PlaceCapability,
    QuerySignature,
    WorldGraph,
    WorldQuery,
    WorldQueryEngine,
    WorldResponseFormat,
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


# %% turns written and read back
def test_turns_are_written_as_the_chat_template_of_qwen_writes_them(
    query_turn: QueryTurn, plan_turn: PlanTurn
) -> None:
    """
    Each query is one call of the world query tool with only the filters it sets, and a
    turn without think tags holds only its plan, even if the model reasoned.
    """
    thought = PlanTurn(reasoning="The fridge is closed.", plan=plan_turn.plan)

    assert query_turn.render_text() == (
        "<tool_call>\n"
        '{"name": "query_world", "arguments": {"room": "kitchen", "capability": "openable"}}\n'
        "</tool_call>\n"
        "<tool_call>\n"
        '{"name": "query_world", "arguments": {"object_name": "crème brûlée"}}\n'
        "</tool_call>"
    )
    assert thought.render_text() == plan_turn.plan.to_python_text()


@pytest.mark.parametrize("turn_name", ["query_turn", "plan_turn"])
def test_turn_reads_back_to_itself(
    turn_name: str, request: pytest.FixtureRequest
) -> None:
    """
    A turn reads back to itself in either reasoning format, and with its reasoning in
    think tags.
    """
    turn = request.getfixturevalue(turn_name)
    thought = replace(turn, reasoning="First the kitchen.\nThen the fridge.")

    for reasoning_format in ReasoningFormat:
        assert (
            AssistantTurn.read_text(
                text=turn.render_text(reasoning_format=reasoning_format),
                reasoning_format=reasoning_format,
            )
            == turn
        )
    assert (
        AssistantTurn.read_text(
            text=thought.render_text(reasoning_format=ReasoningFormat.THINK_TAGS),
            reasoning_format=ReasoningFormat.THINK_TAGS,
        )
        == thought
    )


def test_search_call_reads_back_to_itself() -> None:
    """
    A call with a word and a location reads back as the search it writes.
    """
    turn = QueryTurn(queries=(LocatedSearch(query="cup", location="kitchen"),))

    assert (
        AssistantTurn.read_text(text=turn.render_text(), lookup_type=LocatedSearch)
        == turn
    )


@pytest.mark.parametrize(
    ("text", "reasoning_format", "error_type"),
    [
        pytest.param(text, ReasoningFormat.NONE, MalformedToolCall, id=f"call {index}")
        for index, text in enumerate(
            [
                '<tool_call>\n{"name": "query_world", "arguments": {"room": "kitchen"}}',
                '<tool_call>\n{"name": "query_world", "arguments": {"room": "kitchen"}}\n</tool>',
                '<tool_call>\n{"name": "ask_world", "arguments": {"room": "kitchen"}}\n</tool_call>',
                '<tool_call>\n{"name": "query_world", "arguments": {"color": "red"}}\n</tool_call>',
                '<tool_call>\n{"name": "query_world", "arguments": {"room": "a", "room": "b"}}\n</tool_call>',
                '<tool_call>\n{"name": "query_world", "arguments": {"capability": "edible"}}\n</tool_call>',
                '<tool_call>\n{"name": "query_world", "arguments": {"room": 3}}\n</tool_call>',
                '<tool_call>\n{"name": "query_world", "arguments": {"room": "kitchen}}\n</tool_call>',
            ]
        )
    ]
    + [
        pytest.param("", ReasoningFormat.NONE, MalformedPlanStatement, id="empty"),
        pytest.param(
            'navigate(location="fridge_1"',
            ReasoningFormat.NONE,
            MalformedPlanStatement,
            id="open bracket",
        ),
        pytest.param(
            '<think>\nThe fridge.\n</think>\nnavigate(location="fridge_1")',
            ReasoningFormat.NONE,
            MalformedPlanStatement,
            id="think tags not allowed",
        ),
        pytest.param(
            '<think>\nThe fridge.\nnavigate(location="fridge_1")',
            ReasoningFormat.THINK_TAGS,
            MalformedPlanStatement,
            id="think tag not closed",
        ),
    ],
)
def test_broken_text_is_returned_as_an_error(
    text: str, reasoning_format: ReasoningFormat, error_type: type
) -> None:
    """
    A tool call that the world query tool does not take, and text that is neither tool
    calls nor a plan after the allowed reasoning, are returned, not raised.
    """
    assert isinstance(
        AssistantTurn.read_text(text=text, reasoning_format=reasoning_format),
        error_type,
    )


# %% chat format
def test_conversation_is_written_in_the_chat_format_of_qwen_and_only_assistant_turns_are_learned(
    query_turn: QueryTurn, plan_turn: PlanTurn
) -> None:
    """
    The answers to the calls of one turn share one user message, and the reasoning
    stands in front of the calls and the plan.

    Training learns the text and the end tag of every assistant turn, and no token of
    the instruction or of a tool answer.
    """
    responses = ("kitchen_1: fridge_1 [closed]", "No place matches.")
    conversation = PlanningConversation(
        instruction="Open the fridge.",
        robot_location="kitchen_1",
        exchanges=(
            QueryExchange(
                turn=replace(query_turn, reasoning="Where is it?"), responses=responses
            ),
        ),
        plan_turn=plan_turn,
    )
    formatter = MultiTurnChatFormatter(
        system_prompt="Plan.", reasoning_format=ReasoningFormat.THINK_TAGS
    )
    unreasoned = replace(
        conversation,
        exchanges=(QueryExchange(turn=query_turn, responses=responses),),
    )
    plain_formatter = MultiTurnChatFormatter()
    parts = plain_formatter.render_parts(
        messages=plain_formatter.conversation_messages(conversation=unreasoned)
    )

    assert formatter.render_conversation(conversation=conversation) == (
        "<|im_start|>system\nPlan.<|im_end|>\n"
        "<|im_start|>user\nRobot location: kitchen_1\nOpen the fridge.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\nWhere is it?\n</think>\n"
        f"{query_turn.render_text()}<|im_end|>\n"
        "<|im_start|>user\n"
        "<tool_response>\nkitchen_1: fridge_1 [closed]\n</tool_response>\n"
        "<tool_response>\nNo place matches.\n</tool_response><|im_end|>\n"
        f"<|im_start|>assistant\n{plan_turn.render_text()}<|im_end|>\n"
    )
    assert [part.text for part in parts if part.is_learned] == [
        f"{query_turn.render_text()}{ChatMarkup.MESSAGE_END}",
        f"{plan_turn.render_text()}{ChatMarkup.MESSAGE_END}",
    ]
    assert "".join(part.text for part in parts) == plain_formatter.render_conversation(
        conversation=unreasoned
    )


# %% oracle
def drawn_instruction_of(
    *,
    world_graph: WorldGraph,
    state: SymbolicState,
    sentence: str,
    plan_text: str,
    target_identifier: str,
    situation_kind: SituationKind,
) -> DrawnInstruction:
    """
    :param world_graph: A world.
    :param state: The truth of the episode.
    :param sentence: The instruction.
    :param plan_text: The plan of the instruction.
    :param target_identifier: Where the one command of the instruction wants the robot.
    :param situation_kind: The situation of the episode.
    :return: An instruction that needs the world and whose plan is the text.
    """
    return DrawnInstruction(
        sentence=sentence,
        goal=InstructionGoal(
            commands=(
                CommandGoal(
                    stages=(
                        (
                            RobotAtGoal(
                                target_identifiers=frozenset({target_identifier})
                            ),
                        ),
                    )
                ),
            )
        ),
        state=state,
        allowed_identifiers=reveal_everything(world_graph=world_graph),
        plan=InstructionPlan.from_python_text(text=plan_text),
        situation_kind=situation_kind,
        style=UtteranceStyle.OFFICIAL,
        command_paths=(),
        composed_command_count=0,
        needs_world_query=True,
    )


def test_oracle_asks_for_each_location_before_the_plan_names_it(
    world_graph: WorldGraph, start_state: SymbolicState
) -> None:
    """
    The oracle asks for the object the plan looks for where it does, for furniture by
    its type, and not for a room an answer already named or the robot stands in.
    """
    drawn_instruction = drawn_instruction_of(
        world_graph=world_graph,
        state=start_state,
        sentence="Find an apple, go to the desk and come back to the kitchen.",
        plan_text='navigate(location="side_table_1")\nfind(object="apple")\n'
        'navigate(location="desk_1")\nnavigate(location="kitchen_1")',
        target_identifier="kitchen_1",
        situation_kind=SituationKind.CLEAN_MAP,
    )
    queries = (WorldQuery(object_name="apple"), WorldQuery(place="desk"))
    engine = WorldQueryEngine(world_graph=world_graph)

    assert OracleTrajectoryBuilder(world_graph=world_graph).build_conversation(
        drawn_instruction=drawn_instruction
    ) == PlanningConversation(
        instruction=drawn_instruction.sentence,
        robot_location=start_state.robot_location,
        exchanges=tuple(
            QueryExchange(
                turn=QueryTurn(queries=(query,)),
                responses=(engine.execute_query(query=query).text,),
            )
            for query in queries
        ),
        plan_turn=PlanTurn(plan=drawn_instruction.plan),
    )


def test_oracle_shows_the_map_as_the_robot_believes_it(
    world_graph: WorldGraph, start_state: SymbolicState
) -> None:
    """
    With the apple in the hand and the knife missing from the map, the answers show
    neither on the side table.
    """
    apple = start_state.object_places["apple_1"]
    knife = start_state.object_places["knife_1"]
    state = replace(
        start_state,
        held_object_identifier="apple_1",
        object_locations=start_state.object_locations - {apple},
        believed_object_locations=start_state.believed_object_locations
        - {apple, knife},
    )
    drawn_instruction = drawn_instruction_of(
        world_graph=world_graph,
        state=state,
        sentence="Bring me the apple.",
        plan_text='navigate(location="side_table_1")\nnavigate(person="operator")\n'
        'give(object="apple_1", person="operator")',
        target_identifier="side_table_1",
        situation_kind=SituationKind.ROBOT_HOLDING_OBJECT,
    )

    conversation = OracleTrajectoryBuilder(world_graph=world_graph).build_conversation(
        drawn_instruction=drawn_instruction
    )
    answers = "\n".join(
        response
        for exchange in conversation.exchanges
        for response in exchange.responses
    )

    assert "side_table_1" in answers
    assert "apple" not in answers and "knife" not in answers


def test_oracle_searches_by_word_and_answers_in_json(
    world_graph: WorldGraph, start_state: SymbolicState
) -> None:
    """
    With the other signature the oracle asks for the same words, and its answers come in
    the chosen format.
    """
    drawn_instruction = drawn_instruction_of(
        world_graph=world_graph,
        state=start_state,
        sentence="Find an apple.",
        plan_text='navigate(location="side_table_1")\nfind(object="apple")',
        target_identifier="side_table_1",
        situation_kind=SituationKind.CLEAN_MAP,
    )
    query = LocatedSearch(query="apple")

    conversation = OracleTrajectoryBuilder(
        world_graph=world_graph,
        query_signature=QuerySignature.QUERY_AND_LOCATION,
        response_format=WorldResponseFormat.JSON,
    ).build_conversation(drawn_instruction=drawn_instruction)

    assert conversation.exchanges == (
        QueryExchange(
            turn=QueryTurn(queries=(query,)),
            responses=(
                WorldQueryEngine(
                    world_graph=world_graph,
                    response_formatter=WorldResponseFormat.JSON.formatter,
                )
                .execute_query(query=query)
                .text,
            ),
        ),
    )


# %% export
def copy_world(*, world_graph: WorldGraph, number: int) -> WorldGraph:
    """
    :param world_graph: A world.
    :param number: Tells the copy apart from the others.
    :return: The world under a name and a digest of its own.
    """
    return replace(
        world_graph,
        world_identifier=f"{world_graph.world_identifier}_{number}",
        source_digest=str(number),
    )


def export_dataset(
    *,
    catalog: CommandCatalog,
    world_graph: WorldGraph,
    output_directory: Path,
) -> DatasetManifest:
    """
    :param catalog: The commands.
    :param world_graph: The world every split draws in, under names of its own.
    :param output_directory: The folder of the dataset.
    :return: The manifest of a dataset whose validation split is also given the first
        world of the training split.
    """
    training_worlds = [
        copy_world(world_graph=world_graph, number=number) for number in range(4)
    ]
    validation_worlds = [
        training_worlds[0],
        *(copy_world(world_graph=world_graph, number=number) for number in range(4, 8)),
    ]
    return DatasetExporter(
        output_directory=output_directory,
        generator=EpisodeGenerator(catalog=catalog, seed=0),
    ).export(
        split_sources=[
            SplitSource(
                split=DatasetSplit.TRAIN, world_graphs=training_worlds, episode_count=6
            ),
            SplitSource(
                split=DatasetSplit.VALIDATION,
                world_graphs=validation_worlds,
                episode_count=4,
            ),
        ]
    )


def read_split(*, output_directory: Path, split: DatasetSplit) -> list[TaskBundle]:
    """
    :param output_directory: The folder of a dataset.
    :param split: A split of it.
    :return: The episodes of the split.
    """
    return TaskBundle.read_json_lines(
        path=output_directory / f"{split}{DatasetFileName.EPISODE_SUFFIX}"
    )


def test_same_seed_gives_the_same_bytes(
    catalog: CommandCatalog, command_world: WorldGraph, tmp_path: Path
) -> None:
    """
    Two exports with the same seed and worlds write the same files.
    """
    for name in ("first", "second"):
        export_dataset(
            catalog=catalog, world_graph=command_world, output_directory=tmp_path / name
        )

    for file in (tmp_path / "first").iterdir():
        assert file.read_bytes() == (tmp_path / "second" / file.name).read_bytes()


def test_no_world_and_no_instruction_crosses_a_split(
    catalog: CommandCatalog, command_world: WorldGraph, tmp_path: Path
) -> None:
    """
    A world the training split drew in is passed over by the validation split, and no
    sentence is in both splits.
    """
    manifest = export_dataset(
        catalog=catalog, world_graph=command_world, output_directory=tmp_path
    )
    splits = {
        split: read_split(output_directory=tmp_path, split=split)
        for split in manifest.episode_counts
    }

    assert {split: len(episodes) for split, episodes in splits.items()} == {
        DatasetSplit.TRAIN: 6,
        DatasetSplit.VALIDATION: 4,
    }
    training, validation = splits[DatasetSplit.TRAIN], splits[DatasetSplit.VALIDATION]
    assert not {episode.world_graph.source_digest for episode in training} & {
        episode.world_graph.source_digest for episode in validation
    }
    assert not {
        episode.drawn_instruction.sentence.casefold() for episode in training
    } & {episode.drawn_instruction.sentence.casefold() for episode in validation}


def test_episodes_read_back_to_themselves_and_skip_an_instruction_of_another_split(
    catalog: CommandCatalog, command_world: WorldGraph, tmp_path: Path
) -> None:
    """
    Every episode read from its line equals the episode written, its goal and state
    included.

    A split that draws an instruction another split already holds passes it over and
    draws another one.
    """
    worlds = [
        copy_world(world_graph=command_world, number=number) for number in range(3)
    ]
    first = EpisodeGenerator(catalog=catalog, seed=0).generate_split(
        split=DatasetSplit.TRAIN, world_graphs=worlds, episode_count=4
    )
    path = tmp_path / f"{DatasetSplit.TRAIN}{DatasetFileName.EPISODE_SUFFIX}"
    path.write_text(
        "".join(episode.to_json_line() for episode in first), encoding="utf-8"
    )
    sentences = {episode.drawn_instruction.sentence.casefold() for episode in first}
    repeated = EpisodeGenerator(
        catalog=catalog,
        seed=0,
        split_by_instruction=dict.fromkeys(sentences, DatasetSplit.VALIDATION),
    ).generate_split(split=DatasetSplit.TRAIN, world_graphs=worlds, episode_count=4)

    assert TaskBundle.read_json_lines(path=path) == first
    assert not sentences & {
        episode.drawn_instruction.sentence.casefold() for episode in repeated
    }


def test_split_with_too_few_worlds_raises(
    catalog: CommandCatalog, command_world: WorldGraph
) -> None:
    """
    When the worlds of a split give fewer episodes than it asks for, the export stops.
    """
    generator = EpisodeGenerator(catalog=catalog, seed=0, episodes_per_world=1)

    with pytest.raises(TooFewWorlds):
        generator.generate_split(
            split=DatasetSplit.TRAIN, world_graphs=[command_world], episode_count=2
        )
