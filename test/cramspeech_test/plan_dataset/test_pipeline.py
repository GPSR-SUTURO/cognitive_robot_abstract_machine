"""
Planning conversations: assistant turns written as text and read back, whole
conversations in the chat format of Qwen, the conversations of an oracle, and the export
of episodes into splits.
"""

from __future__ import annotations

from functools import partial
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from typing_extensions import Iterator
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
    SplitSource,
    TaskBundle,
    WorldGraphSource,
)
from cramspeech.plan_dataset.exceptions import (
    TooFewEpisodes,
    TooFewWorlds,
)
from cramspeech.plan_dataset.planner import (
    CommandGoal,
    CommandVocabulary,
    InstructionGoal,
    RobotAtGoal,
)
from cramspeech.plan_dataset.simulation import (
    SituationKind,
    SymbolicState,
)
from cramspeech.plan_dataset.trajectories import (
    OracleTrajectoryBuilder,
    QueryStrategy,
)
from cramspeech.planning_core.conversation import (
    AssistantTurn,
    ChatMarkup,
    ChatMessage,
    ChatRole,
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
    PersonName,
)
from cramspeech.planning_core.eql import EqlQuery, WorldQueryEngine
from cramspeech.planning_core.world import WorldGraph

from .conftest import reveal_everything


# %% turns
@pytest.fixture
def query_turn() -> QueryTurn:
    """
    :return: A turn that asks for the kitchen and for a crème brûlée anywhere.
    """
    return QueryTurn(
        queries=(
            EqlQuery.from_room_word(word="kitchen"),
            EqlQuery.from_object_word(word="crème brûlée"),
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
    Each query is one call of the world query tool with its EQL string, and a turn
    without think tags holds only its plan, even if the model reasoned.
    """
    thought = PlanTurn(reasoning="The fridge is closed.", plan=plan_turn.plan)

    assert query_turn.render_text() == "\n".join(
        f'<tool_call>\n{{"name": "query_world", "arguments": {{"eql": "{query.eql}"}}}}\n'
        "</tool_call>"
        for query in query_turn.queries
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


def test_tool_call_with_other_whitespace_between_its_tokens_is_read() -> None:
    """
    A call written without the spaces of the chat template, or with more of them, reads
    as the query it holds.
    """
    query = EqlQuery.from_object_word(word="cup")

    for text in (
        f'<tool_call>\n{{"name":"query_world","arguments":{{"eql":"{query.eql}"}}}}\n</tool_call>',
        f'<tool_call>\n{{ "name" :  "query_world",  "arguments" : {{ "eql" : "{query.eql}" }} }}\n</tool_call>',
    ):
        assert AssistantTurn.read_text(text=text) == QueryTurn(queries=(query,))


@pytest.mark.parametrize(
    ("text", "reasoning_format", "error_type"),
    [
        pytest.param(text, ReasoningFormat.NONE, MalformedToolCall, id=identifier)
        for identifier, text in {
            "end tag missing": '<tool_call>\n{"name": "query_world", "arguments": {"eql": "an(entity(item))"}}',
            "wrong tool name": '<tool_call>\n{"name": "ask_world", "arguments": {"eql": "an(entity(item))"}}\n</tool_call>',
            "eql missing": '<tool_call>\n{"name": "query_world", "arguments": {}}\n</tool_call>',
            "extra argument": '<tool_call>\n{"name": "query_world", "arguments": {"eql": "an(entity(item))", "room": "kitchen"}}\n</tool_call>',
            "value not a string": '<tool_call>\n{"name": "query_world", "arguments": {"eql": 3}}\n</tool_call>',
            "string not closed": '<tool_call>\n{"name": "query_world", "arguments": {"eql": "an(entity(item))}}\n</tool_call>',
        }.items()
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
    The planning prompt is the system message, which a general chat does not have.

    Training learns the text and the end tag of every assistant turn, and no token of
    the system message, the instruction or a tool answer.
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
    formatter = MultiTurnChatFormatter(reasoning_format=ReasoningFormat.THINK_TAGS)
    [system_message, *_] = formatter.prompt_messages(
        instruction=conversation.instruction,
        robot_location=conversation.robot_location,
        exchanges=conversation.exchanges,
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
        f"<|im_start|>system\n{system_message.text}<|im_end|>\n"
        "<|im_start|>user\nRobot location: kitchen_1\nOpen the fridge.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\nWhere is it?\n</think>\n"
        f"{query_turn.render_text()}<|im_end|>\n"
        "<|im_start|>user\n"
        "<tool_response>\nkitchen_1: fridge_1 [closed]\n</tool_response>\n"
        "<tool_response>\nNo place matches.\n</tool_response><|im_end|>\n"
        f"<|im_start|>assistant\n{plan_turn.render_text()}<|im_end|>\n"
    )
    assert system_message.role is ChatRole.SYSTEM
    assert [part.text for part in parts if part.is_learned] == [
        f"{query_turn.render_text()}{ChatMarkup.MESSAGE_END}",
        f"{plan_turn.render_text()}{ChatMarkup.MESSAGE_END}",
    ]
    assert "".join(part.text for part in parts) == plain_formatter.render_conversation(
        conversation=unreasoned
    )
    assert not any(
        part.text.startswith(f"{ChatMarkup.MESSAGE_START}{ChatRole.SYSTEM}")
        for part in plain_formatter.render_parts(
            messages=[ChatMessage(role=ChatRole.USER, text="Hello.")]
        )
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
        command_mentions=(CommandVocabulary(),),
    )


def test_oracle_asks_for_each_location_before_the_plan_names_it(
    world_graph: WorldGraph, start_state: SymbolicState
) -> None:
    """
    The oracle asks for the object and for each location the sentence names, in its
    order, and not for the side table, which the answer about the apple named.
    """
    drawn_instruction = replace(
        drawn_instruction_of(
            world_graph=world_graph,
            state=start_state,
            sentence="Find an apple, go to the desk and come back to the kitchen.",
            plan_text='navigate(location="side_table_1")\nfind(object="apple")\n'
            'navigate(location="desk_1")\nnavigate(location="kitchen_1")',
            target_identifier="kitchen_1",
            situation_kind=SituationKind.CLEAN_MAP,
        ),
        command_mentions=(
            CommandVocabulary(
                location_identifiers=frozenset({"side_table_1", "desk_1", "kitchen_1"}),
                object_names=frozenset({"apple"}),
            ),
        ),
    )
    queries = (
        EqlQuery.from_object_word(word="apple"),
        EqlQuery.from_place_words(place_word="desk"),
        EqlQuery.from_room_word(word="kitchen"),
    )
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


def test_shown_identifiers_hide_the_objects_no_answer_showed(
    world_graph: WorldGraph, start_state: SymbolicState
) -> None:
    """
    After a query for the knife, a plan may name the operator, the room the robot stands
    in, the side table, the knife and the apple in the hand, but no other room, place or
    object. A query for the side table says nothing about the hand.
    """
    apple = start_state.object_places["apple_1"]
    state = replace(
        start_state,
        held_object_identifier="apple_1",
        object_locations=start_state.object_locations - {apple},
        believed_object_locations=start_state.believed_object_locations - {apple},
    )
    drawn_instruction = drawn_instruction_of(
        world_graph=world_graph,
        state=state,
        sentence="Bring me the apple.",
        plan_text='navigate(person="operator")\ngive(object="apple", person="operator")',
        target_identifier="kitchen_1",
        situation_kind=SituationKind.ROBOT_HOLDING_OBJECT,
    )
    episode = TaskBundle(
        world_graph=world_graph,
        drawn_instruction=drawn_instruction,
        conversation=OracleTrajectoryBuilder(
            world_graph=world_graph
        ).build_conversation(drawn_instruction=drawn_instruction),
        query_strategy=QueryStrategy.ONE_BY_ONE,
    )

    assert episode.shown_identifiers(
        queries=[EqlQuery.from_object_word(word="knife")]
    ) == {PersonName.OPERATOR, "kitchen_1", "side_table_1", "knife_1", "apple_1"}
    assert episode.shown_identifiers(
        queries=[EqlQuery.from_place_words(place_word="side table")]
    ) == {PersonName.OPERATOR, "kitchen_1", "side_table_1", "knife_1"}


def test_conversation_never_has_more_query_turns_than_a_model_may_take(
    catalog: CommandCatalog, world_graph: WorldGraph
) -> None:
    """
    An instruction that takes more turns one query at a time is asked in batches.
    """
    maximum_query_turn_count = 2
    episodes = EpisodeGenerator(
        catalog=catalog,
        seed=0,
        strategy_shares={QueryStrategy.ONE_BY_ONE: 1.0},
        maximum_query_turn_count=maximum_query_turn_count,
        episodes_per_world=10,
        maximum_draws_per_world=100,
    ).generate_split(
        split=DatasetSplit.TRAIN, world_graphs=[world_graph], episode_count=10
    )

    assert {episode.query_strategy for episode in episodes} == {
        QueryStrategy.ONE_BY_ONE,
        QueryStrategy.BATCHED,
    }
    for episode in episodes:
        if episode.query_strategy is QueryStrategy.ONE_BY_ONE:
            assert len(episode.conversation.exchanges) <= maximum_query_turn_count


# %% export
@dataclass(kw_only=True)
class ListedWorldGraphs(WorldGraphSource):
    """
    Worlds that are held in a list.
    """

    world_graphs: tuple[WorldGraph, ...]
    """
    The worlds, in order.
    """

    def read_world_graphs(
        self, *, start: int = 0, stride: int = 1
    ) -> Iterator[WorldGraph]:
        return iter(self.world_graphs[start::stride])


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
    worker_count: int = 1,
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
        worker_count=worker_count,
        episodes_per_shard=3,
    ).export(
        split_sources=[
            SplitSource(
                split=DatasetSplit.TRAIN,
                world_source=ListedWorldGraphs(world_graphs=tuple(training_worlds)),
                episode_count=6,
            ),
            SplitSource(
                split=DatasetSplit.VALIDATION,
                world_source=ListedWorldGraphs(world_graphs=tuple(validation_worlds)),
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


def test_worker_count_changes_the_speed_and_never_the_bytes(
    catalog: CommandCatalog, command_world: WorldGraph, tmp_path: Path
) -> None:
    """
    An export with one worker, which uses no process pool, and one with two workers
    write the same files, manifest included, in shards of three episodes.
    """
    for name, worker_count in (("first", 1), ("second", 2)):
        export_dataset(
            catalog=catalog,
            world_graph=command_world,
            output_directory=tmp_path / name,
            worker_count=worker_count,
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
        for split in manifest.splits
    }

    assert {split: len(episodes) for split, episodes in splits.items()} == {
        DatasetSplit.TRAIN: 6,
        DatasetSplit.VALIDATION: 4,
    }
    assert {
        split: summary.episode_count for split, summary in manifest.splits.items()
    } == {split: len(episodes) for split, episodes in splits.items()}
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


def test_part_of_a_split_is_read_unless_it_goes_past_the_end(
    catalog: CommandCatalog, command_world: WorldGraph, tmp_path: Path
) -> None:
    """
    The episodes are those from the first position on, and one too many is refused.
    """
    episodes = EpisodeGenerator(catalog=catalog, seed=0).generate_split(
        split=DatasetSplit.TRAIN,
        world_graphs=[
            copy_world(world_graph=command_world, number=number) for number in range(2)
        ],
        episode_count=4,
    )
    path = tmp_path / f"{DatasetSplit.TRAIN}{DatasetFileName.EPISODE_SUFFIX}"
    path.write_text(
        "".join(episode.to_json_line() for episode in episodes), encoding="utf-8"
    )
    read_part = partial(
        TaskBundle.read_split, dataset_directory=tmp_path, split=DatasetSplit.TRAIN
    )

    assert read_part() == episodes
    assert read_part(first_episode=1, episode_count=2) == episodes[1:3]
    with pytest.raises(TooFewEpisodes):
        read_part(first_episode=2, episode_count=3)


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
