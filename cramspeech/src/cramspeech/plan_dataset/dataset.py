"""
The episodes a plan model learns from: the oracle conversation of each drawn
instruction, the splits of a dataset and their export.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from random import Random

from krrood.adapters.json_field import JSONField
from krrood.adapters.json_serializer import from_json, to_json
from krrood.utils import get_full_class_name
from typing_extensions import Any, Iterable, Sequence

from cramspeech.plan_dataset.command_binder import (
    DrawnInstruction,
    InstructionDrawer,
)
from cramspeech.plan_dataset.commands import (
    CommandCatalog,
)
from cramspeech.plan_dataset.exceptions import (
    TooFewWorlds,
)
from cramspeech.planning_core.conversation import (
    PlanningConversation,
    PlanTurn,
    QueryExchange,
    QueryTurn,
)
from cramspeech.planning_core.plan_language import (
    FindObjectStep,
    NavigateToLocationStep,
    NavigateToPersonStep,
    PickUpStep,
    PlanKeyword,
    PlanStep,
)
from cramspeech.planning_core.world import (
    QuerySignature,
    WorldGraph,
    WorldLookup,
    WorldQueryEngine,
    WorldResponseFormat,
)


# %% oracle
@dataclass(kw_only=True)
class OracleTrajectoryBuilder:
    """
    Writes the conversation of a model that knows the plan and asks for each location
    of it before the plan names it, apart from where the robot stands.
    """

    world_graph: WorldGraph
    """
    The world as the map of the episode shows it.
    """

    query_signature: QuerySignature = QuerySignature.FILTERS
    """
    The arguments the world query tool takes.
    """

    response_format: WorldResponseFormat = WorldResponseFormat.COMPACT_ROOM_LINES
    """
    How the answers of the world query tool look.
    """

    def build_conversation(
        self, *, drawn_instruction: DrawnInstruction
    ) -> PlanningConversation:
        """
        :param drawn_instruction: An instruction about the world, with its plan.
        :return: One query per location of the plan that no earlier answer named, in
            the order the plan names them, and then the plan.
        """
        state = drawn_instruction.state
        robot_location = state.robot_location
        engine = WorldQueryEngine(
            world_graph=state.believed_world_graph(world_graph=self.world_graph),
            open_containers=state.open_containers,
            response_formatter=self.response_format.formatter,
            revealed_location_identifiers={robot_location},
        )
        steps = drawn_instruction.plan.steps
        exchanges = []
        for index, step in enumerate(steps):
            for location in self.location_identifiers(step=step):
                if location in engine.revealed_location_identifiers:
                    continue
                query = self.choose_query(
                    engine=engine, location=location, later_steps=steps[index + 1 :]
                )
                exchanges.append(
                    QueryExchange(
                        turn=QueryTurn(queries=(query,)),
                        responses=(engine.execute_query(query=query).text,),
                    )
                )
        return PlanningConversation(
            instruction=drawn_instruction.sentence,
            robot_location=robot_location,
            exchanges=tuple(exchanges),
            plan_turn=PlanTurn(plan=drawn_instruction.plan),
        )

    @staticmethod
    def location_identifiers(*, step: PlanStep) -> tuple[str, ...]:
        """
        :param step: A step of a plan.
        :return: The rooms and places the step names.
        """
        return tuple(
            value
            for keyword, value in step.keyword_arguments().items()
            if keyword in (PlanKeyword.LOCATION, PlanKeyword.DESTINATION)
        )

    def choose_query(
        self,
        *,
        engine: WorldQueryEngine,
        location: str,
        later_steps: tuple[PlanStep, ...],
    ) -> WorldLookup:
        """
        :param engine: The query tool of the conversation.
        :param location: A room or place that no answer has named yet.
        :param later_steps: The steps after the one that names the location.
        :return: The first query of :meth:`candidate_queries` whose answer names the
            location.
        """
        return next(
            query
            for query in self.candidate_queries(
                location=location, later_steps=later_steps
            )
            if location
            in {
                identifier
                for match in engine.find_matches(query=query)[
                    : engine.maximum_returned_places
                ]
                for identifier in (match.room.identifier, match.place.identifier)
            }
        )

    def candidate_queries(
        self, *, location: str, later_steps: tuple[PlanStep, ...]
    ) -> list[WorldLookup]:
        """
        :param location: A room or place to reveal.
        :param later_steps: The steps after the one that names the location.
        :return: The object the plan looks for or takes there, then the words for the
            location from its type to its identifier, which always reveals it.
        """
        lookup_type = self.query_signature.lookup_type
        queries = []
        object_word = self.searched_object_word(later_steps=later_steps)
        if object_word is not None:
            queries.append(lookup_type.from_object_word(word=object_word))
        if location in self.world_graph.rooms_by_identifier:
            room = self.world_graph.rooms_by_identifier[location]
            return [
                *queries,
                lookup_type.from_room_word(word=room.kind),
                lookup_type.from_room_word(word=location),
            ]
        place = self.world_graph.places_by_identifier[location]
        room = self.world_graph.rooms_by_identifier[place.room_identifier]
        return [
            *queries,
            lookup_type.from_place_words(place_word=place.label),
            lookup_type.from_place_words(place_word=place.label, room_word=room.kind),
            lookup_type.from_place_words(place_word=location),
        ]

    def searched_object_word(self, *, later_steps: tuple[PlanStep, ...]) -> str | None:
        """
        :param later_steps: The steps after a step that names a location.
        :return: The type of the first object the plan finds or takes before the robot
            moves on, or none.
        """
        for step in later_steps:
            if isinstance(step, (NavigateToLocationStep, NavigateToPersonStep)):
                return None
            if not isinstance(step, (FindObjectStep, PickUpStep)):
                continue
            if step.item_name in self.world_graph.objects_by_identifier:
                return self.world_graph.objects_by_identifier[step.item_name].label
            return step.item_name
        return None


# %% episodes
class DatasetSplit(StrEnum):
    """
    The parts of a dataset, each with worlds of its own.
    """

    TRAIN = "train"
    """
    The episodes a model learns from.
    """

    VALIDATION = "validation"
    """
    The episodes that choose among the checkpoints of a training run.
    """

    TEST = "test"
    """
    The episodes that measure the final model in houses like the training houses.
    """

    OUT_OF_DISTRIBUTION = "out_of_distribution"
    """
    The episodes that measure the final model in worlds unlike the training houses.
    """

    BENCHMARK = "benchmark"
    """
    The fixed episodes that decide between the variants of a training run.
    """


class DatasetFileName(StrEnum):
    """
    The names of the files of an exported dataset.
    """

    MANIFEST = "manifest.json"
    """
    What the export asked for and what it wrote.
    """

    EPISODE_SUFFIX = ".jsonl"
    """
    The end of the name of the file of a split, which holds one episode per line.
    """


@dataclass(frozen=True, kw_only=True)
class TaskBundle:
    """
    One episode: a world, an instruction about it with its goal and plan, and the
    conversation of an oracle that plans it.
    """

    world_graph: WorldGraph
    """
    The world as the map shows it.
    """

    drawn_instruction: DrawnInstruction
    """
    The instruction with the state it starts in, its goal and its shortest plan.
    """

    conversation: PlanningConversation
    """
    The queries of the oracle, their answers and the plan.
    """

    def shown_identifiers(self, *, queries: Sequence[WorldLookup]) -> frozenset[str]:
        """
        :param queries: The queries of a planner, in order.
        :return: The identifiers a plan may name after them: those of the drawn
            instruction, without the rooms and places that no answer showed and the
            robot does not stand at.
        """
        state = self.drawn_instruction.state
        engine = WorldQueryEngine(
            world_graph=state.believed_world_graph(world_graph=self.world_graph),
            open_containers=state.open_containers,
            revealed_location_identifiers={state.robot_location},
        )
        for query in queries:
            engine.execute_query(query=query)
        hidden_locations = (
            self.world_graph.rooms_by_identifier.keys()
            | self.world_graph.places_by_identifier.keys()
        ) - engine.revealed_location_identifiers
        return self.drawn_instruction.allowed_identifiers - hidden_locations

    def to_json_line(self) -> str:
        """
        :return: The episode as one line of JSON, the same bytes for an equal episode.
        """
        return (
            json.dumps(
                self.sort_set_items(data=to_json(self)),
                ensure_ascii=False,
            )
            + "\n"
        )

    @classmethod
    def sort_set_items(cls, *, data: Any) -> Any:
        """
        :param data: JSON data as :func:`to_json` writes it.
        :return: The data with the items of every set sorted, since a set keeps no
            order of its own.
        """
        if isinstance(data, list):
            return [cls.sort_set_items(data=item) for item in data]
        if not isinstance(data, dict):
            return data
        sorted_data = {
            key: cls.sort_set_items(data=value) for key, value in data.items()
        }
        if sorted_data.get(JSONField.COLLECTION_TYPE) in (
            get_full_class_name(set),
            get_full_class_name(frozenset),
        ):
            sorted_data[JSONField.ITEMS] = sorted(
                sorted_data[JSONField.ITEMS],
                key=lambda item: json.dumps(item, sort_keys=True),
            )
        return sorted_data

    @classmethod
    def read_json_lines(cls, *, path: Path) -> list[TaskBundle]:
        """
        :param path: The file of a split.
        :return: Its episodes, in order.
        """
        return [
            from_json(json.loads(line))
            for line in path.read_text(encoding="utf-8").splitlines()
        ]


@dataclass(kw_only=True)
class EpisodeGenerator:
    """
    Draws the episodes of the splits of a dataset, so that no world and no instruction
    belongs to two splits.
    """

    catalog: CommandCatalog
    """
    The commands the instructions are made of.
    """

    seed: int
    """
    Makes the episodes of each split the same on every run.
    """

    episodes_per_world: int = 2
    """
    The most episodes one world gives.
    """

    maximum_draws_per_world: int = 20
    """
    How often an instruction is drawn in one world before the next world is taken.
    """

    maximum_expanded_states: int = 2000
    """
    How many nodes the search for the plan of one command expands before the draw is
    given up.
    """

    split_by_world: dict[str, DatasetSplit] = field(default_factory=dict)
    """
    The split each world so far belongs to, by the digest of the world.
    """

    split_by_instruction: dict[str, DatasetSplit] = field(default_factory=dict)
    """
    The split each instruction so far belongs to, by its sentence in lower case.
    """

    def generate_split(
        self,
        *,
        split: DatasetSplit,
        world_graphs: Iterable[WorldGraph],
        episode_count: int,
    ) -> list[TaskBundle]:
        """
        :param split: The split to draw.
        :param world_graphs: The worlds of the split, of which those of another split
            are passed over.
        :param episode_count: How many episodes the split gets.
        :return: The episodes, in the order of their worlds.
        :raises TooFewWorlds: If the worlds give fewer episodes.
        """
        drawer = InstructionDrawer(
            catalog=self.catalog,
            random_number_generator=Random(f"{self.seed}:{split}"),
            maximum_expanded_states=self.maximum_expanded_states,
        )
        episodes = []
        for world_graph in world_graphs:
            if (
                self.split_by_world.setdefault(world_graph.source_digest, split)
                != split
            ):
                continue
            episodes += self.draw_world_episodes(
                split=split,
                world_graph=world_graph,
                drawer=drawer,
                episode_count=min(
                    self.episodes_per_world, episode_count - len(episodes)
                ),
            )
            if len(episodes) == episode_count:
                return episodes
        raise TooFewWorlds(
            split_name=split,
            episode_count=episode_count,
            generated_count=len(episodes),
        )

    def draw_world_episodes(
        self,
        *,
        split: DatasetSplit,
        world_graph: WorldGraph,
        drawer: InstructionDrawer,
        episode_count: int,
    ) -> list[TaskBundle]:
        """
        :param split: The split the episodes belong to.
        :param world_graph: The world of the episodes.
        :param drawer: Draws the instructions of the split.
        :param episode_count: How many episodes the world gives at most.
        :return: Episodes with different instructions that no other split has.
        """
        episodes: list[TaskBundle] = []
        sentences: set[str] = set()
        for _ in range(self.maximum_draws_per_world):
            if len(episodes) == episode_count:
                break
            drawn_instruction = drawer.draw(world_graph=world_graph)
            if drawn_instruction is None:
                continue
            sentence = drawn_instruction.sentence.casefold()
            if (
                sentence in sentences
                or self.split_by_instruction.setdefault(sentence, split) != split
            ):
                continue
            sentences.add(sentence)
            drawer.record_kept_instruction(drawn_instruction=drawn_instruction)
            episodes.append(
                TaskBundle(
                    world_graph=world_graph,
                    drawn_instruction=drawn_instruction,
                    conversation=OracleTrajectoryBuilder(
                        world_graph=world_graph
                    ).build_conversation(drawn_instruction=drawn_instruction),
                )
            )
        return episodes


# %% export
@dataclass(frozen=True, kw_only=True)
class SplitSource:
    """
    The worlds of one split and how many episodes they give.
    """

    split: DatasetSplit
    """
    The split.
    """

    world_graphs: Iterable[WorldGraph]
    """
    The worlds the split draws its episodes in, in order.
    """

    episode_count: int
    """
    How many episodes the split gets.
    """


@dataclass(frozen=True, kw_only=True)
class DatasetManifest:
    """
    What an export asked for and what it wrote.
    """

    seed: int
    """
    The seed of the episodes.
    """

    episode_counts: dict[DatasetSplit, int]
    """
    How many episodes each split holds.
    """

    file_digests: dict[DatasetSplit, str]
    """
    The SHA-256 digest of the file of each split, which proves that it is unchanged.
    """


@dataclass(kw_only=True)
class DatasetExporter:
    """
    Writes the splits of a dataset into a folder, one file per split and a manifest.
    """

    output_directory: Path
    """
    The folder the files go into.
    """

    generator: EpisodeGenerator
    """
    Draws the episodes.
    """

    def export(self, *, split_sources: Sequence[SplitSource]) -> DatasetManifest:
        """
        :param split_sources: The worlds of the splits, in the order they are drawn,
            so that an earlier split keeps a world or an instruction that a later one
            draws too. The episodes of several sources of one split share its file.
        :return: The manifest, which is written next to the files of the splits.
        """
        episodes_by_split: dict[DatasetSplit, list[TaskBundle]] = {}
        for source in split_sources:
            episodes_by_split.setdefault(source.split, []).extend(
                self.generator.generate_split(
                    split=source.split,
                    world_graphs=source.world_graphs,
                    episode_count=source.episode_count,
                )
            )
        self.output_directory.mkdir(parents=True, exist_ok=True)
        file_digests = {}
        for split, episodes in episodes_by_split.items():
            text = "".join(episode.to_json_line() for episode in episodes)
            (
                self.output_directory / f"{split}{DatasetFileName.EPISODE_SUFFIX}"
            ).write_text(text, encoding="utf-8")
            file_digests[split] = sha256(text.encode()).hexdigest()
        manifest = DatasetManifest(
            seed=self.generator.seed,
            episode_counts={
                split: len(episodes) for split, episodes in episodes_by_split.items()
            },
            file_digests=file_digests,
        )
        (self.output_directory / DatasetFileName.MANIFEST).write_text(
            json.dumps(to_json(manifest), indent=2), encoding="utf-8"
        )
        return manifest
